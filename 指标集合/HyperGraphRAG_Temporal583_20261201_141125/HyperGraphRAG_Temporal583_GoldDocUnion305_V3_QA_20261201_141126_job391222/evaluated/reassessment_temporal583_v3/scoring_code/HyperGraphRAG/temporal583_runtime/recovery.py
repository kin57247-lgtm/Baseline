"""Bounded, audited continuation of a frozen Temporal583 graph bundle."""
import asyncio
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import fcntl
import os
from pathlib import Path
import re
import shutil
import time
import uuid

from .build import REPO, STORE_FILES, code_hashes, now, sha, verify_in_subprocess
from .config import LLM_MAX_ASYNC, SOURCE_COMMIT
from .graph_bundle import read_json, save_json, verify_version, publish_version
from .llm import (BUILD_STAGES, StageError, capacity_check, digest, make_llm_func,
                  prepare_messages, wire_body)


@dataclass(frozen=True)
class RecoveryPolicy:
    max_retries: int = 5
    min_interval: float = 3.0
    backoff_base: float = 60.0
    backoff_cap: float = 600.0

    def __post_init__(self):
        import math
        if type(self.max_retries) is not int or self.max_retries < 1:
            raise ValueError('max_retries must be a positive integer')
        if any(not math.isfinite(x) or x < 0 for x in
               (self.min_interval, self.backoff_base, self.backoff_cap)):
            raise ValueError('Recovery delays must be finite and nonnegative')


def base_inputs(bundle):
    bundle = Path(bundle).resolve()
    marker = read_json(bundle / 'bundle.json')
    base = (bundle / marker['base_version']).resolve()
    base.relative_to(bundle / 'versions')
    manifest = verify_version(base)
    plan = read_json(base / 'build_plan.json')
    if plan['source_commit'] != SOURCE_COMMIT:
        raise ValueError('Source commit mismatch')
    for name in ('hypergraphrag/operate.py', 'hypergraphrag/prompt.py',
                 'hypergraphrag/storage.py', 'temporal583_runtime/chunking.py',
                 'temporal583_runtime/embedding.py'):
        if sha(REPO / name) != plan['source_sha256'][name]:
            raise ValueError('Native method/embedding changed; cannot replay old extraction: ' + name)
    for name, expected in plan.get('input_sha256', {}).items():
        if sha(name) != expected:
            raise ValueError('Original corpus changed: ' + name)
    full = read_json(base / 'inputs/full_docs.json')
    chunks = read_json(base / 'inputs/text_chunks.json')
    if digest({'documents': full, 'chunks': chunks}) != plan['prepared_content_sha256']:
        raise ValueError('Prepared corpus checksum mismatch')
    states = {cid: read_json(base / 'chunk_states' / (cid + '.json')) for cid in chunks}
    if sum(s['status'] == 'OK' for s in states.values()) != manifest['successful_chunks']:
        raise ValueError('Original per-chunk success count mismatch')
    if {cid for cid, s in states.items() if s['status'] != 'OK'} != set(manifest['missing_chunks']):
        raise ValueError('Original missing-chunk identities mismatch')
    return base, manifest, plan, full, chunks, states


async def accepted_extraction(content, chunk_id):
    """Same native record parser and the existing entity+hyperedge acceptance rule."""
    from hypergraphrag.operate import (_handle_single_entity_extraction,
        _handle_single_hyperrelation_extraction)
    from hypergraphrag.prompt import PROMPTS
    from hypergraphrag.utils import split_string_by_multi_markers
    nodes = edges = 0
    current_relation = ''
    records = split_string_by_multi_markers(content,
        [PROMPTS['DEFAULT_RECORD_DELIMITER'], PROMPTS['DEFAULT_COMPLETION_DELIMITER']])
    for record in records:
        match = re.search(r'\((.*)\)', record)
        if match is None:
            continue
        attributes = split_string_by_multi_markers(match.group(1), [PROMPTS['DEFAULT_TUPLE_DELIMITER']])
        relation = await _handle_single_hyperrelation_extraction(attributes, chunk_id)
        if relation is not None:
            edges += 1
            current_relation = relation['hyper_relation']
        entity = await _handle_single_entity_extraction(attributes, chunk_id, current_relation)
        nodes += entity is not None
    return bool(nodes and edges)


def request_key(stage, object_id, endpoint, body):
    return digest({'stage': stage, 'object_id': object_id, 'endpoint': endpoint, 'request': body})


class RecoveryLLM:
    """Only failed chunks get new requests; every retry has its own durable receipt."""
    def __init__(self, base, work, config, policy, *, transport=None, sleep=asyncio.sleep,
                 clock=time.time):
        self.base, self.work = Path(base), Path(work)
        self.config, self.policy = config, policy
        self.transport, self.sleep, self.clock = transport, sleep, clock
        self.lock = asyncio.Lock()
        self.seed = {}
        self.extraction_keys = {}
        self.records = []
        self.by_object = defaultdict(list)
        self.new_dispatches = 0
        self.seed_reuses = 0
        self.retry_cache_reuses = 0
        self.next_at = 0.0
        inventory = read_json(self.base / 'export_inventory.json')['sha256']
        for path in sorted((self.base / 'runtime/llm/requests').glob('*.json')):
            relative = str(path.relative_to(self.base))
            if sha(path) != inventory.get(relative):
                raise ValueError('Seed request receipt changed: ' + relative)
            record = read_json(path)
            if record['stage'] not in BUILD_STAGES:
                continue
            key = request_key(record['stage'], record.get('object_id'), record['endpoint'], record['request'])
            self.seed[key] = (path, record)
            if record['stage'] == 'build_extraction':
                self.extraction_keys[record['object_id']] = key

    def _event(self, key, stage, object_id, status, reference, reused, attempt=None):
        event = {'request_key': key, 'stage': stage, 'object_id': object_id, 'status': status,
                 'reference': str(reference), 'cache_reuse': reused, 'attempt': attempt,
                 'recorded_at_utc': now()}
        self.records.append(event)
        self.by_object[object_id].append(event)

    def attempt_allowance(self, stage, object_id, seeded):
        return self.policy.max_retries if seeded else self.policy.max_retries + 1

    async def _valid(self, record, body, stage, object_id):
        if record.get('request') != body:
            raise ValueError('Saved request body differs from current native prompt')
        if record.get('status') != 'OK':
            return False
        if sha_text(record['raw_response']) != record.get('response_sha256'):
            raise ValueError('Saved provider response checksum mismatch')
        if not isinstance(record.get('content'), str) or not record['content'].strip():
            return False
        return stage != 'build_extraction' or await accepted_extraction(record['content'], object_id)

    async def _pace(self):
        path = self.work / 'cooldown.json'
        not_before = read_json(path)['not_before_epoch'] if path.exists() else 0
        delay = max(self.next_at, not_before) - self.clock()
        if delay > 0:
            print(f'[RECOVERY cooldown] waiting {delay:.1f}s before next BUILD dispatch', flush=True)
            await self.sleep(delay)
        self.next_at = self.clock() + self.policy.min_interval

    def _cooldown(self, record, attempt):
        code = record.get('http_status')
        transient = code == 429 or (isinstance(code, int) and code >= 500) or code is None
        delay = (min(self.policy.backoff_cap, self.policy.backoff_base * 2 ** (attempt - 1))
                 if transient else self.policy.min_interval)
        retry_after = record.get('retry_after')
        if retry_after:
            try:
                delay = max(delay, float(retry_after))
            except ValueError:
                from email.utils import parsedate_to_datetime
                try:
                    delay = max(delay, parsedate_to_datetime(retry_after).timestamp() - self.clock())
                except (ValueError, TypeError):
                    pass
        save_json(self.work / 'cooldown.json', {'not_before_epoch': self.clock() + delay,
            'delay_seconds': delay, 'http_status': code, 'updated_at_utc': now()})

    async def __call__(self, prompt, system_prompt=None, history_messages=None, *, request_stage=None,
                       object_id=None, evidence=None, **kwargs):
        if request_stage not in {'build_extraction', 'build_summary'}:
            raise ValueError('Recovery permits BUILD extraction/summary only; no ONLINE or Gold')
        messages, _ = prepare_messages(prompt, system_prompt, history_messages,
            request_stage=request_stage, evidence=evidence, **kwargs)
        body = wire_body(self.config, request_stage, messages)
        capacity_check(self.config, request_stage, body)
        key = request_key(request_stage, object_id, self.config.build_url, body)
        if request_stage == 'build_extraction' and self.extraction_keys.get(object_id) != key:
            raise ValueError('Extraction prompt/model/endpoint changed or chunk is absent from the base')
        async with self.lock:
            seeded = self.seed.get(key)
            if seeded and await self._valid(seeded[1], body, request_stage, object_id):
                self.seed_reuses += 1
                self._event(key, request_stage, object_id, 'OK', seeded[0], True)
                return seeded[1]['content']
            # A source failure is the original attempt: at most five NEW retries.
            # A new summary request gets its first attempt plus five retries.
            allowance = self.attempt_allowance(request_stage, object_id, seeded)
            directory = self.work / 'requests' / key
            directory.mkdir(parents=True, exist_ok=True)
            existing = sorted(directory.glob('attempt-*'))
            if [p.name for p in existing] != [f'attempt-{n:02d}' for n in range(1, len(existing) + 1)]:
                raise ValueError('Non-contiguous recovery attempt ledger')
            for path in existing:
                marker_path = path / 'attempt.json'
                if not marker_path.exists():
                    # Interruption between mkdir and writing the intent: consume
                    # this slot conservatively, never reset the retry budget.
                    save_json(marker_path, {'request_key': key, 'attempt': int(path.name.split('-')[1]),
                        'status': 'STARTED', 'accepted': False, 'recovered_partial_intent': True})
                marker = read_json(marker_path)
                if marker['request_key'] != key:
                    raise ValueError('Recovery ledger identity mismatch')
                receipts = list((path / 'runtime/llm/requests').glob('*.json'))
                if len(receipts) > 1:
                    raise ValueError('More than one request in a single recovery attempt')
                if receipts:
                    record = read_json(receipts[0])
                    if await self._valid(record, body, request_stage, object_id):
                        marker.update(status='OK', receipt=str(receipts[0]), accepted=True)
                        save_json(path / 'attempt.json', marker)
                        self.retry_cache_reuses += 1
                        self._event(key, request_stage, object_id, 'OK', receipts[0], True, marker['attempt'])
                        return record['content']
                if marker.get('status') == 'STARTED':
                    self._cooldown(record if receipts else {}, marker['attempt'])
                    marker.update(status='DISPATCH_UNKNOWN', accepted=False)
                    save_json(path / 'attempt.json', marker)
            for attempt in range(len(existing) + 1, allowance + 1):
                await self._pace()
                path = directory / f'attempt-{attempt:02d}'
                path.mkdir()
                marker = {'request_key': key, 'stage': request_stage, 'object_id': object_id,
                    'attempt': attempt, 'new_attempt_limit': allowance, 'status': 'STARTED',
                    'started_at_utc': now(), 'accepted': False}
                save_json(path / 'attempt.json', marker)
                callback = make_llm_func(path, config=self.config, transport=self.transport)
                error = None
                try:
                    content = await callback(prompt, system_prompt, history_messages,
                        request_stage=request_stage, object_id=object_id, evidence=evidence, **kwargs)
                    if request_stage == 'build_extraction' and not await accepted_extraction(content, object_id):
                        error = StageError('EMPTY_EXTRACTION', 'Native parser found no entity+hyperedge pair')
                except StageError as caught:
                    error = caught
                    content = None
                except BaseException:
                    marker.update(status='DISPATCH_UNKNOWN', completed_at_utc=now())
                    save_json(path / 'attempt.json', marker)
                    raise
                finally:
                    callback.router.close()
                entries = callback.router.records
                self.new_dispatches += sum(r.get('dispatch_count') or 0 for r in entries if not r['cache_reuse'])
                receipt = Path(entries[-1]['reference']) if entries else None
                record = read_json(receipt) if receipt else {}
                status = error.status if error else 'OK'
                if error is not None and status != 'CAPACITY_ERROR':
                    self._cooldown(record, attempt)
                marker.update(status=status, accepted=error is None,
                    receipt=str(receipt) if receipt else None, http_status=record.get('http_status'),
                    completed_at_utc=now())
                save_json(path / 'attempt.json', marker)
                self._event(key, request_stage, object_id, status, receipt or path, False, attempt)
                print(f'[RECOVERY request] {request_stage} {object_id} attempt={attempt}/{allowance} {status}', flush=True)
                if error is None:
                    return content
                if status == 'CAPACITY_ERROR':
                    raise error
            raise StageError('RETRY_EXHAUSTED', f'New-attempt limit {allowance} reached; receipts retained',
                             reference=str(directory))


def sha_text(value):
    import hashlib
    return hashlib.sha256(value.encode()).hexdigest()


async def continue_graph(bundle, config, policy=None, *, transport=None, sleep=asyncio.sleep,
                         reload_verifier=None, router_factory=None, work_name='retry5_concurrency1',
                         plan_extension=None, version_prefix='repair'):
    from .factory import create_rag
    from hypergraphrag.operate import extract_entities
    from hypergraphrag.prompt import GRAPH_FIELD_SEP
    bundle = Path(bundle).resolve()
    policy = policy or RecoveryPolicy()
    if LLM_MAX_ASYNC != 1:
        raise ValueError('Recovery requires process-wide HTTP concurrency=1')
    base, original, old_plan, full, chunks, original_states = base_inputs(bundle)
    if not re.fullmatch(r'[A-Za-z0-9_-]+', work_name) or not re.fullmatch(r'[A-Za-z0-9_-]+', version_prefix):
        raise ValueError('Recovery workspace and version prefix must be simple names')
    work = bundle / 'repairs' / work_name
    work.mkdir(parents=True, exist_ok=True)
    with (bundle / '.recovery.lock').open('a+') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        current = verify_version(bundle / 'current')
        if current['status'] == 'COMPLETE':
            return current
        plan = {'schema': 'HYPERGRAPHRAG_TEMPORAL583_RECOVERY_V1',
            'source_commit': SOURCE_COMMIT, 'source_sha256': code_hashes(),
            'base_manifest_sha256': sha(base / 'build_manifest.json'),
            'base_inventory_sha256': sha(base / 'export_inventory.json'),
            'prepared_content_sha256': old_plan['prepared_content_sha256'],
            'input_sha256': old_plan.get('input_sha256', {}), 'configuration': {
                'llm_max_async': 1, 'embedding_batch_size': 16, 'policy': asdict(policy),
                'api': config.public(), 'retry_meaning': 'old failed request + at most 5 new attempts',
                'merge': 'native replay into an empty graph, never increment an already-merged graph'}}
        if plan_extension:
            plan['extension'] = plan_extension
        from .embedding import embedding_batch_size
        if embedding_batch_size() != 16:
            raise ValueError('This continuation requires the frozen embedding batch size16')
        plan_path = work / 'recovery_plan.json'
        if plan_path.exists() and read_json(plan_path) != plan:
            raise ValueError('Recovery code/config/input changed; keep this retry ledger and version changes explicitly')
        save_json(plan_path, plan)
        print(f'[RECOVERY plan] base_OK={original["successful_chunks"]}; '
              f'current_OK={current["successful_chunks"]}; pending={len(current["missing_chunks"])}; '
              f'HTTP=1; retries={policy.max_retries}; reuse_raw_vectors={len(chunks)}', flush=True)
        snapshot = work / 'source_snapshot'
        for name in plan['source_sha256']:
            target = snapshot / name; target.parent.mkdir(parents=True, exist_ok=True)
            if target.exists() and sha(target) != plan['source_sha256'][name]:
                raise ValueError('Recovery source snapshot changed: ' + name)
            if not target.exists():
                shutil.copy2(REPO / name, target)
        router = (router_factory or RecoveryLLM)(base, work, config, policy, transport=transport, sleep=sleep)
        async def callback(*args, **kwargs):
            return await router(*args, **kwargs)
        callback.router = router
        state_dir = work / 'chunk_states'; state_dir.mkdir(exist_ok=True)
        done = 0
        async def observer(cid, result, error):
            nonlocal done
            nodes, edges = result if result else ({}, {})
            status = getattr(error, 'status', 'UNPARSED') if error else 'OK' if nodes and edges else 'EMPTY_EXTRACTION'
            save_json(state_dir / (cid + '.json'), {'chunk_id': cid, 'status': status,
                'base_status': original_states[cid]['status'], 'entity_count': len(nodes),
                'hyperedge_count': len(edges), 'request_records': router.by_object[cid],
                'source_occurrences': len(chunks[cid]['source_mappings']), 'updated_at_utc': now()})
            done += 1
            if done % 25 == 0 or status != 'OK':
                print(f'[RECOVERY extraction] {done}/{len(chunks)} {cid} {status}', flush=True)
        attempt = work / 'index_attempts' / uuid.uuid4().hex
        index = attempt / 'index'; index.mkdir(parents=True)
        for name in ('kv_store_full_docs.json', 'kv_store_text_chunks.json', 'vdb_chunks.json'):
            shutil.copy2(base / 'index' / name, index / name)
        rag = create_rag(index, llm_model_func=callback, llm_role_routing=True,
            addon_params={'build_observer': observer, 'continue_on_extraction_error': True})
        rag.llm_model_name = f'BUILD={config.build_model};ONLINE={config.online_model}'
        save_json(work / 'build_status.json', {'status': 'RUNNING', 'started_at_utc': now(),
            'base_successful_chunks': original['successful_chunks'], 'staging': str(attempt),
            'llm_max_async': 1, 'max_retries': policy.max_retries})
        published = False
        try:
            graph = await extract_entities(chunks, rag.chunk_entity_relation_graph,
                rag.entities_vdb, rag.hyperedges_vdb, asdict(rag))
            rows = [read_json(state_dir / (cid + '.json')) for cid in chunks]
            successful = {r['chunk_id'] for r in rows if r['status'] == 'OK'}
            previous_ok = set(chunks) - set(current['missing_chunks'])
            if not previous_ok.issubset(successful):
                raise ValueError('Recovery lost an already-successful chunk; refusing publication')
            if graph is None:
                raise ValueError('No usable merged graph')
            rag.chunk_entity_relation_graph = graph
            await rag._insert_done()
            # These data and raw chunk vectors were loaded unchanged, never re-encoded.
            for name in ('kv_store_full_docs.json', 'kv_store_text_chunks.json', 'vdb_chunks.json'):
                shutil.copy2(base / 'index' / name, index / name)
            for _, data in graph._graph.nodes(data=True):
                if any(cid not in successful for cid in data.get('source_id', '').split(GRAPH_FIELD_SEP) if cid):
                    raise ValueError('Merged graph contains an unaccepted/unknown chunk source')
            counts = {name: len(getattr(rag, name + '_vdb').client_storage['data'])
                      for name in ('entities', 'hyperedges', 'chunks')}
            roles = Counter(d.get('role') for _, d in graph._graph.nodes(data=True))
            expected = {'full_docs': len(full), 'chunks': len(chunks),
                'graph_nodes': graph._graph.number_of_nodes(), 'graph_edges': graph._graph.number_of_edges(),
                'vector_counts': counts, 'probe_text': next(iter(full.values()))['content'][:300]}
            if counts['chunks'] != len(chunks) or not all(counts.values()):
                raise ValueError('Merged vector stores are incomplete')
            save_json(index / 'storage_expected.json', expected)
            shutil.copytree(base / 'inputs', attempt / 'inputs')
            shutil.copytree(state_dir, attempt / 'chunk_states')
            shutil.copytree(snapshot, attempt / 'source_snapshot')
            save_json(attempt / 'build_plan.json', plan)
            statuses = Counter(r['status'] for r in rows)
            manifest = {'status': 'COMPLETE' if len(successful) == len(chunks) else 'INCOMPLETE',
                'profile': original['profile'], 'completed_at_utc': now(),
                'source_documents': original['source_documents'], 'unique_chunks': len(chunks),
                'source_chunk_occurrences': original['source_chunk_occurrences'],
                'successful_chunks': len(successful), 'chunk_status_counts': dict(statuses),
                'missing_chunks': {r['chunk_id']: r['status'] for r in rows if r['status'] != 'OK'},
                'entities': roles['entity'], 'hyperedges': roles['hyperedge'],
                'graph_edges': expected['graph_edges'], 'vector_counts': counts,
                'base_version': str(base.relative_to(bundle)), 'recovery_workspace': str(work.relative_to(bundle)),
                'base_successful_chunks_reused': original['successful_chunks'],
                'new_successful_chunks': len(successful) - original['successful_chunks'],
                'raw_chunk_vectors_reencoded': False, 'llm_max_async': 1,
                'max_retries': policy.max_retries, 'new_model_requests_this_process': router.new_dispatches,
                'seed_request_reuses_this_process': router.seed_reuses,
                'retry_cache_reuses_this_process': router.retry_cache_reuses,
                'index_sha256': {name: sha(index / name) for name in (*STORE_FILES, 'storage_expected.json')},
                'source_mapping_sha256': original['source_mapping_sha256'],
                'gold_read': False, 'online_questions_read': False, 'semantic_coverage_claimed': False}
            if hasattr(router, 'augment_manifest'):
                router.augment_manifest(manifest)
            save_json(attempt / 'build_manifest.json', manifest)
            if reload_verifier is None:
                reload = verify_in_subprocess(attempt, REPO / 'scripts/build_hypergraphrag_temporal583.py')
            else:
                reload = await reload_verifier(index)
                save_json(attempt / 'storage_reload.json', reload)
            if reload.get('status') != 'PASS_RELOAD':
                raise ValueError('Merged graph failed reload')
            manifest['storage_reload'] = {'status': 'PASS_RELOAD', 'new_process': reload_verifier is None}
            if code_hashes() != plan['source_sha256']:
                raise ValueError('Source code changed during continuation')
            for name, expected_hash in plan['input_sha256'].items():
                if sha(name) != expected_hash:
                    raise ValueError('Original corpus changed during continuation')
            save_json(attempt / 'build_manifest.json', manifest)
            save_json(attempt / 'build_status.json', manifest)
            target = bundle / 'versions' / (version_prefix + '_job' + os.getenv('SLURM_JOB_ID', 'offline') + '_' + uuid.uuid4().hex[:8])
            attempt.replace(target)
            publish_version(bundle, target)
            published = True
            save_json(work / 'last_result.json', {**manifest, 'published_version': str(target.relative_to(bundle))})
            save_json(work / 'build_status.json', manifest)
            return manifest
        except BaseException as error:
            save_json(work / 'build_status.json', {'status': 'FAILED_OR_INTERRUPTED',
                'error_type': type(error).__name__, 'completed_chunks_this_process': done,
                'published_graph_unchanged': not published, 'receipts_retained': True, 'updated_at_utc': now()})
            raise
