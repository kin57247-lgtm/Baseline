"""Explicit GPT recovery for the seven frozen failures, preserving GLM provenance."""
from collections import Counter
from dataclasses import asdict, dataclass
import fcntl
from pathlib import Path

from .build import now, sha
from .graph_bundle import read_json, save_json, verify_version
from .llm import LLMConfig, digest, prepare_messages, wire_body
from .recovery import RecoveryLLM, RecoveryPolicy, base_inputs, continue_graph, request_key

WORK_NAME = 'gpt7_retry5_concurrency1'


@dataclass(frozen=True)
class GPTBuildConfig(LLMConfig):
    build_wire_format: str = 'gpt_chat'

    def public(self):
        return {**super().public(), 'build_wire_format': self.build_wire_format,
                'build_credentials_source': 'api.env TH_RAG_ONLINE_* GPT settings',
                'purpose': 'explicit GPT exception recovery, not a pure-GLM reproduction'}


def gpt_config(path):
    original = LLMConfig.from_environment(path, file_only=True)
    values = asdict(original)
    for field in ('url', 'api_key', 'context_tokens', 'max_output_tokens', 'capacity_source', 'model'):
        values['build_' + field] = values['online_' + field]
    result = GPTBuildConfig(**values)
    if not result.build_model.lower().startswith('gpt-'):
        raise ValueError('The selected project GPT model must start with gpt-')
    result.require_role('build')
    return result


def message_key(stage, object_id, messages):
    return digest({'stage': stage, 'object_id': object_id, 'messages': messages})


def _receipt_info(bundle, path, *, stage=None, object_id=None, require_ok=True):
    path = Path(path).resolve()
    relative = str(path.relative_to(bundle))
    record = read_json(path)
    if stage and record['stage'] != stage or object_id and record.get('object_id') != object_id:
        raise ValueError('Parent receipt stage/object mismatch')
    if require_ok and record['status'] != 'OK':
        raise ValueError('A parent success points to a failed request')
    return {'path': relative, 'sha256': sha(path), 'model': record['request']['model']}, record


def _parent_reference(bundle, base, reference):
    path = Path(reference).resolve()
    if path.is_relative_to(bundle):
        return path
    # Initial exports retain the original absolute reference in their state
    # files. Resolve ONLY that declared source into the independently copied base.
    original = Path(read_json(bundle / 'bundle.json')['source_run']).resolve()
    relative = str(path.relative_to(original))
    copied = base / relative
    expected = read_json(base / 'export_inventory.json')['sha256'].get(relative)
    if expected is None or sha(copied) != expected:
        raise ValueError('Original exported receipt failed its inventory checksum')
    return copied


def seal_parent(bundle, *, expected_missing=7):
    """Freeze exact parent successes and target IDs without changing old ledgers."""
    bundle = Path(bundle).resolve()
    work = bundle / 'repairs' / WORK_NAME
    work.mkdir(parents=True, exist_ok=True)
    path = work / 'parent_seed.json'
    with (bundle / '.recovery.lock').open('a+') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if path.exists():
            seed = read_json(path)
            parent = bundle / seed['parent_version']
            if sha(parent / 'build_manifest.json') != seed['parent_manifest_sha256']:
                raise ValueError('Frozen parent manifest changed')
            verify_version(parent)
            return seed
        parent = (bundle / 'current').resolve()
        parent.relative_to(bundle / 'versions')
        manifest = verify_version(parent)
        base, _, _, _, chunks, _ = base_inputs(bundle)
        targets = sorted(manifest['missing_chunks'])
        if len(targets) != expected_missing:
            raise ValueError(f'Expected exactly {expected_missing} frozen targets, got {len(targets)}')
        successes = {}; failures = {}
        for cid in chunks:
            state = read_json(parent / 'chunk_states' / (cid + '.json'))
            refs = [r for r in state['request_records'] if r['stage'] == 'build_extraction']
            if cid in targets:
                if not refs:
                    raise ValueError('No historical native extraction prompt for target ' + cid)
                info, record = _receipt_info(bundle, _parent_reference(bundle, base, refs[-1]['reference']),
                    stage='build_extraction', object_id=cid, require_ok=False)
                failures[cid] = info
            else:
                accepted = [r for r in refs if r['status'] == 'OK']
                if state['status'] != 'OK' or not accepted:
                    raise ValueError('Parent successful chunk lacks a successful receipt: ' + cid)
                info, record = _receipt_info(bundle, _parent_reference(bundle, base, accepted[-1]['reference']),
                    stage='build_extraction', object_id=cid)
                successes[cid] = info
        summaries = {}
        candidates = list((base / 'runtime/llm/requests').glob('*.json'))
        previous = manifest.get('recovery_workspace')
        if previous:
            prior_work = (bundle / previous).resolve(); prior_work.relative_to(bundle / 'repairs')
            candidates += list((prior_work / 'requests').glob('*/attempt-*/runtime/llm/requests/*.json'))
        for candidate in sorted(candidates):
            record = read_json(candidate)
            if record.get('stage') == 'build_summary' and record.get('status') == 'OK':
                key = message_key('build_summary', record.get('object_id'), record['request']['messages'])
                info, _ = _receipt_info(bundle, candidate, stage='build_summary')
                summaries[key] = info
        seed = {'schema': 'TEMPORAL583_GPT7_PARENT_V1', 'created_at_utc': now(),
            'parent_version': str(parent.relative_to(bundle)),
            'parent_manifest_sha256': sha(parent / 'build_manifest.json'),
            'parent_successful_chunks': manifest['successful_chunks'],
            'target_chunks': targets, 'successful_extractions': successes,
            'failed_extractions': failures, 'successful_summaries': summaries,
            'policy': 'Only frozen targets may receive new extraction requests; old GLM receipts stay unchanged',
            'gold_read': False}
        save_json(path, seed)
        return seed


class GPTRecoveryLLM(RecoveryLLM):
    def __init__(self, base, work, config, policy, *, bundle, seed, **kwargs):
        super().__init__(base, work, config, policy, **kwargs)
        self.bundle = Path(bundle).resolve()
        self.parent_seed = seed
        self.models = {}
        self.gpt_successes = set()
        for cid, info in seed['failed_extractions'].items():
            record = self._read(info)
            body = wire_body(config, 'build_extraction', record['request']['messages'])
            self.extraction_keys[cid] = request_key('build_extraction', cid, config.build_url, body)

    def _read(self, info):
        path = (self.bundle / info['path']).resolve()
        path.relative_to(self.bundle)
        if sha(path) != info['sha256']:
            raise ValueError('Frozen parent receipt changed: ' + info['path'])
        return read_json(path)

    def attempt_allowance(self, stage, object_id, seeded):
        # Separate explicit model-switch budget: at most five NEW GPT attempts.
        return self.policy.max_retries

    async def __call__(self, prompt, system_prompt=None, history_messages=None, *, request_stage=None,
                       object_id=None, evidence=None, **kwargs):
        messages, _ = prepare_messages(prompt, system_prompt, history_messages,
            request_stage=request_stage, evidence=evidence, **kwargs)
        if request_stage == 'build_extraction':
            info = self.parent_seed['successful_extractions'].get(object_id)
            if info is None and object_id not in self.parent_seed['target_chunks']:
                raise ValueError('New GPT extraction is restricted to the frozen missing chunks')
        elif request_stage == 'build_summary':
            info = self.parent_seed['successful_summaries'].get(message_key(request_stage, object_id, messages))
        else:
            raise ValueError('GPT repair permits native BUILD extraction/summary only')
        if info:
            record = self._read(info)
            if record['request']['messages'] != messages:
                raise ValueError('Native prompt changed for an already-successful parent extraction')
            if not await self._valid(record, record['request'], request_stage, object_id):
                raise ValueError('Parent response no longer passes native acceptance')
            self.seed_reuses += 1
            self._event(message_key(request_stage, object_id, messages), request_stage, object_id,
                'OK', self.bundle / info['path'], True)
            if request_stage == 'build_extraction':
                self.models[object_id] = record['request']['model']
            return record['content']
        content = await super().__call__(prompt, system_prompt, history_messages,
            request_stage=request_stage, object_id=object_id, evidence=evidence, **kwargs)
        if request_stage == 'build_extraction':
            self.models[object_id] = self.config.build_model
            self.gpt_successes.add(object_id)
        return content

    def augment_manifest(self, manifest):
        if len(self.models) != manifest['successful_chunks']:
            raise ValueError('Missing per-chunk extraction model provenance')
        manifest.update(parent_version=self.parent_seed['parent_version'],
            parent_manifest_sha256=self.parent_seed['parent_manifest_sha256'],
            parent_successful_chunks_reused=self.parent_seed['parent_successful_chunks'],
            new_successful_chunks=len(self.gpt_successes),
            gpt_target_chunks=self.parent_seed['target_chunks'],
            gpt_successful_chunks=sorted(self.gpt_successes),
            gpt_extraction_model=self.config.build_model,
            extraction_model_counts=dict(Counter(self.models.values())),
            mixed_extraction_models=len(set(self.models.values())) > 1,
            reproduction_variant='GLM graph with explicitly requested GPT exception recovery',
            gpt_attempt_limit_per_request=self.policy.max_retries)


async def continue_gpt_graph(bundle, config, policy=None, *, expected_missing=7,
                             transport=None, sleep=None, reload_verifier=None):
    bundle = Path(bundle).resolve()
    seed = seal_parent(bundle, expected_missing=expected_missing)
    current = verify_version(bundle / 'current')
    if (sha(bundle / 'current/build_manifest.json') != seed['parent_manifest_sha256']
            and current.get('parent_manifest_sha256') != seed['parent_manifest_sha256']):
        raise ValueError('Shared graph changed outside this GPT repair; refusing a stale-parent merge')
    def factory(base, work, selected_config, selected_policy, **kwargs):
        return GPTRecoveryLLM(base, work, selected_config, selected_policy,
            bundle=bundle, seed=seed, **kwargs)
    options = {} if sleep is None else {'sleep': sleep}
    return await continue_graph(bundle, config, policy or RecoveryPolicy(), transport=transport,
        reload_verifier=reload_verifier, router_factory=factory, work_name=WORK_NAME,
        plan_extension={'parent_seed_sha256': sha(bundle / 'repairs' / WORK_NAME / 'parent_seed.json'),
            'parent_version': seed['parent_version'], 'target_chunks': seed['target_chunks'],
            'model_switch': config.build_model, 'old_retry_ledger': 'read-only, never reset'},
        version_prefix='repair_gpt7', **options)
