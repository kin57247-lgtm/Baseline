"""Temporal583 build orchestration around the frozen native hypergraph extractor."""
from __future__ import annotations

import asyncio
from collections import Counter
from dataclasses import asdict
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import uuid

from .chunking import prepare_documents
from .config import CORPUS_PROFILE, LLM_MAX_ASYNC, MODEL_REVISION, SOURCE_COMMIT, WORKSPACE
from .data import load_build_inputs
from .embedding import embedding_batch_size, requested_device
from .llm import digest, make_llm_func, write_json

REPO = Path(__file__).resolve().parents[1]
STORE_FILES = ('kv_store_full_docs.json', 'kv_store_text_chunks.json',
               'graph_chunk_entity_relation.graphml', 'vdb_entities.json',
               'vdb_hyperedges.json', 'vdb_chunks.json')


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def now():
    return datetime.now(timezone.utc).isoformat(timespec='seconds')


def code_hashes():
    paths = list((REPO / 'hypergraphrag').glob('*.py'))
    paths += list((REPO / 'temporal583_runtime').glob('*.py'))
    paths += [REPO / 'scripts/build_hypergraphrag_temporal583.py',
              REPO / 'scripts/run_hypergraphrag_temporal583_build.sbatch',
              REPO / 'scripts/continue_hypergraphrag_temporal583.py',
              REPO / 'scripts/run_hypergraphrag_temporal583_continue.sbatch',
              REPO / 'scripts/continue_hypergraphrag_temporal583_gpt7.py',
              REPO / 'scripts/run_hypergraphrag_temporal583_gpt7_continue.sbatch']
    return {str(p.relative_to(REPO)): sha(p) for p in sorted(paths) if p.is_file()}


def check_inputs():
    documents, metadata = load_build_inputs()
    full, chunks, occurrences = prepare_documents(documents, metadata)
    if len(occurrences) != 1533:
        raise ValueError('Frozen 1200/100 FullCorpus609 should have 1533 source chunk occurrences')
    return documents, metadata, full, chunks, occurrences


def synthetic_inputs():
    bodies = [
        'SYNTHETIC TEST ONLY. On January 2, 2024, Aster Labs opened Aster Observatory in Lumen City. '
        'Mira Chen led the observatory project. Aster Labs owns the observatory.',
        'SYNTHETIC TEST ONLY. On January 9, 2024, Lumen University signed a research agreement '
        'with Aster Labs to use Aster Observatory. Niko Reed represented Lumen University.']
    documents = [{'doc_id': 'synthetic_' + str(i), 'corpus_index': i,
                  'url': 'synthetic://hypergraphrag-smoke/' + str(i), 'body': body,
                  'body_sha256': hashlib.sha256(body.encode()).hexdigest()} for i, body in enumerate(bodies)]
    metadata = {d['doc_id']: {'title': 'Independent synthetic build smoke',
                             'published_at': None, 'dataset': 'SYNTHETIC_NOT_TEMPORAL583'} for d in documents}
    return documents, metadata, *prepare_documents(documents, metadata)


def write_jsonl(path, rows):
    temporary = Path(str(path) + '.part')
    with temporary.open('w', encoding='utf-8') as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False) + '\n')
    temporary.replace(path)


def build_plan(documents, full, chunks, occurrences, api_config, profile):
    batch_size = embedding_batch_size()
    actual_commit = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=REPO, text=True).strip()
    if actual_commit != SOURCE_COMMIT:
        raise ValueError('Official source commit changed; expected ' + SOURCE_COMMIT)
    return {'schema': 'HYPERGRAPHRAG_TEMPORAL583_BUILD_V1', 'profile': profile,
            'source_commit': SOURCE_COMMIT, 'source_sha256': code_hashes(),
            'embedding_revision': MODEL_REVISION, 'embedding_contract': '1024 dense CLS FP32 L2 cosine',
            'environment_reference_sha256': {str(p): sha(p) for p in (
                WORKSPACE / 'environment/hypergraphrag/gpu/requirements-gpu.lock.txt',
                WORKSPACE / 'models/bge-m3/embedding_config_gpu.json',
                WORKSPACE / 'models/bge-m3/download_manifest.json') if p.is_file()},
            'input_sha256': {str(WORKSPACE / 'datasets/temporal583/build' / name):
                             sha(WORKSPACE / 'datasets/temporal583/build' / name)
                             for name in ('documents.jsonl', 'public_metadata.jsonl')} if profile == CORPUS_PROFILE else {},
            'document_count': len(documents), 'unique_full_doc_ids': len(full),
            'source_chunk_occurrences': len(occurrences), 'unique_content_chunks': len(chunks),
            'prepared_content_sha256': digest({'documents': full, 'chunks': chunks}),
            'configuration': {'chunk_tokens': 1200, 'overlap_tokens': 100, 'tokenizer': 'o200k_base',
                'llm_max_async': LLM_MAX_ASYNC,
                'embedding': {'device': requested_device(), 'outer_batch_size': batch_size,
                    'encoder_batch_size': batch_size, 'max_async': 1,
                    'scheduling': 'sequential_batches', 'limiter': 'per_event_loop_semaphore'},
                'no_strip_or_second_chunking': True, 'gleanings': 0, 'summary_target_tokens': 500,
                'native_summary_input_token_limit': 32768,
                'duplicate_chunk_policy': 'native MD5 content ID, all original occurrences retained',
                'extractor': 'frozen native extract_entities and native global merge/vectorization',
                'failure_policy': 'zero automatic retries; unavailable chunks are explicit, never fabricated',
                'completed_chunk_definition': 'native parser returned at least one entity and hyperedge',
                'api': api_config.public()}, 'gold_read': False, 'online_questions_read': False}


async def build_index(run_dir, inputs, api_config, *, profile, transport=None):
    """Rebuild graph state from durable response cache; never merge into a partial graph."""
    from .factory import create_rag
    from hypergraphrag.operate import extract_entities
    run_dir = Path(run_dir).resolve()
    run_dir.mkdir(parents=True, exist_ok=True)
    documents, metadata, full, chunks, occurrences = inputs
    plan = build_plan(documents, full, chunks, occurrences, api_config, profile)
    plan_path = run_dir / 'build_plan.json'
    if plan_path.is_file() and json.loads(plan_path.read_text()) != plan:
        raise ValueError('Inputs, code or configuration changed; use a new build run directory')
    write_json(plan_path, plan)
    completed = run_dir / 'build_manifest.json'
    if completed.is_file():
        old = json.loads(completed.read_text())
        for name, expected in old.get('index_sha256', {}).items():
            if sha(run_dir / 'index' / name) != expected:
                raise ValueError('Published index was modified: ' + name)
        if old.get('status') in {'COMPLETE', 'PASS_REAL_BUILD_SMOKE'}:
            return old
        raise ValueError('This build already published an INCOMPLETE index; repair requires a separately versioned run')
    prepared = run_dir / 'inputs'; prepared.mkdir(exist_ok=True)
    write_jsonl(prepared / 'source_chunks.jsonl', occurrences)
    write_jsonl(prepared / 'source_documents.jsonl', [{k: d[k] for k in d if k != 'body'} for d in documents])
    write_json(prepared / 'full_docs.json', full)
    write_json(prepared / 'text_chunks.json', chunks)
    states = run_dir / 'chunk_states'; states.mkdir(exist_ok=True)
    callback = make_llm_func(run_dir, config=api_config, transport=transport)
    completed_chunks = 0

    async def observer(chunk_id, result, error):
        nonlocal completed_chunks
        nodes, hyperedges = result if result is not None else ({}, {})
        status = (getattr(error, 'status', 'UNPARSED') if error is not None
                  else 'OK' if nodes and hyperedges else 'EMPTY_EXTRACTION')
        refs = [dict(r) for r in callback.router.records
                if r['stage'] in {'build_extraction', 'build_glean', 'build_glean_check'} and r['object_id'] == chunk_id]
        write_json(states / (chunk_id + '.json'), {'chunk_id': chunk_id, 'status': status,
            'entity_count': len(nodes), 'hyperedge_count': len(hyperedges),
            'error_type': type(error).__name__ if error else None,
            'source_occurrences': len(chunks[chunk_id]['source_mappings']),
            'request_records': refs, 'updated_at_utc': now()})
        completed_chunks += 1
        if completed_chunks % 25 == 0 or status != 'OK':
            print(f'[BUILD extraction] {completed_chunks}/{len(chunks)} {chunk_id}: {status}', flush=True)

    # A fresh staging graph avoids double-counting weights after an interrupted merge.
    staging = run_dir / 'index_attempts' / uuid.uuid4().hex
    rag = create_rag(staging, llm_model_func=callback, llm_role_routing=True,
        addon_params={'build_observer': observer, 'continue_on_extraction_error': True})
    write_json(run_dir / 'build_status.json', {'status': 'RUNNING', 'started_at_utc': now(),
                                              'staging_index': str(staging)})
    try:
        await rag.chunks_vdb.upsert(chunks)
        graph = await extract_entities(chunks, rag.chunk_entity_relation_graph,
                                       rag.entities_vdb, rag.hyperedges_vdb, asdict(rag))
        state_rows = [json.loads((states / (cid + '.json')).read_text()) for cid in chunks]
        if graph is None or graph._graph.number_of_edges() == 0:
            raise ValueError('No usable native hypergraph; per-chunk failures and receipts are retained')
        rag.chunk_entity_relation_graph = graph
        await rag.full_docs.upsert(full)
        await rag.text_chunks.upsert(chunks)
        await rag._insert_done()
        graph_data = graph._graph
        source_ids = set(chunks)
        from hypergraphrag.prompt import GRAPH_FIELD_SEP
        for _, data in graph_data.nodes(data=True):
            if any(cid not in source_ids for cid in data.get('source_id', '').split(GRAPH_FIELD_SEP) if cid):
                raise ValueError('Graph source_id has no original chunk mapping')
        vector_counts = {name: len(getattr(rag, name + '_vdb').client_storage['data'])
                         for name in ('entities', 'hyperedges', 'chunks')}
        if not all(vector_counts.values()) or vector_counts['chunks'] != len(chunks):
            raise ValueError('Native entity/hyperedge/chunk vector stores are incomplete')
        statuses = Counter(row['status'] for row in state_rows)
        status = 'COMPLETE' if statuses['OK'] == len(chunks) else 'INCOMPLETE'
        role_counts = Counter(data.get('role') for _, data in graph_data.nodes(data=True))
        expected = {'full_docs': len(full), 'chunks': len(chunks),
                    'graph_nodes': graph_data.number_of_nodes(), 'graph_edges': graph_data.number_of_edges(),
                    'vector_counts': vector_counts,
                    'probe_text': next(iter(full.values()))['content'][:300]}
        write_json(staging / 'storage_expected.json', expected)
        if code_hashes() != plan['source_sha256']:
            raise ValueError('Source files changed while the build was running')
        for name, expected_hash in plan['input_sha256'].items():
            if sha(name) != expected_hash:
                raise ValueError('Original build input changed during the job')
        target = run_dir / 'index'
        if target.exists():
            raise ValueError('Published index already exists; refusing to overwrite it')
        staging.replace(target)
        manifest = {'status': status, 'profile': profile, 'completed_at_utc': now(),
            'build_plan_sha256': sha(plan_path), 'source_documents': len(documents),
            'source_chunk_occurrences': len(occurrences), 'unique_chunks': len(chunks),
            'chunk_status_counts': dict(statuses), 'successful_chunks': statuses['OK'],
            'missing_chunks': {r['chunk_id']: r['status'] for r in state_rows if r['status'] != 'OK'},
            'entities': role_counts['entity'], 'hyperedges': role_counts['hyperedge'],
            'graph_edges': expected['graph_edges'], 'vector_counts': vector_counts,
            'index_sha256': {name: sha(target / name) for name in (*STORE_FILES, 'storage_expected.json')},
            'source_mapping_sha256': sha(prepared / 'source_chunks.jsonl'),
            'new_model_requests_this_process': sum(r.get('dispatch_count') or 0 for r in callback.router.records if not r['cache_reuse']),
            'request_cache_reuses_this_process': sum(bool(r['cache_reuse']) for r in callback.router.records),
            'all_request_records': 'runtime/llm/requests/', 'gold_read': False,
            'semantic_coverage_claimed': False, 'empty_extraction_is_not_a_provider_error': True}
        manifest['storage_reload'] = {'status': 'PENDING_NEW_PROCESS_VERIFICATION'}
        write_json(completed, manifest)
        write_json(run_dir / 'build_status.json', manifest)
        return manifest
    except BaseException as error:
        write_json(run_dir / 'build_status.json', {'status': 'FAILED_OR_INTERRUPTED',
            'error_type': type(error).__name__, 'completed_extraction_chunks_this_process': completed_chunks,
            'request_records_retained': True, 'staging_index': str(staging), 'updated_at_utc': now()})
        raise
    finally:
        callback.router.close()


async def verify_index(index_dir):
    """New-process storage reload and BGE cosine probes; no LLM calls."""
    from .factory import create_rag
    index_dir = Path(index_dir)
    expected = json.loads((index_dir / 'storage_expected.json').read_text())
    async def no_llm(*args, **kwargs):
        raise AssertionError('Reload verification must never call an LLM')
    rag = create_rag(index_dir, llm_model_func=no_llm)
    assert len(await rag.full_docs.all_keys()) == expected['full_docs']
    assert len(await rag.text_chunks.all_keys()) == expected['chunks']
    assert rag.chunk_entity_relation_graph._graph.number_of_nodes() == expected['graph_nodes']
    assert rag.chunk_entity_relation_graph._graph.number_of_edges() == expected['graph_edges']
    probes = {}
    for name in ('entities', 'hyperedges', 'chunks'):
        storage = getattr(rag, name + '_vdb')
        assert len(storage.client_storage['data']) == expected['vector_counts'][name]
        import numpy as np
        matrix = storage.client_storage['matrix']
        assert matrix.shape == (expected['vector_counts'][name], 1024)
        assert np.isfinite(matrix).all()
        assert np.allclose(np.linalg.norm(matrix, axis=1), 1.0, atol=2e-5)
        probe = expected['probe_text']
        if name == 'entities':
            entity = storage.client_storage['data'][0]['entity_name']
            node = await rag.chunk_entity_relation_graph.get_node(entity)
            probe = entity + node['description']
        elif name == 'hyperedges':
            probe = storage.client_storage['data'][0]['hyperedge_name']
        else:
            chunk = await rag.text_chunks.get_by_id(storage.client_storage['data'][0]['__id__'])
            probe = chunk['content']
        results = await storage.query(probe, top_k=3)
        assert results, 'Empty cosine probe for ' + name
        probes[name] = [{'id': r['id'], 'score': float(r['distance'])} for r in results]
    return {'status': 'PASS_RELOAD', 'process_id': __import__('os').getpid(),
            'vector_probes': probes, 'model_api_calls': 0, 'expected': expected}


def verify_in_subprocess(run_dir, script):
    run_dir = Path(run_dir)
    target = run_dir / 'storage_reload.json'
    subprocess.run([sys.executable, str(script), 'verify-index', '--index-dir', str(run_dir / 'index'),
                    '--report', str(target)], check=True, timeout=600)
    result = json.loads(target.read_text())
    if result.get('status') != 'PASS_RELOAD':
        raise ValueError('New-process reload did not pass')
    return result
