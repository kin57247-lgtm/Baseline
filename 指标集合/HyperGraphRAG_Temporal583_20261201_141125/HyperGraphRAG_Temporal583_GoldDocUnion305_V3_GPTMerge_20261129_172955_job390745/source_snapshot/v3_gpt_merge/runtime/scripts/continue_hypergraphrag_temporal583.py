#!/usr/bin/env python3
"""Continue failed Temporal583 chunks and atomically publish a merged graph version."""
import argparse
import asyncio
import importlib.util
import json
import os
from pathlib import Path
import signal
import sys
import time
from unittest.mock import patch

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from temporal583_runtime.graph_bundle import read_json, save_json, verify_version
from temporal583_runtime.recovery import RecoveryLLM, RecoveryPolicy, base_inputs, continue_graph

spec = importlib.util.spec_from_file_location('hypergraphrag_build_entry', REPO / 'scripts/build_hypergraphrag_temporal583.py')
build_entry = importlib.util.module_from_spec(spec)
spec.loader.exec_module(build_entry)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=('check', 'run'))
    parser.add_argument('--bundle', type=Path,
        default=REPO / 'output/HyperGraphRAG_Temporal583_FullCorpus609_Graph')
    parser.add_argument('--max-retries', type=int, default=5)
    parser.add_argument('--min-interval', type=float, default=3)
    parser.add_argument('--backoff-base', type=float, default=60)
    parser.add_argument('--backoff-cap', type=float, default=600)
    args = parser.parse_args(argv)
    policy = RecoveryPolicy(args.max_retries, args.min_interval, args.backoff_base, args.backoff_cap)
    bundle = args.bundle.resolve()
    if args.mode == 'check':
        with patch('socket.socket.connect', side_effect=RuntimeError('Network disabled during recovery check')):
            base, manifest, _, _, chunks, _ = base_inputs(bundle)
            config = build_entry.checked_build_config()
            router = RecoveryLLM(base, bundle / 'repairs/retry5_concurrency1', config, policy)
            # Same current wire body/model/endpoint is mandatory for every imported extraction.
            from temporal583_runtime.llm import wire_body
            for _, record in router.seed.values():
                if record['endpoint'] != config.build_url or record['request'] != wire_body(
                        config, record['stage'], record['request']['messages']):
                    raise ValueError('Source model/endpoint/request contract changed')
            async def validate_successes():
                accepted = 0
                for _, record in router.seed.values():
                    if record['status'] == 'OK':
                        if not await router._valid(record, record['request'], record['stage'], record.get('object_id')):
                            raise ValueError('Original successful response no longer passes native acceptance')
                        accepted += record['stage'] == 'build_extraction'
                return accepted
            accepted = asyncio.run(validate_successes())
            if accepted != manifest['successful_chunks']:
                raise ValueError('Original extraction receipt count mismatch')
            current = verify_version(bundle / 'current')
        result = {'status': 'PASS_LOCAL_RECOVERY_CHECK', 'bundle': str(bundle),
            'base_successful_chunks': manifest['successful_chunks'],
            'current_successful_chunks': current['successful_chunks'], 'unique_chunks': len(chunks),
            'remaining_chunks': len(current['missing_chunks']), 'llm_max_async': 1,
            'max_retries': policy.max_retries, 'old_failed_new_attempt_limit': policy.max_retries,
            'embedding_batch_size': 16, 'min_interval_seconds': policy.min_interval,
            'backoff_base_seconds': policy.backoff_base, 'backoff_cap_seconds': policy.backoff_cap,
            'seed_request_count': len(router.seed), 'model_api_calls': 0, 'gold_read': False}
        result['native_successful_extractions_revalidated'] = accepted
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return 0
    if not os.getenv('SLURM_JOB_ID') or os.getenv('HYPERGRAPHRAG_EMBEDDING_DEVICE') != 'cuda':
        parser.error('Submit scripts/run_hypergraphrag_temporal583_continue.sbatch with a GPU allocation')
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA unavailable; no CPU fallback')
    config = build_entry.checked_build_config()
    logs = bundle / 'logs' / ('continue-' + os.environ['SLURM_JOB_ID'])
    logs.mkdir(parents=True, exist_ok=True)
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))
    started = time.perf_counter()
    try:
        if read_json(bundle / 'build_manifest.json')['status'] == 'COMPLETE':
            result = verify_version(bundle / 'current')
        else:
            with build_entry.build_tunnel(logs, config):
                result = asyncio.run(continue_graph(bundle, config, policy))
        save_json(logs / 'job_result.json', {**result, 'driver_wall_seconds': time.perf_counter() - started})
        summary = {k: result.get(k) for k in ('status', 'successful_chunks', 'unique_chunks',
            'new_successful_chunks', 'new_model_requests_this_process', 'max_retries', 'llm_max_async')}
        summary['shared_graph_index'] = str(bundle / 'index')
        print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
        return 0 if result['status'] == 'COMPLETE' else 2
    except BaseException as error:
        save_json(logs / 'job_result.json', {'status': 'FAILED_OR_INTERRUPTED',
            'error_type': type(error).__name__, 'retry_ledger_retained': True,
            'driver_wall_seconds': time.perf_counter() - started})
        raise


if __name__ == '__main__':
    raise SystemExit(main())
