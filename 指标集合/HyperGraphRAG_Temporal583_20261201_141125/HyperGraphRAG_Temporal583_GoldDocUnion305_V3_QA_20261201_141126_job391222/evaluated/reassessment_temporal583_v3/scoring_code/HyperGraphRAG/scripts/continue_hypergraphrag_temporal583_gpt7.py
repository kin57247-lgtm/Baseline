#!/usr/bin/env python3
"""GPT-only recovery of the seven frozen Temporal583 failures, then native merge."""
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
from temporal583_runtime.gpt_recovery import (GPTRecoveryLLM, WORK_NAME, continue_gpt_graph,
    gpt_config, seal_parent)
from temporal583_runtime.graph_bundle import read_json, save_json, verify_version
from temporal583_runtime.llm import capacity_check, wire_body
from temporal583_runtime.recovery import RecoveryPolicy, base_inputs

spec = importlib.util.spec_from_file_location('gpt7_build_entry', REPO / 'scripts/build_hypergraphrag_temporal583.py')
build_entry = importlib.util.module_from_spec(spec)
spec.loader.exec_module(build_entry)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=('check', 'run'))
    parser.add_argument('--bundle', type=Path, default=REPO / 'output/HyperGraphRAG_Temporal583_FullCorpus609_Graph')
    parser.add_argument('--api-env', type=Path, default=REPO.parent / 'api.env')
    parser.add_argument('--max-new-attempts', type=int, default=5)
    args = parser.parse_args(argv)
    bundle = args.bundle.resolve()
    policy = RecoveryPolicy(args.max_new_attempts, 3, 60, 600)
    config = gpt_config(args.api_env)
    if args.mode == 'check':
        with patch('socket.socket.connect', side_effect=RuntimeError('Network disabled during GPT7 check')):
            seed = seal_parent(bundle)
            base, _, _, _, _, _ = base_inputs(bundle)
            router = GPTRecoveryLLM(base, bundle / 'repairs' / WORK_NAME, config, policy,
                bundle=bundle, seed=seed)
            async def validate():
                for cid, info in seed['successful_extractions'].items():
                    record = router._read(info)
                    if not await router._valid(record, record['request'], 'build_extraction', cid):
                        raise ValueError('Parent successful extraction failed validation: ' + cid)
                for cid, info in seed['failed_extractions'].items():
                    old = router._read(info)
                    body = wire_body(config, 'build_extraction', old['request']['messages'])
                    capacity_check(config, 'build_extraction', body)
                    if 'thinking' in body or 'max_tokens' in body or 'max_completion_tokens' not in body:
                        raise ValueError('GPT request wire format is wrong')
            asyncio.run(validate())
        result = {'status': 'PASS_LOCAL_GPT7_CHECK', 'parent_version': seed['parent_version'],
            'preserved_successful_chunks': seed['parent_successful_chunks'],
            'target_chunks': seed['target_chunks'], 'target_count': len(seed['target_chunks']),
            'extraction_model': config.build_model, 'api_env_file': config.api_env_file,
            'credentials_read_from_file_only': True, 'http_max_async': 1, 'embedding_batch_size': 16,
            'max_new_gpt_attempts_per_request': policy.max_retries,
            'native_prompts_unchanged': True, 'mixed_model_variant_will_be_recorded': True,
            'model_api_calls': 0, 'gold_read': False}
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return 0
    if not os.getenv('SLURM_JOB_ID') or os.getenv('HYPERGRAPHRAG_EMBEDDING_DEVICE') != 'cuda':
        parser.error('Submit scripts/run_hypergraphrag_temporal583_gpt7_continue.sbatch with a GPU allocation')
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA unavailable; no CPU fallback')
    logs = bundle / 'logs' / ('gpt7-' + os.environ['SLURM_JOB_ID'])
    logs.mkdir(parents=True, exist_ok=True)
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))
    started = time.perf_counter()
    print(f'[GPT7 route] model={config.build_model}; credentials={config.api_env_file}; '
          f'HTTP=1; max_new_attempts={policy.max_retries}; old extraction results are replayed only', flush=True)
    try:
        if read_json(bundle / 'build_manifest.json')['status'] == 'COMPLETE':
            result = verify_version(bundle / 'current')
        else:
            with build_entry.build_tunnel(logs, config):
                result = asyncio.run(continue_gpt_graph(bundle, config, policy))
        save_json(logs / 'job_result.json', {**result, 'driver_wall_seconds': time.perf_counter() - started})
        fields = ('status', 'successful_chunks', 'unique_chunks', 'new_successful_chunks',
                  'gpt_extraction_model', 'extraction_model_counts', 'mixed_extraction_models',
                  'new_model_requests_this_process')
        print(json.dumps({k: result.get(k) for k in fields}, ensure_ascii=False, indent=2), flush=True)
        return 0 if result['status'] == 'COMPLETE' else 2
    except BaseException as error:
        save_json(logs / 'job_result.json', {'status': 'FAILED_OR_INTERRUPTED',
            'error_type': type(error).__name__, 'GPT_retry_ledger_retained': True,
            'driver_wall_seconds': time.perf_counter() - started})
        raise


if __name__ == '__main__':
    raise SystemExit(main())
