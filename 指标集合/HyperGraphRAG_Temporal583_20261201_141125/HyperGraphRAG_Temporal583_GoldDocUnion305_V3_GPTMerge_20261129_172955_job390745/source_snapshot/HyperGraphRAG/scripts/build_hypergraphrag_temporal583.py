#!/usr/bin/env python3
"""Temporal583 FullCorpus609 build: synthetic gate -> native hypergraph -> reload."""
from __future__ import annotations

import argparse
import asyncio
from contextlib import contextmanager
import fcntl
import json
import os
from pathlib import Path
import re
import signal
import socket
import subprocess
import sys
import time
from unittest.mock import patch

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from temporal583_runtime.build import (CORPUS_PROFILE, STORE_FILES, build_index, check_inputs,
    code_hashes, now, sha, synthetic_inputs, verify_in_subprocess, verify_index)
from temporal583_runtime.llm import LLMConfig, capacity_check, wire_body, write_json
from temporal583_runtime.network import httpx, make_http_transport, proxy_url


@contextmanager
def build_tunnel(run_dir, config):
    """Same login-node SSH SOCKS transport as TH-RAG; no authentication in OPTIONS."""
    network = Path(run_dir) / 'network_checks' / str(os.getenv('SLURM_JOB_ID', 'manual'))
    network.mkdir(parents=True, exist_ok=True)
    process = None
    previous = os.environ.get('TH_RAG_PROXY_URL')
    try:
        if not proxy_url():
            login = os.getenv('LLM_TUNNEL_LOGIN', 'hd53286@176.1.13.2')
            if not re.fullmatch(r'([a-zA-Z0-9_.-]+@)?[a-zA-Z0-9_.-]+', login):
                raise ValueError('LLM_TUNNEL_LOGIN must be a host or user@host')
            raw_port = os.getenv('LLM_TUNNEL_PORT', '0')
            if not raw_port.isascii() or not raw_port.isdigit() or not 0 <= int(raw_port) <= 65535:
                raise ValueError('LLM_TUNNEL_PORT must be an integer in [0,65535]')
            with socket.socket() as temporary:
                temporary.bind(('127.0.0.1', int(raw_port)))
                port = temporary.getsockname()[1]
            options = ['ssh', '-NT', '-o', 'BatchMode=yes', '-o', 'NumberOfPasswordPrompts=0',
                '-o', 'ExitOnForwardFailure=yes', '-o', 'ConnectTimeout=10', '-o', 'ConnectionAttempts=1',
                '-o', 'ServerAliveInterval=30', '-o', 'ServerAliveCountMax=3',
                '-o', 'StrictHostKeyChecking=yes', '-o', 'ForwardAgent=no', '-D', '127.0.0.1:' + str(port)]
            identity = os.getenv('LLM_TUNNEL_IDENTITY', '/data/user/hd53286/.ssh/th_rag_tunnel_ed25519')
            if Path(identity).is_file():
                options += ['-i', identity, '-o', 'IdentitiesOnly=yes']
            with (network / 'ssh.stderr').open('a') as log:
                process = subprocess.Popen(options + [login], stderr=log)
            ready = False
            for _ in range(150):
                if process.poll() is not None:
                    break
                try:
                    with socket.create_connection(('127.0.0.1', port), timeout=.3) as sock:
                        sock.settimeout(.5)
                        sock.sendall(b'\x05\x01\x00')
                        ready = sock.recv(2) == b'\x05\x00'
                except OSError:
                    pass
                if ready:
                    break
                time.sleep(.2)
            if not ready:
                raise RuntimeError('SSH SOCKS startup failed; inspect network_checks/<job>/ssh.stderr')
            os.environ['TH_RAG_PROXY_URL'] = 'socks5h://127.0.0.1:' + str(port)
        print('Checking BUILD endpoint reachability through explicit SOCKS; no model POST.', flush=True)
        with httpx.Client(transport=make_http_transport(), timeout=20,
                          follow_redirects=False, trust_env=False) as client:
            response = client.options(config.build_url)
        write_json(network / 'preflight.json', {'status': 'PASS_HTTPS_REACHABILITY_ONLY',
            'http_status': response.status_code, 'method': 'OPTIONS', 'auth_headers_sent': False,
            'model_requests': 0, 'proxy': proxy_url(), 'checked_at_utc': now()})
        yield
    finally:
        if process is not None:
            process.terminate()
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                process.kill(); process.wait()
        if previous is None:
            os.environ.pop('TH_RAG_PROXY_URL', None)
        else:
            os.environ['TH_RAG_PROXY_URL'] = previous


def checked_build_config():
    config = LLMConfig.from_environment()
    config.require_role('build')
    body = wire_body(config, 'build_extraction', [{'role': 'user', 'content': 'LOCAL_CHECK_ONLY'}])
    capacity_check(config, 'build_extraction', body)
    return config


def complete_and_verify(run_dir, inputs, config, profile):
    run_dir = Path(run_dir)
    manifest = asyncio.run(build_index(run_dir, inputs, config, profile=profile))
    reload = verify_in_subprocess(run_dir, Path(__file__).resolve())
    for name, expected in manifest['index_sha256'].items():
        if sha(run_dir / 'index' / name) != expected:
            raise ValueError('Index changed during reload validation: ' + name)
    manifest['storage_reload'] = {'status': reload['status'], 'path': str(run_dir / 'storage_reload.json'),
                                  'sha256': sha(run_dir / 'storage_reload.json'), 'new_process': True}
    write_json(run_dir / 'build_manifest.json', manifest)
    write_json(run_dir / 'build_status.json', manifest)
    return manifest


def smoke_then_build(run_dir, config, *, smoke_only=False):
    """Separate synthetic graph must pass before the full corpus can be read for building."""
    run_dir = Path(run_dir)
    smoke_dir = run_dir / 'synthetic_smoke'
    smoke = complete_and_verify(smoke_dir, synthetic_inputs(), config, 'SYNTHETIC_BUILD_SMOKE')
    if smoke['status'] != 'COMPLETE':
        raise RuntimeError('Synthetic real BUILD did not completely pass; full corpus was not dispatched')
    write_json(smoke_dir / 'validation.json', {'status': 'PASS_REAL_BUILD_SMOKE',
        'build_manifest_sha256': sha(smoke_dir / 'build_manifest.json'), 'new_process_reload': True,
        'uses_temporal583_articles_or_queries': False, 'passed_at_utc': now()})
    if smoke_only:
        return {'status': 'PASS_SMOKE_ONLY', 'smoke_directory': str(smoke_dir)}
    print('Synthetic BUILD and reload passed. Starting Temporal583 FullCorpus609.', flush=True)
    return complete_and_verify(run_dir, check_inputs(), config, CORPUS_PROFILE)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=('check', 'build', 'smoke', 'verify-index'))
    parser.add_argument('--run-dir', type=Path)
    parser.add_argument('--index-dir', type=Path)
    parser.add_argument('--report', type=Path)
    args = parser.parse_args(argv)
    if args.mode == 'check':
        with patch('socket.socket.connect', side_effect=RuntimeError('Network disabled during local check')):
            documents, metadata, full, chunks, occurrences = check_inputs()
            config = checked_build_config()
        print(json.dumps({'status': 'PASS_LOCAL_BUILD_CHECK', 'dataset': CORPUS_PROFILE,
            'source_documents': len(documents), 'source_chunk_occurrences': len(occurrences),
            'unique_chunks': len(chunks), 'source_mapping_verified': True,
            'build_model': config.build_model, 'model_api_calls': 0, 'gold_read': False}, ensure_ascii=False, indent=2))
        return 0
    if args.mode == 'verify-index':
        if args.index_dir is None or args.report is None:
            parser.error('verify-index requires --index-dir and --report')
        with patch('socket.socket.connect', side_effect=RuntimeError('Network disabled during reload')):
            result = asyncio.run(verify_index(args.index_dir))
        write_json(args.report, result)
        return 0
    if args.run_dir is None:
        parser.error('build/smoke requires --run-dir')
    if not os.getenv('SLURM_JOB_ID') or os.getenv('HYPERGRAPHRAG_EMBEDDING_DEVICE') != 'cuda':
        parser.error('Submit scripts/run_hypergraphrag_temporal583_build.sbatch with a Slurm GPU allocation')
    config = checked_build_config()
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA is unavailable; no CPU fallback is allowed')
    run_dir = args.run_dir.resolve(); run_dir.mkdir(parents=True, exist_ok=True)
    marker = run_dir / 'build_launcher.json'
    if not marker.is_file() or json.loads(marker.read_text()) != {
            'profile': CORPUS_PROFILE, 'kind': 'HyperGraphRAG_BUILD'}:
        raise ValueError('Invalid build run marker; use the Temporal583 build sbatch entrypoint')
    # Prevent concurrent resumes writing one request/graph inventory.
    with (run_dir / '.build.lock').open('a+') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        snapshot = run_dir / 'source_snapshot'; snapshot.mkdir(exist_ok=True)
        for name, expected in code_hashes().items():
            path = REPO / name; dest = snapshot / name
            dest.parent.mkdir(parents=True, exist_ok=True)
            if dest.exists() and sha(dest) != expected:
                raise ValueError('Code changed since this run was created; use a new run directory')
            if not dest.exists():
                dest.write_bytes(path.read_bytes())
        signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))
        started = time.perf_counter()
        try:
            with build_tunnel(run_dir, config):
                result = smoke_then_build(run_dir, config, smoke_only=args.mode == 'smoke')
            result['total_driver_wall_seconds'] = time.perf_counter() - started
            write_json(run_dir / 'job_result.json', result)
            print(json.dumps(result, ensure_ascii=False, indent=2), flush=True)
            return 0 if result['status'] in {'COMPLETE', 'PASS_SMOKE_ONLY'} else 2
        except BaseException as error:
            write_json(run_dir / 'job_result.json', {'status': 'FAILED_OR_INTERRUPTED',
                'error_type': type(error).__name__, 'source_run': str(run_dir),
                'receipts_and_chunk_states_retained': True,
                'total_driver_wall_seconds': time.perf_counter() - started})
            raise


if __name__ == '__main__':
    raise SystemExit(main())
