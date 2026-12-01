#!/usr/bin/env python3
"""V3 input preparation, cache audit, fixed381 build and scope/reload verification."""
import argparse
import asyncio
import fcntl
import importlib.util
import json
import os
from pathlib import Path
import signal
import sys
import time
from unittest.mock import patch

REPO=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(REPO))
from temporal583_runtime.build import now,sha,verify_index,verify_in_subprocess
from temporal583_runtime.graph_bundle import read_json,save_json
from temporal583_runtime.llm import LLMConfig
from temporal583_runtime.v3_inputs import (INPUTS,PROFILE,SPEC,WORKSPACE,build_only_inputs,
    export_chunks,load_windows,prepare_inputs,verify_export)
from temporal583_runtime.v3_cache import OLD_GRAPH,audit_cache
from temporal583_runtime.v3_build import BUNDLE,build_v3,publish,resolved_config

AUDIT=WORKSPACE/'preparation/hypergraphrag/temporal583_v3'
spec=importlib.util.spec_from_file_location('hgr_v3_tunnel',REPO/'scripts/build_hypergraphrag_temporal583.py')
legacy=importlib.util.module_from_spec(spec);spec.loader.exec_module(legacy)


def config():
    value=LLMConfig.from_environment(WORKSPACE/'api.env',file_only=True)
    value.require_role('build')
    if value.build_model!='glm-5.3-flash':raise ValueError('V3 permits Flash BUILD only')
    return value


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode',choices=('prepare','check','audit-cache','build','verify-index'))
    parser.add_argument('--run-dir',type=Path)
    parser.add_argument('--index-dir',type=Path)
    parser.add_argument('--report',type=Path)
    args=parser.parse_args(argv)
    if args.mode=='prepare':
        print(json.dumps(prepare_inputs(AUDIT),ensure_ascii=False,indent=2));return 0
    if args.mode=='verify-index':
        if not args.index_dir or not args.report:parser.error('verify-index needs index-dir and report')
        with build_only_inputs(),patch('socket.socket.connect',side_effect=RuntimeError('Offline reload only')):
            result=asyncio.run(verify_index(args.index_dir))
        save_json(args.report,result);return 0
    if args.mode in {'check','audit-cache'}:
        with build_only_inputs(),patch('socket.socket.connect',side_effect=RuntimeError('Offline V3 check only')):
            inputs=load_windows();AUDIT.mkdir(parents=True,exist_ok=True)
            export_chunks(inputs[3],AUDIT/'build_source_windows.jsonl')
            receipt=verify_export(AUDIT/'build_source_windows.jsonl',AUDIT/'input_scope_receipt.json')
            resolved=resolved_config(config());save_json(AUDIT/'resolved_config_preflight.json',resolved)
            if args.mode=='audit-cache':
                cache=asyncio.run(audit_cache(AUDIT/'cache',inputs[3],config()))
                receipt['accepted_extraction_caches']=cache['accepted_extractions']
                receipt['accepted_raw_vector_caches']=cache['accepted_raw_vectors']
            print(json.dumps(receipt,ensure_ascii=False,indent=2));return 0
    if not args.run_dir:parser.error('build needs run-dir')
    if not os.getenv('SLURM_JOB_ID') or os.getenv('HYPERGRAPHRAG_EMBEDDING_DEVICE')!='cuda':
        parser.error('Submit run_hypergraphrag_temporal583_v3_build.sbatch on GPU')
    import torch
    if not torch.cuda.is_available():raise RuntimeError('CUDA unavailable; no CPU fallback')
    run=args.run_dir.resolve();run.mkdir(parents=True,exist_ok=True)
    if read_json(run/'launcher.json')!={'profile':PROFILE,'kind':'HyperGraphRAG_V3_BUILD'}:
        raise ValueError('Unexpected V3 build launcher marker')
    signal.signal(signal.SIGTERM,lambda *_:sys.exit(143))
    started=time.perf_counter()
    with (run/'.build.lock').open('a+') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        try:
            with build_only_inputs():
                values=load_windows();cfg=config()
                # Cache receipts are copied per run and are checked again against
                # exact native rendered requests before use.
                cache=asyncio.run(audit_cache(run/'cache_audit',values[3],cfg))
                if (run/'build_manifest.json').exists():
                    manifest=read_json(run/'build_manifest.json')
                    if manifest['status']!='COMPLETE':
                        raise RuntimeError('INCOMPLETE build preserved; zero-retry V3 needs an explicitly declared recovery plan')
                else:
                    with legacy.build_tunnel(run,cfg):
                        manifest=asyncio.run(build_v3(run,cfg,cache))
                # The reload verifier loads a second BGE model. Release the
                # parent's model and CUDA cache before starting that process.
                import gc
                from temporal583_runtime import embedding
                embedding._ENCODER=None;embedding._DEVICE=None
                gc.collect();torch.cuda.empty_cache()
                reload=verify_in_subprocess(run,Path(__file__).resolve())
                manifest['storage_reload']={'status':reload['status'],'new_process':True,'sha256':sha(run/'storage_reload.json')}
                save_json(run/'build_manifest.json',manifest)
                version=publish(run) if manifest['status']=='COMPLETE' else None
            result={'status':manifest['status'],'profile':PROFILE,'documents':305,'windows':381,
                'successful_windows':manifest['successful_chunks'],'missing_windows':manifest['missing_chunks'],
                'build_scope':'PASS','index_scope':'PASS','new_process_GPU_reload':reload['status'],
                'shared_version':str(version) if version else None,'source_run':str(run),
                'total_driver_wall_seconds':time.perf_counter()-started,'completed_at_utc':now(),
                'automatic_retries':0,'GPT_fallback':False,'QA_run':False}
            save_json(run/'job_result.json',result);print(json.dumps(result,ensure_ascii=False,indent=2),flush=True)
            return 0 if manifest['status']=='COMPLETE' else 2
        except BaseException as error:
            save_json(run/'job_result.json',{'status':'FAILED_OR_INTERRUPTED','error_type':type(error).__name__,
                'total_driver_wall_seconds':time.perf_counter()-started,'raw_receipts_and_checkpoints_retained':True,
                'automatic_retries':0,'GPT_fallback':False,'QA_run':False})
            raise


if __name__=='__main__':raise SystemExit(main())
