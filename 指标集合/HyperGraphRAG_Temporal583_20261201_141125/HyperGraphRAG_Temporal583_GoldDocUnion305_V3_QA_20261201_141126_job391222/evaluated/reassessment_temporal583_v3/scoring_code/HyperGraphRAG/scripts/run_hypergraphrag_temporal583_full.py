#!/usr/bin/env python3
"""One fresh583-question run using a frozen graph, then protocol offline scoring."""
import argparse
import asyncio
from dataclasses import replace
import importlib.util
import os
from pathlib import Path
import signal
import sys
import time
from unittest.mock import patch

REPO=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(REPO))
from temporal583_runtime.graph_bundle import read_json,save_json,verify_version
from temporal583_runtime.llm import LLMConfig
from temporal583_runtime.online import GRAPH,generate,preflight
from temporal583_runtime.online_scoring import forbid_gold,freeze,score_and_report,report
from temporal583_runtime.online_reporting import RunTimings
from temporal583_runtime.data import load_online_queries

spec=importlib.util.spec_from_file_location('full_query_tunnel',REPO/'scripts/build_hypergraphrag_temporal583.py')
build_entry=importlib.util.module_from_spec(spec);spec.loader.exec_module(build_entry)


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode',choices=('check','run'))
    parser.add_argument('--run-dir',type=Path)
    args=parser.parse_args(argv)
    if args.mode=='check':
        import json
        with forbid_gold(),patch('socket.socket.connect',side_effect=RuntimeError('Offline preflight')):
            result=preflight()
            config=LLMConfig.from_environment(REPO.parent/'api.env',file_only=True)
            config.require_role('online')
        print(json.dumps({k:v for k,v in result.items() if k not in ('source_sha256','index_sha256')},ensure_ascii=False,indent=2))
        return 0
    if not os.getenv('SLURM_JOB_ID') or os.getenv('HYPERGRAPHRAG_EMBEDDING_DEVICE')!='cuda':
        parser.error('Submit scripts/run_hypergraphrag_temporal583_full.sbatch with a GPU allocation')
    if args.run_dir is None:parser.error('run requires --run-dir')
    import torch
    if not torch.cuda.is_available():raise RuntimeError('CUDA unavailable; no CPU fallback')
    run=args.run_dir.resolve()
    if read_json(run/'launcher.json')!={'kind':'HyperGraphRAG_TEMPORAL583_ONLINE_EVALUATION'}:
        raise ValueError('Unexpected run marker')
    status_path=run/'experiment_status.json'
    if status_path.exists() and read_json(status_path)['status']=='COMPLETE':
        print('Already complete:',run/'evaluated/reassessment_v1/protocol_report.md');return 0
    signal.signal(signal.SIGTERM,lambda *_:sys.exit(143))
    config=LLMConfig.from_environment(REPO.parent/'api.env',file_only=True);config.require_role('online')
    started=time.perf_counter();timings=RunTimings(run);timed=timings.timed
    try:
        save_json(status_path,{'status':'RUNNING','graph_version':str(GRAPH),'graph_rebuilt':False})
        with forbid_gold():
            timed('preflight_without_gold',preflight)
            # OPTIONS reachability and login-node SOCKS use exactly the existing
            # tunnel implementation, selecting the ONLINE endpoint for this run.
            tunnel_config=replace(config,build_url=config.online_url)
            with build_entry.build_tunnel(run,tunnel_config):
                predictions=timed('online_without_gold',lambda:asyncio.run(generate(run,config)))
            out=timed('freeze_before_gold',lambda:freeze(run,predictions,load_online_queries()))
        timed('offline_score_and_report',lambda:score_and_report(run,out))
        timed('verify_frozen_graph_after_scoring',lambda:verify_version(GRAPH))
        # The first report is written inside the measured scoring phase. Refresh
        # only the report after that phase completes, so it includes its duration.
        # This final refresh/flush is explicitly outside the timing snapshot.
        timings.persist('COMPLETE')
        report(run,out)
        save_json(status_path,{'status':'COMPLETE','question_count':583,'graph_rebuilt':False,
            'graph_version':str(GRAPH),'report':str(out/'protocol_report.md'),
            'raw_answer_api_status_counts':dict(__import__('collections').Counter(p['prediction_status'] for p in predictions)),
            'evaluation_model_api_calls':0,'driver_elapsed_seconds':time.perf_counter()-started})
        print('Final report:',out/'protocol_report.md',flush=True)
        return 0
    except BaseException as error:
        timings.persist('FAILED_OR_INTERRUPTED')
        save_json(status_path,{'status':'FAILED_OR_INTERRUPTED','error_type':type(error).__name__,
            'completed_phases':timings.current['stages'],'per_question_checkpoints_retained':True,
            'driver_elapsed_seconds':time.perf_counter()-started})
        raise


if __name__=='__main__':raise SystemExit(main())
