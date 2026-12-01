#!/usr/bin/env python3
"""Fresh583-question V3 QA on a pinned complete graph, then frozen offline scoring."""
import argparse
import asyncio
from collections import Counter
from dataclasses import replace
import fcntl
import importlib.util
import json
import os
from pathlib import Path
import signal
import sys
from unittest.mock import patch

REPO=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(REPO))
from temporal583_runtime.graph_bundle import read_json,save_json,verify_version
from temporal583_runtime.llm import LLMConfig,wire_body,capacity_check
from temporal583_runtime.online import generate
from temporal583_runtime.online_reporting import RunTimings
from temporal583_runtime.online_scoring import forbid_gold,freeze,score_and_report,report
from temporal583_runtime.v3_inputs import PROFILE,INPUTS
from temporal583_runtime.v3_online import (GRAPH,RULES,PROTOCOL,OUT_NAME,preflight,queries,
    verify_frozen_artifacts)

spec=importlib.util.spec_from_file_location('hgr_v3_qa_tunnel',REPO/'scripts/build_hypergraphrag_temporal583.py')
tunnel=importlib.util.module_from_spec(spec);spec.loader.exec_module(tunnel)


def config():
    cfg=LLMConfig.from_environment(REPO.parent/'api.env',file_only=True);cfg.require_role('online')
    if cfg.online_model!='gpt-5.6-terra':raise ValueError('V3 requires Terra for every online LLM stage')
    for stage in ('query_keywords','final_answer'):
        body=wire_body(cfg,stage,[{'role':'user','content':'LOCAL_CONFIG_ONLY'}])
        capacity_check(cfg,stage,body,evidence='' if stage=='final_answer' else None)
    return cfg


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode',choices=('check','run'));parser.add_argument('--run-dir',type=Path)
    args=parser.parse_args(argv)
    if args.mode=='check':
        with forbid_gold(),patch('socket.socket.connect',side_effect=RuntimeError('Offline V3 QA preflight')):
            audit=preflight();config()
        print(json.dumps({k:v for k,v in audit.items() if k not in ('index_sha256','source_sha256')},ensure_ascii=False,indent=2))
        return 0
    if not os.getenv('SLURM_JOB_ID') or os.getenv('HYPERGRAPHRAG_EMBEDDING_DEVICE')!='cuda':
        parser.error('Submit run_hypergraphrag_temporal583_v3_qa.sbatch with Slurm GPU')
    if not args.run_dir:parser.error('run needs --run-dir')
    import torch
    if not torch.cuda.is_available():raise RuntimeError('CUDA required; no CPU fallback')
    run=args.run_dir.resolve()
    if read_json(run/'launcher.json')!={'profile':PROFILE,'kind':'HyperGraphRAG_V3_QA'}:
        raise ValueError('Unexpected V3 QA launcher')
    status=run/'experiment_status.json';out=run/'evaluated'/OUT_NAME
    if status.is_file() and read_json(status)['status']=='COMPLETE':
        print('V3 run already complete:',out/'protocol_report.md');return 0
    signal.signal(signal.SIGTERM,lambda *_:sys.exit(143))
    with (run/'.qa.lock').open('a+') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        cfg=config();timings=RunTimings(run)
        try:
            save_json(status,{'status':'RUNNING','profile':PROFILE,'graph_version':str(GRAPH),'graph_rebuilt':False})
            with forbid_gold():
                audit=timings.timed('preflight_without_gold',lambda:preflight(run_dir=run))
                save_json(run/'resolved_config.json',{'profile':PROFILE,'fixed_graph':str(GRAPH),
                    'graph_manifest_sha256':audit['graph_manifest_sha256'],'source_sha256':audit['source_sha256'],
                    'online_api':cfg.public(),'HTTP_concurrency':1,'automatic_retries':0,'judge':False,
                    'embedding_batch_size':4,'mode':'hybrid','top_k':60,'native_category_tokens':4000,
                    'source_metadata_policy':audit['source_metadata_policy'],
                    'public_source_metadata':audit['public_source_metadata'],
                    'extraction_model_counts':audit['extraction_model_counts'],'scoring_protocol':str(PROTOCOL)})
                with tunnel.build_tunnel(run,replace(cfg,build_url=cfg.online_url)):
                    predictions=timings.timed('online_without_gold',lambda:asyncio.run(generate(run,cfg,
                        graph=GRAPH,queries=queries(),scope_preflight=preflight,corpus_profile=PROFILE,rules_file=RULES,
                        include_source_metadata=True)))
                out=timings.timed('freeze_before_gold',lambda:freeze(run,predictions,queries(),
                    rules_file=RULES,output_name=OUT_NAME))
                verify_frozen_artifacts(run,out)
            timings.timed('offline_score_and_report',lambda:score_and_report(run,out,
                documents_path=INPUTS/'corpus_305.jsonl',protocol_text_path=PROTOCOL))
            timings.timed('verify_frozen_graph_after_score',lambda:verify_version(GRAPH))
            timings.persist('COMPLETE');report(run,out)
            save_json(status,{'status':'COMPLETE','profile':PROFILE,'question_count':583,
                'graph_version':str(GRAPH),'graph_rebuilt':False,'report':str(out/'protocol_report.md'),
                'raw_answer_API_status_counts':dict(Counter(p['prediction_status'] for p in predictions)),
                'evaluation_model_API_calls':0})
            print('V3 FINAL REPORT:',out/'protocol_report.md',flush=True)
            return 0
        except BaseException as error:
            timings.persist('FAILED_OR_INTERRUPTED')
            save_json(status,{'status':'FAILED_OR_INTERRUPTED','profile':PROFILE,
                'error_type':type(error).__name__,'per_question_checkpoints_retained':True,
                'graph_rebuilt':False,'automatic_retries':0})
            raise


if __name__=='__main__':raise SystemExit(main())
