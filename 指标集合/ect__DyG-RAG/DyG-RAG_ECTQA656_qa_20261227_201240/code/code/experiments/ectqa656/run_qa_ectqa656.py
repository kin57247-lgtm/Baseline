"""DyG-RAG ECT-QA Local base. Offline checks unless --run explicitly enables Terra."""
import argparse
import asyncio
from collections import Counter
import json
import logging
import os
from pathlib import Path
import random
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
from threading import Event, Thread
import time

import httpx2 as httpx

from experiments.graph_checks import check_graph
from experiments.temporal583.job_progress import JobProgress, create_run_directory, write_json
from experiments.temporal583.qa_resume import exclusive_resume
from .controlled_build import graph_options, local_embedding, make_graph, query_params, request_body
from .inputs import (C, COMMON, EXEC, HAND, REPO, corpus, credential, digest,
                     questions, read, require, sha)
from .prepare_ectqa656 import models, release
from .qa_calls import PLAN, ANSWER, QA_RETRIES, Calls, history, receipt_ref, retryable, observe_retrieval, one
from .run_build_ectqa656 import ROOT, now, output
from .supplement_terra import OUT as BUILD

PREFIX = 'DyG-RAG_ECTQA656_qa_'
INDEX = BUILD/'index'
N = C['counts']['queries']
PIN = 'e314ab20b7eda9f1c1d6db6067fc1dae48a25ee0700d8837d14e2ff343a83e5f'


def offline_tokenizer():
    # tiktoken otherwise attempts a download on a cache miss, even in HF offline mode.
    name = 'fb374d419588a4632f3f557e76b4b70aebbca790'
    expected = '446a9538cb6c348e3516120d7c08b09f57c36495e2acfffe59a5bf8b0cfb1a2d'
    for folder in [os.getenv('TIKTOKEN_CACHE_DIR'), Path.home()/'AppData/Local/Temp/data-gym-cache']:
        if folder and (Path(folder)/name).is_file() and sha(Path(folder)/name)==expected:
            os.environ['TIKTOKEN_CACHE_DIR'] = str(folder)
            return
    raise FileNotFoundError('Set TIKTOKEN_CACHE_DIR to the verified local o200k_base cache')


def preflight(stage):
    offline_tokenizer()
    import tiktoken
    from graphrag.prompt import PROMPTS
    require(sha(BUILD/'run.json')==PIN, 'Mixed graph manifest changed')
    build = read(BUILD/'run.json')
    require(build['status']=='completed' and build['mixed_build'] and
            build['graph_options']==graph_options() and build['successful_windows']==697 and
            build['terra_attempts']==13 and build['terra_retries']==0, 'Wrong graph')
    require(sha(output(BUILD,'request_ledger.jsonl'))==build['ledger_sha256'],'Build ledger changed')
    for name,h in build['index_sha256'].items():
        require(sha(INDEX/name)==h, name)
    require(check_graph(INDEX,9644,42130)==build['graph_checks'], 'Graph mismatch')
    docs,chunks = corpus()
    require(docs==read(INDEX/'kv_store_full_docs.json') and chunks==read(INDEX/'kv_store_text_chunks.json'),
            'Index source mismatch')
    qs = questions()
    info = release(stage)
    encoder = tiktoken.get_encoding(COMMON['tokenizer'])
    prompts = {k:PROMPTS[k] for k in ('dynamic_QA','time_entity_extraction','time_entity_extraction_examples',
                                     'dynamic_event_units')}
    write_json(stage/'native_prompts.json',prompts)
    params = {}
    for role in (PLAN,ANSWER):
        params[role] = request_body(role,'')
        del params[role]['messages']
    cfg = dict(release=info, models=models(), graph_build=BUILD.name, mixed_build=True,
               graph_sha256=PIN, index_sha256=build['index_sha256'], graph_checks=build['graph_checks'],
               prompt_sha256={k:digest(v if isinstance(v,str) else json.dumps(v,ensure_ascii=False))
                              for k,v in prompts.items()},
               method=C['method'], common=COMMON, time_policy=C['time_policy'], query_param=vars(query_params()),
               graph_options=graph_options(), request_params=params, seed=EXEC['seed'],
               qa_concurrency=1, automatic_retries=QA_RETRIES, sdk_retries=0,
               handoff_retries=COMMON['automatic_retries'],
               retry_policy='User override for both online stages. Retry transport errors, HTTP 408, 425, 429 '
                            'and 5xx with exponential backoff. Never replay a pending request over the network.',
               counts=C['counts'], reads_labels=False,
               ranking='Window event frequency descending before top_k. Ties follow native first occurrence. '
                       'Timeline events are in prompt order without relevance scores.',
               adaptation='Joint time/entity extraction uses query_keywords. Native Time-CoT and full response. '
                          'Drop trailing whole chunks then events only if joint budget requires it. '
                          'ABSTAIN indicates explicit provider refusal or a fixed visible abstention prefix. '
                          'No judge, answer extraction or scoring.')
    return qs,chunks,cfg,encoder


def prepare(run, stage, cfg, qs):
    (run/'ledger').mkdir()
    (run/'records').mkdir()
    (run/'provenance').mkdir()
    shutil.copytree(stage,run/'code')
    (run/'code/reproduce.txt').write_text(
        "From the pinned DyG-RAG checkout with the supplied patch and experiments directory, "
        "restore the verified mixed build, local snapshots and handoff at their recorded paths.\n"
        "PowerShell: .\\experiments\\ectqa656\\run_qa_ectqa656.ps1 -Run\n"
        "Resume: .\\experiments\\ectqa656\\run_qa_ectqa656.ps1 -Run -Resume\n", encoding='utf8')
    shutil.copy2(output(BUILD,'request_ledger.jsonl'),run/'ledger/build.jsonl')
    shutil.copytree(BUILD,run/'provenance/build',ignore=shutil.ignore_patterns(
        '*.lock','*_request_ledger.jsonl','terra','terra_ledger.jsonl'))
    write_json(output(run,'samples.json'),qs)
    write_json(output(run,'config.json'),cfg)
    write_json(run/'run.json',dict(task_id=C['task_id'],run_id=run.name,started_at=now(),status='running',
                                   sessions=[],**cfg))


def record_file(run,i):
    return run/'records'/f'{run.name}_record_{i:04d}.json'


def validate_record(run,i,q):
    rec = read(record_file(run,i))
    row = rec['result']
    require(all(row[k]==v for k,v in q.items()) and digest(row['answer_context'])==row['context_sha256']
            and sha(run/'provenance'/f'{i:04d}.json')==rec['trace_sha256'], 'Record mismatch')
    rows = history(run,i,q['query_id'])
    require(rows and not retryable(rows[-1]) and
            rows[-1]['role']==(ANSWER if row['retrieval_status']=='OK' else PLAN),
            'Incomplete request history')
    refs = [receipt_ref(i,r['role'],r['attempt']) for r in rows]
    require(row['ledger_refs']==refs and row['ledger_ref']==refs[-1] and
            len(rec['receipt_sha256'])==len(refs), 'Invalid receipt list')
    for ref,h in zip(refs,rec['receipt_sha256'],strict=True):
        require(sha(run/ref)==h,'Receipt changed')
    if rows[-1]['role']==ANSWER:
        msg = rows[-1]['request']['body']['messages'][0]['content']
        require(row['raw_response']==rows[-1].get('visible_content','') and
                row['status']==rows[-1]['status'], 'Answer mismatch')
        if row['answer_context']:
            require(msg[row['message_start']:row['message_end']]==row['answer_context'], 'Context mismatch')
    return rec,rows


def resume_state(run,qs,cfg):
    meta = read(run/'run.json')
    require(meta['run_id']==run.name and meta['status'] in ('running','interrupted') and
            all(meta[k]==v for k,v in cfg.items()) and read(output(run,'config.json'))==cfg,
            'Frozen run or changed QA code, inputs, environment or settings')
    require(sha(run/'ledger/build.jsonl')==read(BUILD/'run.json')['ledger_sha256'],'Build ledger copy changed')
    for name,h in cfg['index_sha256'].items():
        require(sha(run/'provenance/build/index'/name)==h,'Changed index copy')
    done = len(list((run/'records').glob('*.json')))
    require(done<=len(qs),'Too many records')
    state = None
    failures = 0
    expected = set()
    for i,q in enumerate(qs[:done],1):
        rec,_ = validate_record(run,i,q)
        expected.update(rec['result']['ledger_refs'])
        failures += rec['result']['status'] in ('FAILED','NO_RECEIPT')
        state = rec['rng']
    extra = {f'ledger/{p.name}' for p in (run/'ledger').glob('*.json')}-expected
    if extra:
        require(done<len(qs),'Unexpected receipts')
        partial = history(run,done+1,qs[done]['query_id'])
        require(extra=={receipt_ref(done+1,r['role'],r['attempt']) for r in partial},
                'Unexpected receipts or retry gap')
    return done,failures,state


async def execute(run,qs,chunks,cfg,encoder,progress):
    done,failed,state = resume_state(run,qs,cfg)
    progress.processed,progress.reused,progress.failures = done,done-failed,failed
    if done==len(qs):
        return
    token = credential('online')
    require(token,'Missing ANSWER_API_KEY')
    progress.set_stage('加载本地 BGE-M3、交叉编码器与混合图')
    async def blocked(*a,**kw):
        raise RuntimeError('Unexpected model callback')
    await asyncio.to_thread(local_embedding()._load_model)
    rag = await asyncio.to_thread(make_graph,run/'provenance/build/index',blocked)
    observe_retrieval(rag)
    g = rag.event_dynamic_graph._graph
    require((len(g),g.number_of_edges())==(9644,42130) and rag.query_reference_date=='static'
            and rag.if_timeline_events and rag.enable_graph_traversal and not rag.llm_response_cache,
            'Invalid native retrieval setup')
    param = query_params()
    if state:
        random.setstate((state[0],tuple(state[1]),state[2]))
    else:
        random.seed(cfg['seed'])
    async with httpx.AsyncClient(transport=httpx.AsyncHTTPTransport(retries=0),follow_redirects=False,
                                 timeout=httpx.Timeout(600,connect=25)) as client:
        for i,q in enumerate(qs[done:],done+1):
            progress.set_stage(f'第 {i} 题，时间与实体抽取、图检索和回答')
            calls = Calls(run,i,q,rag,chunks,encoder,client,token,log=progress.set_stage)
            row,trace,elapsed = await one(calls,param)
            trace_file = run/'provenance'/f'{i:04d}.json'
            write_json(trace_file,json.loads(json.dumps(trace,ensure_ascii=False,allow_nan=False,
                                                         default=lambda x:x.tolist())))
            write_json(record_file(run,i),dict(result=row,rng=random.getstate(),elapsed_seconds=elapsed,
                       trace_sha256=sha(trace_file),receipt_sha256=[sha(run/r) for r in row['ledger_refs']]))
            status = row['status']
            progress.sample_complete(sample_id=q['query_id'],status='success' if status in ('OK','ABSTAIN')
                                     else status,elapsed_seconds=elapsed,error=row['error'])
            if calls.rows[-1]['http_status'] in (401,402,403,404):
                raise RuntimeError('Check provider credentials, quota or endpoint before resuming')


def finalize(run,qs,cfg):
    done,_,_ = resume_state(run,qs,cfg)
    require(done==N,'Incomplete results')
    counts,ids,failed = Counter(),set(),[]
    usage = {r:dict(attempts=0,retries=0,missing_usage=0,known_tokens=Counter(),statuses=Counter())
             for r in (PLAN,ANSWER)}
    temp = run/'results.jsonl.tmp'
    with temp.open('w',encoding='utf8',newline='\n') as f:
        for i,q in enumerate(qs,1):
            rec,rows = validate_record(run,i,q)
            row = rec['result']
            counts[row['status']] += 1
            if row['error']:
                failed.append({k:row[k] for k in ('query_id','error','status','ledger_ref')})
            for r in rows:
                require(r['client_request_id'] not in ids,'Repeated request ID')
                ids.add(r['client_request_id'])
                stage = usage[r['role']]
                stage['attempts'] += 1
                stage['retries'] += int(r['attempt']>1)
                stage['statuses'][r['status']] += 1
                stage['missing_usage'] += int(not r['usage'])
                for k in ('prompt_tokens','completion_tokens','total_tokens'):
                    stage['known_tokens'][k] += (r['usage'] or {}).get(k) or 0
            f.write(json.dumps(row,ensure_ascii=False,allow_nan=False)+'\n')
    temp.replace(run/'results.jsonl')
    write_json(output(run,'failures.json'),failed)
    build = read(BUILD/'run.json')
    write_json(run/'costs.json',dict(build_glm=build['base_ledger'],build_terra=build['terra_ledger'],
                                    online=usage,monetary_cost=None))
    result = subprocess.check_output([sys.executable,'-B','-X','utf8',str(HAND/'verify.py'),
                                      C['task_id'],str(run/'results.jsonl')])
    (run/'verification.txt').write_bytes(result)
    return dict(counts=dict(counts),online_attempts=len(ids),results_sha256=sha(run/'results.jsonl'),
                verified=True,finished_at=now(),scored=False)


def checksums(run):
    path = run/'checksums.sha256'
    temporary = run/'checksums.sha256.tmp'
    with temporary.open('w',encoding='utf8',newline='\n') as f:
        for p in sorted(run.rglob('*')):
            if p.is_file() and p!=path and p.name!='.resume.lock' and p.suffix!='.tmp':
                f.write(sha(p)+'  '+p.relative_to(run).as_posix()+'\n')
    temporary.replace(path)


def launch(run, stage, bundle, started):
    qs,chunks,cfg,encoder = bundle
    with exclusive_resume(run):
        meta = read(run/'run.json')
        require(meta['status'] in ('running','interrupted') and meta['run_id']==run.name,
                'Already completed or wrong run')
        require(all(meta[k]==v for k,v in cfg.items()), 'Run signature changed')
        progress = JobProgress(run,run.name,N,started)
        stop = Event()
        def pulse():
            while not stop.wait(30):
                progress.set_stage('等待当前阶段完成')
        thread = Thread(target=pulse,daemon=True)
        thread.start()
        logging.basicConfig(level=logging.WARNING,filename=run/'native_warnings.log',encoding='utf8')
        try:
            progress.set_stage('校验检查点与混合图副本')
            asyncio.run(execute(run,qs,chunks,cfg,encoder,progress))
            progress.set_stage('汇总 656 题并运行交接自检')
            for rel,h in read(stage/'code_sha256.json').items():
                require(sha(REPO/rel)==h,'Code changed during QA')
            details = finalize(run,qs,cfg)
        except BaseException as exc:
            stop.set()
            thread.join()
            meta['sessions'].append(progress.finish('interrupted',dict(error_type=type(exc).__name__)))
            meta.update(status='interrupted')
            write_json(run/'run.json',meta)
            raise
        stop.set()
        thread.join()
        status = 'completed_with_failures' if progress.failures else 'completed'
        meta['sessions'].append(progress.finish(status))
        meta.update(status=status,**details)
        write_json(output(run,'metrics.json'),details)
        write_json(run/'run.json',meta)
        checksums(run)
        print('Verified:',run/'results.jsonl',details['counts'],flush=True)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--run',action='store_true',help='Allow paid Terra QA')
    choice = cli.add_mutually_exclusive_group()
    choice.add_argument('--resume',action='store_true',help='Resume the only unfinished ECT QA job')
    choice.add_argument('--resume-dir',type=Path)
    args = cli.parse_args()
    os.environ.update(HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',HF_HUB_DISABLE_TELEMETRY='1')
    require(os.environ.get('PYTHONHASHSEED')=='42','Use run_qa_ectqa656.ps1')
    started = time.monotonic()
    run = args.resume_dir.resolve() if args.resume_dir else None
    if run:
        require(run.is_dir() and run.parent==ROOT and run.name.startswith(PREFIX),'Wrong ECT QA directory')
    print('离线检查输入、混合图、提示、代码及模型文件……',flush=True)
    with TemporaryDirectory(prefix='dyg_qa_check_') as temp:
        stage = Path(temp)
        bundle = preflight(stage)
        qs,_,cfg,_ = bundle
        existing = [p for p in ROOT.glob(PREFIX+'*') if (p/'run.json').is_file()]
        if args.resume:
            unfinished = [p for p in existing if read(p/'run.json')['status'] in ('running','interrupted')]
            require(len(unfinished)==1,'Expected one interrupted run. Otherwise specify -ResumeDir.')
            run = unfinished[0]
        if not args.run:
            print(json.dumps(dict(preflight='passed',counts=C['counts'],index=str(INDEX),
                  graph=cfg['graph_checks'],requests=cfg['request_params'],qa_concurrency=1,retries=QA_RETRIES,
                  credential_present=bool(credential('online')),external_calls=0,
                  saved_questions=resume_state(run,qs,cfg)[0] if run else None),indent=2,ensure_ascii=False))
            return
        require(credential('online'),'Missing ANSWER_API_KEY')
        fresh = run is None
        if fresh:
            with exclusive_resume(ROOT):
                require(not any((p/'run.json').exists() or (p/'ledger').exists()
                                for p in ROOT.glob(PREFIX+'*')),
                        'An ECT QA run already exists. Use -Run -Resume for an unfinished run.')
                run,_,_ = create_run_directory(ROOT,'DyG-RAG','ECTQA656','qa')
                print('QA directory:',run,flush=True)
                prepare(run,stage,cfg,qs)
        else:
            print('Resume directory:',run,flush=True)
        launch(run,stage,bundle,started)


if __name__=='__main__':
    main()
