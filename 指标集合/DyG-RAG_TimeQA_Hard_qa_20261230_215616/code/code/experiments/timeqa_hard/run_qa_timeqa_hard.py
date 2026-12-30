"""DyG-RAG TimeQA-Hard. Offline checks unless --run explicitly enables Terra."""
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
from .progress import JobProgress
import time

import httpx2 as httpx

from experiments.graph_checks import check_graph
from experiments.temporal583.job_progress import create_run_directory, write_json
from experiments.temporal583.qa_resume import exclusive_resume
from .controlled_build import graph_options, local_embedding, make_graph, query_params, request_body
from .inputs import (C, COMMON, EXEC, HAND, REPO, corpus, credential, digest,
                     questions, read, require, sha, offline_tokenizer)
from .prepare_timeqa_hard import models, release
from .qa_calls import PLAN, ANSWER, QA_RETRIES, Calls, history, receipt_ref, observe_retrieval, one
from .run_build_timeqa_hard import ROOT, now, output
from .run_build_timeqa_hard import PREFIX as BUILD_PREFIX
from .usage import all_rows, write_usage

PREFIX = 'DyG-RAG_TimeQA_Hard_qa_'
N = C['counts']['queries']


def select_build(path):
    if not path:
        choices=[p for p in ROOT.glob(BUILD_PREFIX+'*') if (p/'sealed.sha256').is_file() and (p/'index').is_dir()]
        require(len(choices)==1,'Select a sealed TimeQA-Hard build with -BuildDir')
        path=choices[0]
    path=path.resolve()
    require(path.parent==ROOT.resolve() and path.name.startswith(BUILD_PREFIX),'Invalid build directory')
    return path


def preflight(stage,folder):
    offline_tokenizer()
    import tiktoken
    from graphrag.prompt import PROMPTS
    index=folder/'index'
    pin=sha(folder/'run.json')
    require((folder/'sealed.sha256').read_text(encoding='utf8').strip()==pin+'  run.json','Build seal')
    build=read(folder/'run.json')
    require(build['task_id']==C['task_id'] and build['run_id']==folder.name and
            build['status'] in ('completed','completed_with_failures') and
            build['graph_options']==graph_options() and build['total']==C['counts']['windows'] and
            build['ledger']['windows_recorded']==build['total'] and
            build['prompt_sha256']==sha(REPO/'graphrag/prompt.py') and
            build['config_sha256']==sha(output(folder,'config.json')) and
            build['ledger_sha256']==sha(output(folder,'request_ledger.jsonl')), 'Build mismatch')
    for name,h in build['index_sha256'].items():
        require(sha(index/name)==h,name)
    checks=build['graph_checks']
    require(check_graph(index,checks['nodes'],checks['edges'])==checks,'Graph mismatch')
    docs,chunks = corpus()
    require(docs==read(index/'kv_store_full_docs.json') and chunks==read(index/'kv_store_text_chunks.json'),
            'Index source mismatch')
    qs = questions()
    info = release(stage)
    for k in ('manifest_sha256','commit','config_sha256','patch_sha256','code_sha256','versions'):
        require(info[k]==build['release'][k],'Different build and QA versions: '+k)
    require(all(info['input_sha256'][k]==h for k,h in build['release']['input_sha256'].items()),'Corpus changed')
    encoder = tiktoken.get_encoding(COMMON['tokenizer'])
    prompts = {k:PROMPTS[k] for k in ('dynamic_QA','time_entity_extraction','time_entity_extraction_examples',
                                     'dynamic_event_units')}
    write_json(stage/'native_prompts.json',prompts)
    params = {}
    for role in (PLAN,ANSWER):
        params[role] = request_body(role,'')
        del params[role]['messages']
    cfg = dict(release=info, models=models(), graph_build=folder.name, mixed_build=build['mixed_build'],
               protocol=C['protocol'], build_failures=build['ledger']['windows_failed'],
               build_ledger_sha256=build['ledger_sha256'],build_params=COMMON['model_roles']['build'],
               graph_sha256=pin, index_sha256=build['index_sha256'], graph_checks=build['graph_checks'],
               prompt_sha256={k:digest(v if isinstance(v,str) else json.dumps(v,ensure_ascii=False))
                              for k,v in prompts.items()},
               method=C['method'], common=COMMON, time_policy=C['time_policy'], query_param=vars(query_params()),
               graph_options=graph_options(), request_params=params, seed=EXEC['seed'],
               qa_concurrency=1, automatic_retries=QA_RETRIES, sdk_retries=0,
               handoff_retries=COMMON['automatic_retries'],
               retry_delays_seconds=EXEC['retry_delays_seconds'],
               protocol_deviation=EXEC['protocol_deviation'],automatic_fallback=False,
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
    shutil.copy2(REPO/'experiments/timeqa_hard/README.md',run/'code/reproduce.md')
    folder = ROOT/cfg['graph_build']
    shutil.copy2(output(folder,'request_ledger.jsonl'),run/'ledger/build.jsonl')
    b=run/'provenance/build'
    shutil.copytree(folder/'index',b/'index')
    for name in ('run.json','sealed.sha256'):
        shutil.copy2(folder/name,b/name)
    for suffix in ('config.json','failures.json'):
        shutil.copy2(output(folder,suffix),b/suffix)
    write_json(output(run,'samples.json'),qs)
    write_json(output(run,'config.json'),cfg)
    write_json(run/'preparing.json',dict(task_id=C['task_id'],run_id=run.name,started_at=now(),status='running',
                                   sessions=[],**cfg))


def record_file(run,i):
    return run/'records'/f'{run.name}_record_{i:04d}.json'


def validate_record(run,i,q):
    rec = read(record_file(run,i))
    row = rec['result']
    require(all(row[k]==v for k,v in q.items()) and digest(row['answer_context'])==row['context_sha256']
            and sha(run/'provenance'/f'{i:04d}.json')==rec['trace_sha256'], 'Record mismatch')
    rows = history(run,i,q['query_id'])
    require(rows and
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


def resume_state(run,qs,cfg,*,review=False):
    meta = read(run/'run.json')
    require(meta['run_id']==run.name and meta['status'] in (('completed_with_failures',) if review else ('running','interrupted')) and
            all(meta[k]==v for k,v in cfg.items()) and read(output(run,'config.json'))==cfg,
            'Frozen run or changed QA code, inputs, environment or settings')
    require(sha(run/'ledger/build.jsonl')==cfg['build_ledger_sha256'],'Build ledger copy changed')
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


def review_failures(source,qs,cfg):
    checked=set()
    for line in (source/'checksums.sha256').read_text(encoding='utf8').splitlines():
        h,name=line.split('  ',1)
        checked.add(name)
        require((source/name).resolve().is_relative_to(source.resolve()) and sha(source/name)==h,
                'Frozen QA source changed: '+name)
    require({'run.json','results.jsonl','ledger/build.jsonl'}<=checked and
            all(p.relative_to(source).as_posix() in checked for d in ('ledger','records','provenance')
                for p in (source/d).rglob('*') if p.is_file() and p.suffix!='.tmp'),'Incomplete checksum list')
    done,_,_=resume_state(source,qs,cfg,review=True)
    require(done==len(qs),'Incomplete source. Resume the unfinished run first.')
    targets={}
    for i,q in enumerate(qs,1):
        rec=read(record_file(source,i))
        r=rec['result']
        if r['status'] not in ('FAILED','NO_RECEIPT'):
            continue
        last=read(source/r['ledger_ref'])
        if last['status'] in ('FAILED','NO_RECEIPT') and not last.get('refusal') and last.get(
                'finish_reason') not in ('sensitive','content_filter'):
            targets[q['query_id']]=last['client_request_id']
    require(targets,'No eligible failed calls')
    return dict(source=source.name,targets=targets,approved_sha256=sha(source/'checksums.sha256'))


def copy_file(src,dst):
    if dst.exists():
        require(sha(src)==sha(dst),'Conflicting receipt')
    else:
        tmp=dst.with_suffix(dst.suffix+'.tmp')
        shutil.copyfile(src,tmp)
        tmp.replace(dst)


def inherit(run,parent,qs,cfg):
    done,_,_=resume_state(parent,qs,cfg)
    for i in range(1,done+1):
        copy_file(record_file(parent,i),record_file(run,i))
        copy_file(parent/'provenance'/f'{i:04d}.json',run/'provenance'/f'{i:04d}.json')
    for p in (parent/'ledger').glob('*.json'):
        copy_file(p,run/'ledger'/p.name)
    return read(parent/'run.json').get('manual_replay')


def restore_rng(state):
    random.setstate((state[0],tuple(state[1]),state[2]))


async def execute(run,qs,chunks,cfg,encoder,progress):
    done,failed,state = resume_state(run,qs,cfg)
    progress.processed,progress.reused,progress.failures = done,done-failed,failed
    if done:
        progress.set_stage(f'恢复断点，历史失败 {failed} 条保留待核账')
    plan=read(run/'run.json').get('manual_replay')
    if plan:
        source=ROOT/plan['source']
        require(source.resolve().parent==ROOT.resolve() and source.name.startswith(PREFIX) and
                review_failures(source,qs,cfg)==plan,'Source replay manifest changed')
    if done==len(qs):
        return
    token = credential('online')
    require(token,'Missing ANSWER_API_KEY')
    progress.set_stage('加载本地 BGE-M3、交叉编码器与TimeQA 图')
    async def blocked(*a,**kw):
        raise RuntimeError('Unexpected model callback')
    await asyncio.to_thread(local_embedding()._load_model)
    rag = await asyncio.to_thread(make_graph,run/'provenance/build/index',blocked)
    observe_retrieval(rag)
    g = rag.event_dynamic_graph._graph
    require((len(g),g.number_of_edges())==(cfg['graph_checks']['nodes'],cfg['graph_checks']['edges']) and rag.query_reference_date=='static'
            and rag.if_timeline_events and rag.enable_graph_traversal and not rag.llm_response_cache,
            'Invalid native retrieval setup')
    param = query_params()
    if state:
        restore_rng(state)
    else:
        random.seed(cfg['seed'])
    async with httpx.AsyncClient(transport=httpx.AsyncHTTPTransport(retries=0),follow_redirects=False,
                                 timeout=httpx.Timeout(600,connect=25)) as client:
        for i,q in enumerate(qs[done:],done+1):
            progress.set_stage(f'第 {i} 题，时间与实体抽取、图检索和回答')
            calls = Calls(run,i,q,rag,chunks,encoder,client,token,log=progress.retry)
            if plan:
                old,_=validate_record(source,i,q)
                calls.approved_id=plan['targets'].get(q['query_id'])
                for ref in old['result']['ledger_refs']:
                    copy_file(source/ref,run/ref)
                if not calls.approved_id:
                    copy_file(source/'provenance'/f'{i:04d}.json',run/'provenance'/f'{i:04d}.json')
                    copy_file(record_file(source,i),record_file(run,i))
                    restore_rng(old['rng'])
                    ok=old['result']['status'] in ('OK','ABSTAIN')
                    progress.sample_complete(sample_id=q['query_id'],status='success' if ok else 'FAILED',
                                             reused=ok,elapsed_seconds=0,error=old['result']['error'])
                    continue
            row,trace,elapsed = await one(calls,param)
            if plan:
                # A late successful plan must not change any subsequent graph walk.
                restore_rng(old['rng'])
            trace_file = run/'provenance'/f'{i:04d}.json'
            write_json(trace_file,json.loads(json.dumps(trace,ensure_ascii=False,allow_nan=False,
                                                         default=lambda x:x.tolist())))
            write_json(record_file(run,i),dict(result=row,rng=random.getstate(),elapsed_seconds=elapsed,
                       trace_sha256=sha(trace_file),receipt_sha256=[sha(run/r) for r in row['ledger_refs']]))
            status = row['status']
            progress.sample_complete(sample_id=q['query_id'],status='success' if status in ('OK','ABSTAIN')
                                     else status,elapsed_seconds=elapsed,
                                     error=(f"{row['last_stage']}，尝试 {row['attempts']} 次，{row['error']}"
                                            if row['error'] else None))


def finalize(run,qs,cfg):
    done,_,_ = resume_state(run,qs,cfg)
    require(done==N,'Incomplete results')
    counts,ids,failed = Counter(),set(),[]
    usage = {r:dict(attempts=0,retries=0,manual_resends=0,missing_usage=0,known_tokens=Counter(),statuses=Counter())
             for r in (PLAN,ANSWER)}
    temp = run/'results.jsonl.tmp'
    with temp.open('w',encoding='utf8',newline='\n') as f:
        for i,q in enumerate(qs,1):
            rec,rows = validate_record(run,i,q)
            row = rec['result']
            counts[row['status']] += 1
            if row['error']:
                failed.append({k:row[k] for k in ('query_id','error','status','last_stage','attempts','ledger_ref')})
            for r in rows:
                require(r['client_request_id'] not in ids,'Repeated request ID')
                ids.add(r['client_request_id'])
                stage = usage[r['role']]
                stage['attempts'] += 1
                stage['manual_resends'] += int(r['manual_resend'])
                stage['retries'] += int(r['retries']>0)
                stage['statuses'][r['status']] += 1
                stage['missing_usage'] += int(not r['usage'])
                for k in ('prompt_tokens','completion_tokens','total_tokens'):
                    stage['known_tokens'][k] += (r['usage'] or {}).get(k) or 0
            f.write(json.dumps(row,ensure_ascii=False,allow_nan=False)+'\n')
    temp.replace(run/'results.jsonl')
    write_json(output(run,'failures.json'),failed)
    build = read(run/'provenance/build/run.json')
    attempts=write_usage(run/'usage.csv',all_rows(run))
    require(attempts==len(ids)+build['ledger']['attempts_including_pending'],'Usage mismatch')
    write_json(run/'costs.json',dict(build=build['ledger'],online=usage,monetary_cost=None,
                                     protocol_deviation=EXEC['protocol_deviation']))
    result=subprocess.run([sys.executable,'-B','-X','utf8',str(HAND/'verify.py'),
                           C['task_id'],str(run/'results.jsonl')],capture_output=True)
    log=result.stdout+result.stderr
    (run/'verification.txt').write_bytes(log)
    incomplete=bool(counts['FAILED'] or counts['NO_RECEIPT'])
    require((result.returncode==0 and not incomplete) or
            (incomplete and b'INCOMPLETE: keep ledger' in log and b'ROW CHECK' in log),
            'Handoff validation failed. See verification.txt')
    return dict(protocol_deviation=EXEC['protocol_deviation'],counts_by_status={k:counts[k] for k in ['OK','ABSTAIN','FAILED','NO_RECEIPT']},
                online_attempts=len(ids),results_sha256=sha(run/'results.jsonl'),
                verified=not incomplete,structure_verified=True,finished_at=now(),scored=False)


def checksums(run):
    path = run/'checksums.sha256'
    temporary = run/'checksums.sha256.tmp'
    with temporary.open('w',encoding='utf8',newline='\n') as f:
        for p in sorted(run.rglob('*')):
            if p.is_file() and p!=path and p.name!='.resume.lock' and p.suffix!='.tmp':
                f.write(sha(p)+'  '+p.relative_to(run).as_posix()+'\n')
    temporary.replace(path)


def previous(args):
    runs=sorted((p for p in ROOT.glob(PREFIX+'*') if (p/'run.json').is_file()),reverse=True)
    source=args.retry_failed_from or args.resume_dir
    if source:
        source=source.resolve()
        require(source.parent==ROOT.resolve() and source in runs,'Select a TimeQA QA run')
        require(source==runs[0],'A newer checkpoint exists. Inspect it to avoid duplicate billing.')
    if args.fresh:
        require(not any(any((p/'ledger').glob('*.json')) for p in runs),
                'Fresh cannot repeat recorded requests. Resume or review failures.')
        return None
    if not source and runs and (args.run or args.resume):
        source=runs[0]
    if args.resume:
        require(source,'No prior TimeQA QA job')
    if source and not args.retry_failed_from:
        require(read(source/'run.json')['status'] in ('running','interrupted'),
                'Frozen QA job. For a reviewed failure list use -RetryFailedFrom.')
    return source


def launch(args,started):
    source=previous(args)
    if source and not args.build_dir:
        args.build_dir=ROOT/read(source/'run.json')['graph_build']
    folder=select_build(args.build_dir)
    if not args.run:
        with TemporaryDirectory(prefix='dyg_qa_check_') as temp:
            qs,_,cfg,_=preflight(Path(temp),folder)
            if args.retry_failed_from:
                print(json.dumps(review_failures(source,qs,cfg),indent=2))
            else:
                print(json.dumps(dict(preflight='passed',counts=C['counts'],index=str(folder/'index'),
                      build_failures=cfg['build_failures'],graph=cfg['graph_checks'],
                      requests=cfg['request_params'],qa_concurrency=1,retries=QA_RETRIES,
                      credential_present=bool(credential('online')),external_calls=0,
                      saved_questions=resume_state(source,qs,cfg)[0] if source else None),indent=2,ensure_ascii=False))
        return
    run,_,_=create_run_directory(ROOT,'DyG-RAG','TimeQA_Hard','qa')
    progress=JobProgress(run,N,started)
    meta=None
    try:
        progress.set_stage('核对题单、模型和已封存的 TimeQA 图')
        with TemporaryDirectory(prefix='dyg_qa_check_') as temp:
            stage=Path(temp)
            qs,chunks,cfg,encoder=preflight(stage,folder)
            require(not cfg['build_failures'] or args.allow_partial_build,
                    'Review build failures. Explicit acceptance requires -AllowPartialBuild.')
            require(credential('online'),'Missing ANSWER_API_KEY')
            plan=None
            if args.retry_failed_from:
                plan=review_failures(source,qs,cfg)
                require(args.approved_ledger==plan['approved_sha256'],'Approval hash mismatch')
            progress.set_stage('准备运行目录'+(f'，断点来源 {source}' if source else ''))
            prepare(run,stage,cfg,qs)
            if source and not plan:
                plan=inherit(run,source,qs,cfg)
            meta=read(run/'preparing.json')
            (run/'preparing.json').unlink()
            meta.update(parent_run=source.name if source else None,manual_replay=plan)
            write_json(run/'run.json',meta)
            handler=logging.FileHandler(output(run,'native_warnings.log'),encoding='utf8')
            handler.setLevel(logging.WARNING)
            logging.getLogger().addHandler(handler)
            try:
                asyncio.run(execute(run,qs,chunks,cfg,encoder,progress))
            finally:
                logging.getLogger().removeHandler(handler)
                handler.close()
            progress.set_stage(f'汇总 {len(qs)} 题并运行交接自检')
            for rel,h in read(stage/'code_sha256.json').items():
                require(sha(REPO/rel)==h,'Code changed during QA')
            details=finalize(run,qs,cfg)
            status='completed' if details['verified'] else 'completed_with_failures'
            meta.update(status=status,**details)
            write_json(output(run,'metrics.json'),details)
            write_json(run/'run.json',meta)
            progress.set_stage('生成文件校验清单')
            checksums(run)
    except BaseException as exc:
        session=progress.finish('interrupted',dict(error_type=type(exc).__name__))
        write_json(output(run,'metrics.json'),session)
        if meta:
            meta['sessions'].append(session)
            meta.update(status='interrupted')
            write_json(run/'run.json',meta)
        elif (run/'run.json').exists():
            # Preparation did not finish. Never treat a partial copy as an active checkpoint.
            (run/'run.json').rename(run/'unprepared.json')
        raise
    session=progress.finish(status)
    meta['sessions'].append(session)
    meta['finished_at']=session['finished_at_local']
    write_json(output(run,'metrics.json'),dict(**details,session=session))
    write_json(run/'run.json',meta)
    refresh_hashes(run,[progress.path,output(run,'metrics.json'),run/'run.json'])
    print('Complete' if details['verified'] else 'INCOMPLETE',run/'results.jsonl',details['counts_by_status'])
    if not details['verified']:
        print('INCOMPLETE: saved all rows. Review failed requests before manual follow-up.')


def refresh_hashes(run,changed):
    path=run/'checksums.sha256'
    hashes={p.name:sha(p) for p in changed}
    lines=[]
    for line in path.read_text(encoding='utf8').splitlines():
        h,name=line.split('  ',1)
        lines.append(hashes.get(name,h)+'  '+name)
    tmp=path.with_suffix('.tmp')
    tmp.write_text('\n'.join(lines)+'\n',encoding='utf8')
    tmp.replace(path)


def main():
    started=time.monotonic()
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--run',action='store_true',help='Allow paid Terra QA')
    cli.add_argument('--build-dir',type=Path)
    cli.add_argument('--allow-partial-build',action='store_true')
    cli.add_argument('--approved-ledger')
    choice=cli.add_mutually_exclusive_group()
    choice.add_argument('--resume',action='store_true')
    choice.add_argument('--resume-dir',type=Path)
    choice.add_argument('--retry-failed-from',type=Path)
    choice.add_argument('--fresh',action='store_true')
    args=cli.parse_args()
    if args.run and bool(args.retry_failed_from)!=bool(args.approved_ledger):
        cli.error('Manual retries require both -RetryFailedFrom and -ApprovedLedger')
    os.environ.update(HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',HF_HUB_DISABLE_TELEMETRY='1')
    require(os.environ.get('PYTHONHASHSEED')=='42','Use the TimeQA PowerShell launcher')
    if args.run:
        ROOT.mkdir(parents=True,exist_ok=True)
        with exclusive_resume(ROOT):
            launch(args,started)
    else:
        launch(args,started)


if __name__=='__main__':
    main()
