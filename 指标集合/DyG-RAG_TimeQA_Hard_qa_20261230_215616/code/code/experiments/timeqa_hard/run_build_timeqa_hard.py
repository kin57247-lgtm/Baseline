"""Build the TimeQA-Hard graph with GLM. No model request without --build."""
import argparse
import asyncio
import json
import logging
import os
import shutil
import time
from collections import Counter
from datetime import datetime
from pathlib import Path

import httpx2 as httpx

from experiments.graph_checks import check_graph
from .progress import JobProgress
from experiments.temporal583.job_progress import create_run_directory, write_json
from experiments.temporal583.qa_resume import exclusive_resume
from .controlled_build import (EventRequests, event_prompt, graph_options,
                               insert_fixed, local_embedding, make_graph)
from .inputs import (C, COMMON, EXEC, REPO, corpus, credential, digest, read, require, sha)
from .supplement import MixedRequests, review, groups
from .usage import write_usage, build_rows
from .prepare_timeqa_hard import models, release

ROOT = REPO/'runs'/C['task_id']
PREFIX = 'DyG-RAG_TimeQA_Hard_full_'
MODEL = COMMON['model_roles']['build']


def now():
    return datetime.now().astimezone().isoformat(timespec='seconds')


def sender(client, token, model=MODEL):
    """Single HTTP attempt. Never persist request headers, cookies or raw exceptions."""
    async def send(key, request, rid):
        require(request['url']==model['chat_completions_url'], 'Unexpected endpoint')
        response=await client.post(request['url'],json=request['body'],
            headers={'Authorization':'Bearer '+token,'X-Client-Request-Id':rid})
        raw=response.text.replace(token,'[redacted]')
        try:
            data=json.loads(raw)
            if not isinstance(data,dict):
                data={}
        except ValueError:
            data={}
        result=dict(http_status=response.status_code,provider_response=raw,
                    provider_request_id=response.headers.get('x-request-id') or data.get('id'),
                    usage=data.get('usage'),actual_model=data.get('model'))
        retry=response.headers.get('retry-after','')
        if retry.isdigit() and len(retry)<6:
            result['retry_after_seconds']=int(retry)
        if not response.is_success:
            error=data.get('error')
            code=str(error.get('code')) if isinstance(error,dict) else ''
            refused=response.status_code not in (401,403,408,429,500,502,503,504,524) and code in ('1301','content_filter','content_policy_violation')
            return dict(result,status='refusal' if refused else ('rate_limit' if response.status_code==429 else 'http_error'),
                        failure='HTTP_'+str(response.status_code))
        try:
            choice=data['choices'][0]
            message=choice['message']
            finish=choice.get('finish_reason')
            result['finish_reason']=finish
            if message.get('refusal') or finish in ('content_filter','sensitive'):
                return dict(result,status='refusal',failure='ProviderRefusal')
            text=message.get('content')
            if finish=='length' or not isinstance(text,str) or not text.strip():
                raise ValueError()
        except (KeyError,IndexError,AttributeError,TypeError,ValueError):
            return dict(result,status='invalid_response',failure='IncompleteCompletion')
        return dict(result,status='success',content=text)
    return send


def output(run, suffix):
    return run/(run.name+'_'+suffix)


def consolidate(run, chunks, plan=None):
    """Summarize existing receipts even if native graph finalization failed."""
    states=Counter()
    failures=[]
    tokens=Counter()
    missing_usage=0
    total=retries=resends=0
    path=output(run,'request_ledger.jsonl')
    temp=path.with_suffix('.tmp')
    previous=groups(output(run.parent/plan['source_run'],'request_ledger.jsonl')) if plan else None
    with temp.open('w',encoding='utf-8',newline='\n') as ledger:
        for key in chunks:
            rows=[]
            if previous:
                stored,rows=next(previous)
                require(stored==key,'Source ledger order changed')
            journal=run/'journal'/(key+'.json')
            if journal.is_file():
                rec=read(journal)
                for i,attempt in enumerate(rec['attempts']):
                    entry=dict(window=key,request_sha256=rec['request_sha256'],request=rec['request'],**attempt)
                    if plan:
                        entry['role']=plan['kind']
                        if not i:
                            entry.update(previous_request_id=plan['targets'][key],manual_resend=True)
                    rows.append(entry)
            if not rows:
                continue
            last=rows[-1]
            state={'success':'received','pending':'pending'}.get(last['status'],'failed')
            states[state]+=1
            for a in rows:
                total+=1
                retries+=int(a['retries']>0)
                resends+=int(a.get('manual_resend',False))
                usage=a['usage']
                if isinstance(usage,dict):
                    for k in ('prompt_tokens','completion_tokens','total_tokens'):
                        tokens[k]+=usage.get(k) or 0
                else:
                    missing_usage+=1
                ledger.write(json.dumps(a,ensure_ascii=False,separators=(',',':'))+'\n')
            parsed=run/'records'/(run.name+'_record_'+key+'.json')
            if state!='received' or (parsed.is_file() and read(parsed)['status']!='success'):
                failures.append(dict(chunk_id=key,document_id=chunks[key]['source_document_id'],
                    attempts=len(rows),state=state,last_status=last['status'],
                    http_status=last['http_status'],error=last.get('failure'),
                    request_id=last['client_request_id']))
    temp.replace(path)
    write_json(output(run,'failures.json'),failures)
    write_usage(run/'usage.csv',build_rows(path))
    return dict(windows_total=len(chunks),windows_recorded=sum(states.values()),states=dict(states),
                windows_failed=len(failures),attempts_including_pending=total,
                automatic_retries=retries,manual_resends=resends,known_tokens=dict(tokens),attempts_missing_usage=missing_usage)


async def assemble(run, work, docs, chunks, requests, progress):
    async def forbidden(*args,**kwargs):
        raise RuntimeError('Only the per-window callback is allowed')
    progress.set_stage('加载本地模型与空索引')
    await asyncio.to_thread(local_embedding()._load_model)
    rag=await asyncio.to_thread(make_graph,work,forbidden)
    def completed(**event):
        event['reused']=event['sample_id'] in requests.reused and event['status']=='success'
        if event['status']!='success':
            key=event['sample_id']
            path=run/'records'/(run.name+'_record_'+key+'.json')
            journal=run/'journal'/(key+'.json')
            if journal.exists():
                attempts=read(journal)['attempts']
                last=attempts[-1]
                reason=last.get('failure') or event.get('error') or last['status']
                event['error']=f"尝试 {len(attempts)} 次，{reason}"
                if path.exists():
                    write_json(path,dict(read(path),attempts=len(attempts),last_error=reason,
                                         request_id=last['client_request_id']))
        progress.sample_complete(**event)
        if progress.processed==len(chunks):
            progress.set_stage('事件抽取结束，进入实体识别、事件合并、顺序关系计算与向量写入')
    progress.set_stage('逐窗口抽取事件')
    stats=await insert_fixed(rag,docs,chunks,requests,run/'records',completed)
    progress.set_stage('核验图、向量和原文窗口')
    require(progress.processed==stats['total_chunks'] and progress.failures==stats['failed_chunks'],
            'Native progress mismatch')
    checks=check_graph(work,stats['unique_events'],stats['relationships']['unique_edges'])
    for filename,expected in [('kv_store_full_docs.json',docs),('kv_store_text_chunks.json',chunks)]:
        require(read(work/filename)==expected,'Stored corpus mismatch: '+filename)
    return dict(extraction=stats,graph_checks=checks,
                index_sha256={p.name:sha(p) for p in work.iterdir() if p.is_file()})


async def execute(run, session, docs, chunks, token, progress, plan=None, transport=None):
    work=session/'working_index'
    async with httpx.AsyncClient(timeout=httpx.Timeout(300,connect=20),follow_redirects=False,
                                 transport=transport or httpx.AsyncHTTPTransport(retries=0)) as client:
        if plan:
            requests=MixedRequests(run,chunks,plan,sender(client,token,COMMON['model_roles'][plan['credential']]),progress.retry)
        else:
            requests=EventRequests(run/'journal',chunks,sender(client,token),log=progress.retry)
        return await assemble(run,work,docs,chunks,requests,progress)


def audit(session):
    info=release(session,build_only=True)
    docs,chunks=corpus()
    require(max(c['tokens'] for c in chunks.values())<=COMMON['actual_max_window_tokens'],'Window size')
    require(len({digest(event_prompt(c)) for c in chunks.values()})==len(chunks),'Prompt collision')
    return docs,chunks,dict(task_id=C['task_id'],release=info,models=models(),graph=graph_options(),
        execution=EXEC,protocol_deviation=EXEC['protocol_deviation'],model=MODEL,upstream_retries=COMMON['automatic_retries'],
        effective_build_retries=EXEC['build_retries'],automatic_fallback=False,
        reads_queries=False,reads_labels=False,documents=len(docs),windows=len(chunks))


def choose(args):
    runs=sorted((p for p in ROOT.glob(PREFIX+'*') if output(p,'config.json').is_file()),reverse=True)
    source=args.retry_failed_from or args.supplement_from
    parent=args.resume_dir
    if args.fresh:
        require(not any(any((p/'journal').glob('*.json')) for p in runs),
                'Fresh cannot repeat recorded requests. Resume or review failures.')
    elif not source and not parent and runs and args.build:
        parent=runs[0]
    if parent or source:
        latest=(parent or source).resolve()
        require(latest.parent==ROOT.resolve() and runs and latest==runs[0],
                'Select the latest TimeQA build to avoid duplicate billing')
        require(not any((p/'run.json').exists() for p in ROOT.glob('DyG-RAG_TimeQA_Hard_qa_*')),
                'A QA run is already bound to this graph')
        if parent:
            require(not (latest/'index').exists() and not (latest/'sealed.sha256').exists(),
                    'Sealed build. Use -RetryFailedFrom or -SupplementFrom after review.')
            parent=latest
        else:
            source=latest
    return parent,source


def configure(args,stage,parent,source):
    docs,chunks,cfg=audit(stage)
    plan=None
    if parent:
        saved=read(output(parent,'config.json'))
        plan=saved.pop('followup',None)
        require(saved==cfg,'Resume configuration, inputs, code or models changed')
        if plan:
            original=(ROOT/plan['source_run']).resolve()
            require(original.parent==ROOT.resolve() and original.name.startswith(PREFIX) and
                    plan==review(original,chunks,cfg,retry=plan['credential']=='build'),
                    'Changed follow-up source')
    if source:
        plan=review(source,chunks,cfg,retry=bool(args.retry_failed_from))
        if args.build:
            require(plan['ledger_sha256']==args.approved_ledger,'Approve the exact source request ledger')
    if plan:
        cfg['followup']=plan
    token=credential(plan['credential'] if plan else 'build')
    return docs,chunks,cfg,plan,token


def build(args,parent,source,started):
    run,_,_=create_run_directory(ROOT,'DyG-RAG','TimeQA_Hard','full')
    progress=JobProgress(run,C['counts']['windows'],started)
    status='interrupted'
    details=dict(started=now(),parent_run=(parent or source).name if parent or source else None,
                 protocol_deviation=EXEC['protocol_deviation'])
    session=run/'session'
    cfg_path=output(run,'config.json')
    active=False
    try:
        session.mkdir()
        progress.set_stage('检查构图输入、提交及本地模型')
        docs,chunks,cfg,plan,token=configure(args,session,parent,source)
        require(token,'Missing model credential')
        if plan:
            details['followup']=plan
        if parent:
            progress.set_stage(f'核对并复制断点 {parent.name}')
            if (parent/'journal').exists():
                shutil.copytree(parent/'journal',run/'journal')
        write_json(output(run,'samples.json'),list(chunks))
        write_json(cfg_path,cfg)
        active=True
        try:
            details.update(asyncio.run(execute(run,session,docs,chunks,token,progress,plan)))
        except Exception:
            if progress.processed!=len(chunks) or progress.failures!=len(chunks):
                raise
            # No usable graph. Retain the full ledger for a reviewed follow-up.
            status='failed_no_graph'
        progress.set_stage('汇总逐次请求、失败清单和用量')
        details['ledger']=consolidate(run,chunks,plan)
        require(details['ledger']['windows_recorded']==len(chunks) and
                details['ledger']['windows_failed']==progress.failures,'Record totals differ')
        for rel,h in read(session/'code_sha256.json').items():
            require(sha(REPO/rel)==h,'Code changed during build')
        if status!='failed_no_graph':
            (session/'working_index').rename(run/'index')
            status='completed_with_failures' if progress.failures else 'completed'
    except BaseException as exc:
        status='interrupted'
        details['error_type']=type(exc).__name__
        if active:
            details['ledger']=consolidate(run,chunks,plan)
        raise
    finally:
        result=progress.finish(status,details)
        write_json(output(run,'metrics.json'),result)
        if status!='interrupted':
            ledger=output(run,'request_ledger.jsonl')
            write_json(run/'run.json',dict(task_id=C['task_id'],run_id=run.name,
                graph_options=cfg['graph'],release=cfg['release'],mixed_build=bool(plan and plan['mixed_build']),
                successful_windows=len(chunks)-progress.failures,ledger_sha256=sha(ledger),
                prompt_sha256=sha(REPO/'graphrag/prompt.py'),config_sha256=sha(cfg_path),
                usage_sha256=sha(run/'usage.csv'),**result))
            (run/'sealed.sha256').write_text(sha(run/'run.json')+'  run.json\n',encoding='utf8')


def main():
    import tempfile
    started=time.monotonic()
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--build',action='store_true',help='Send billable requests.')
    choice=parser.add_mutually_exclusive_group()
    choice.add_argument('--resume-dir',type=Path)
    choice.add_argument('--fresh',action='store_true')
    choice.add_argument('--supplement-from',type=Path,help='Review explicit GLM refusals')
    choice.add_argument('--retry-failed-from',type=Path,help='Review other GLM failures')
    parser.add_argument('--approved-ledger',help='SHA-256 of the reviewed source ledger')
    args=parser.parse_args()
    if args.build and bool(args.retry_failed_from or args.supplement_from)!=bool(args.approved_ledger):
        parser.error('Manual follow-up requires both a source and -ApprovedLedger')
    os.environ.update(HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',HF_HUB_DISABLE_TELEMETRY='1')
    logging.getLogger('httpx2').setLevel(logging.WARNING)
    require(os.environ.get('PYTHONHASHSEED')=='42','Use the TimeQA PowerShell launcher')
    if args.build:
        ROOT.mkdir(parents=True,exist_ok=True)
        with exclusive_resume(ROOT):
            build(args,*choose(args),started)
        return
    parent,source=choose(args)
    with tempfile.TemporaryDirectory() as temp:
        docs,chunks,cfg,plan,token=configure(args,Path(temp),parent,source)
        if parent and (parent/'journal').exists():
            if plan:
                MixedRequests(parent,chunks,plan,None,None)
            else:
                EventRequests(parent/'journal',chunks,None)
        print(json.dumps(dict(mode='offline_check',documents=len(docs),windows=len(chunks),
            key_present=bool(token),workers=EXEC['build_workers'],retries=EXEC['build_retries'],
            protocol_deviation=EXEC['protocol_deviation'],followup=plan,
            sdk_retries=0,remote_calls=0,queries_read=False),indent=2,ensure_ascii=False))


if __name__=='__main__':
    main()
