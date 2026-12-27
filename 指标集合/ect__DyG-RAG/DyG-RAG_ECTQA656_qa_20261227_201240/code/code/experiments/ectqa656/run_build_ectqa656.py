"""Build the ECT-QA graph with GLM. No model request without --build."""
import argparse
import asyncio
import json
import logging
import os
from collections import Counter
from datetime import datetime
from pathlib import Path

import httpx2 as httpx

from experiments.graph_checks import check_graph
from experiments.temporal583.job_progress import JobProgress, create_run_directory, write_json
from experiments.temporal583.qa_resume import exclusive_resume
from .controlled_build import (EventRequests, event_prompt, graph_options,
                               insert_fixed, local_embedding, make_graph)
from .inputs import (C, COMMON, EXEC, REPO, corpus, credential, digest, read, require, sha)
from .prepare_ectqa656 import models, release

ROOT = REPO/'runs'/C['task_id']
PREFIX = 'DyG-RAG_ECTQA656_full_'
MODEL = COMMON['model_roles']['build']


def now():
    return datetime.now().astimezone().isoformat(timespec='seconds')


def sender(client, token):
    """Single HTTP attempt. Never persist request headers, cookies or raw exceptions."""
    async def send(key, request, rid):
        require(request['url']==MODEL['chat_completions_url'], 'Unexpected endpoint')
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
            refused=code in ('1301','content_filter','content_policy_violation')
            return dict(result,status='refusal' if refused else 'http_error',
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


def consolidate(run, chunks):
    """Summarize existing receipts even if native graph finalization failed."""
    states=Counter()
    failures=[]
    tokens=Counter()
    missing_usage=0
    total=0
    path=output(run,'request_ledger.jsonl')
    temp=path.with_suffix('.tmp')
    with temp.open('w',encoding='utf-8',newline='\n') as ledger:
        for key in chunks:
            p=run/'journal'/(key+'.json')
            if not p.exists():
                continue
            row=read(p)
            states[row['status']]+=1
            for a in row['attempts']:
                total+=1
                usage=a['usage']
                if isinstance(usage,dict):
                    for k in ('prompt_tokens','completion_tokens','total_tokens'):
                        tokens[k]+=usage.get(k) or 0
                else:
                    missing_usage+=1
                record=dict(window=key,request_sha256=row['request_sha256'],request=row['request'],**a)
                ledger.write(json.dumps(record,ensure_ascii=False,separators=(',',':'))+'\n')
            parsed=run/'records'/(key+'.json')
            if row['status']!='received' or (parsed.is_file() and read(parsed)['status']!='success'):
                last=row['attempts'][-1]
                failures.append(dict(chunk_id=key,document_id=chunks[key]['source_document_id'],
                    attempts=len(row['attempts']),state=row['status'],last_status=last['status'],
                    http_status=last['http_status'],error=last.get('failure'),
                    request_id=last['client_request_id']))
    temp.replace(path)
    write_json(output(run,'failures.json'),failures)
    return dict(windows_total=len(chunks),windows_recorded=sum(states.values()),states=dict(states),
                windows_failed=len(failures),attempts_including_pending=total,
                known_tokens=dict(tokens),attempts_missing_usage=missing_usage)


async def assemble(run, work, docs, chunks, requests, progress):
    async def forbidden(*args,**kwargs):
        raise RuntimeError('Only the per-window callback is allowed')
    progress.set_stage('加载本地模型与空索引')
    await asyncio.to_thread(local_embedding()._load_model)
    rag=await asyncio.to_thread(make_graph,work,forbidden)
    def completed(**event):
        event['reused']=event['sample_id'] in requests.reused and event['status']=='success'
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


async def execute(run, session, docs, chunks, token, progress, transport=None, sleep=asyncio.sleep):
    work=session/'working_index'
    async with httpx.AsyncClient(timeout=httpx.Timeout(300,connect=20),follow_redirects=False,
                                 transport=transport or httpx.AsyncHTTPTransport(retries=0)) as client:
        requests=EventRequests(run/'journal',chunks,sender(client,token),sleep=sleep,log=progress.set_stage)
        return await assemble(run,work,docs,chunks,requests,progress)


def audit(session):
    info=release(session,build_only=True)
    docs,chunks=corpus()
    require(max(c['tokens'] for c in chunks.values())<=COMMON['actual_max_window_tokens'],'Window size')
    require(len({digest(event_prompt(c)) for c in chunks.values()})==len(chunks),'Prompt collision')
    return docs,chunks,dict(task_id=C['task_id'],release=info,models=models(),graph=graph_options(),
        execution=EXEC,model=MODEL,upstream_retries=COMMON['automatic_retries'],
        effective_build_retries=EXEC['build_retries'],automatic_fallback=False,
        reads_queries=False,reads_labels=False,documents=len(docs),windows=len(chunks))


def build(run, fresh, token):
    from threading import Event, Thread
    progress=JobProgress(run,run.name,C['counts']['windows'])
    session=run/'sessions'/datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    session.mkdir(parents=True)
    progress.set_stage('检查构图输入、提交及本地模型')
    stop=Event()
    def heartbeat():
        while not stop.wait(30):
            progress.set_stage('构图处理中')
    thread=Thread(target=heartbeat,daemon=True)
    thread.start()
    status='interrupted'
    details=dict(started=now(),session=session.name)
    active=False
    try:
        docs,chunks,cfg=audit(session)
        cfg_path=output(run,'config.json')
        if fresh:
            write_json(cfg_path,cfg)
            write_json(output(run,'samples.json'),list(chunks))
        else:
            require(read(cfg_path)==cfg,'Resume configuration, code, inputs or models changed')
        active=True
        details.update(asyncio.run(execute(run,session,docs,chunks,token,progress)))
        details['ledger']=consolidate(run,chunks)
        require(details['ledger']['windows_recorded']==len(chunks) and
                details['ledger']['windows_failed']==progress.failures,'Record totals differ')
        (session/'working_index').rename(run/'index')
        status='completed_with_failures' if progress.failures else 'completed'
    except BaseException as exc:
        details['error_type']=type(exc).__name__
        if active:
            details['ledger']=consolidate(run,chunks)
        raise
    finally:
        stop.set()
        thread.join()
        result=progress.finish(status,details)
        write_json(session/'metrics.json',result)
        if active or fresh:
            write_json(output(run,'metrics.json'),result)


def main():
    import tempfile
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--build',action='store_true',help='Send billable GLM requests.')
    parser.add_argument('--resume-dir',type=Path,help='Reuse a specific interrupted build journal.')
    args=parser.parse_args()
    os.environ.update(HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',HF_HUB_DISABLE_TELEMETRY='1')
    logging.getLogger('httpx2').setLevel(logging.WARNING)
    require(os.environ.get('PYTHONHASHSEED')=='42','Use run_build_ectqa656.ps1')
    token=credential('build')
    run=args.resume_dir.resolve() if args.resume_dir else None
    if run:
        require(run.parent==ROOT.resolve() and run.name.startswith(PREFIX) and run.is_dir(),
                'Select an ECT build directory')
        require(not (run/'index').exists(),'Index already published. Refusing to repeat this build.')
    if not args.build:
        with tempfile.TemporaryDirectory() as temp:
            docs,chunks,cfg=audit(Path(temp))
            if run:
                require(read(output(run,'config.json'))==cfg,'Resume configuration changed')
                EventRequests(run/'journal',chunks,None)
            print(json.dumps(dict(mode='offline_check',documents=len(docs),windows=len(chunks),
                build_key_present=bool(token),workers=EXEC['build_workers'],retries=EXEC['build_retries'],
                sdk_retries=0,remote_calls=0,queries_read=False),indent=2))
        return
    require(bool(token),'Missing GRAPH_BUILD_API_KEY')
    if not run:
        run,_,_=create_run_directory(ROOT,'DyG-RAG','ECTQA656','full')
    print('Build directory:',run,flush=True)
    with exclusive_resume(run):
        require(not (run/'index').exists(),'Index already published')
        build(run,args.resume_dir is None,token)


if __name__=='__main__':
    main()
