"""One Terra call per verified GLM refusal. Fixed run identity prevents repeated billing."""
import argparse
import asyncio
from collections import Counter
import json
import os
from pathlib import Path
import time
import uuid

import httpx2 as httpx
from experiments.temporal583.job_progress import write_json
from experiments.temporal583.qa_resume import exclusive_resume
from .controlled_build import EventRequests, event_prompt
from .inputs import COMMON, REPO, credential, digest, read, require, sha, corpus
from .run_build_ectqa656 import ROOT, now, output

BASE=ROOT/'DyG-RAG_ECTQA656_full_20261227_135716'
OUT=ROOT/'DyG-RAG_ECTQA656_mixed_from_20261227_135716'
ONLINE=COMMON['model_roles']['online']
URL=ONLINE['chat_completions_url']
MODEL=ONLINE['model']
LEDGER=BASE/(BASE.name+'_request_ledger.jsonl')


def fingerprint(request):
    return digest(json.dumps(request,sort_keys=True,ensure_ascii=False))


def verified():
    require(URL=='https://sub2.de5.net/v1/chat/completions' and MODEL=='gpt-5.6-terra','Target changed')
    require(COMMON['construction_fallback'].startswith('TERRA_ONLY_FOR_SAVED_PROVIDER_REFUSAL'),'Policy')
    metrics=read(output(BASE,'metrics.json'))
    for n,h in metrics['index_sha256'].items():
        require(sha(BASE/'index'/n)==h,n)
    snapshot=read(BASE/'sessions'/metrics['session']/'code_sha256.json')
    for n,h in snapshot.items():
        require(sha(REPO/n)==h,'Original code changed: '+n)
    docs,chunks=corpus()
    require(docs==read(BASE/'index/kv_store_full_docs.json') and
            chunks==read(BASE/'index/kv_store_text_chunks.json'),'Input mismatch')
    failed={r['chunk_id']:r for r in read(output(BASE,'failures.json'))}
    rows=[json.loads(line) for line in LEDGER.open(encoding='utf8')]
    require(len(rows)==len({r['window'] for r in rows})==697 and len(failed)==13,'Unexpected ledger')
    plan={}
    for old in rows:
        k=old['window']
        if k not in failed:
            require(old['status']=='success','Unexpected GLM result')
            continue
        rec=read(BASE/'journal'/(k+'.json'))
        prompt=event_prompt(chunks[k])
        request=EventRequests.request(prompt)
        EventRequests.validate(rec,k,request)
        require(len(rec['attempts'])==1 and rec['status']=='failed' and
                old==dict(window=k,request=request,request_sha256=rec['request_sha256'],**rec['attempts'][0])
                and old['client_request_id']==failed[k]['request_id'] and old['status']=='refusal'
                and old['http_status']==400 and str(json.loads(old['provider_response'])['error']['code'])=='1301',
                'No explicit refusal for '+k)
        body=dict(model=MODEL,messages=old['request']['body']['messages'],reasoning_effort='low',
                  n=1,stream=False,max_completion_tokens=COMMON['answer_output_limit'])
        req=dict(url=URL,body=body)
        plan[k]=dict(window=k,document_id=chunks[k]['source_document_id'],request=req,
                     prompt_sha256=digest(prompt),request_sha256=fingerprint(req),
                     glm_request_id=old['client_request_id'],glm_request_sha256=old['request_sha256'],
                     glm_http_status=400,glm_code='1301',stage='build_terra_supplement',
                     automatic_retries=0,model=MODEL)
    require(set(plan)==set(failed),'Refusal ID mismatch')
    return plan


def receipt(k):
    return OUT/'terra'/(k+'.json')


def saved(plan,k):
    row=read(receipt(k))
    require(all(row[a]==v for a,v in plan[k].items()),'Prior request differs: '+k)
    return row


def interpret(row):
    data=json.loads(row['provider_response'])
    if not isinstance(data,dict):
        raise ValueError('Provider format')
    row.update(actual_model=data.get('model'),usage=data.get('usage'),
               provider_request_id=row['provider_request_id'] or data.get('id'))
    if row['http_status']!=200:
        row['status']='http_error'
        return
    choice=data['choices'][0]
    message=choice['message']
    row['finish_reason']=choice.get('finish_reason')
    if message.get('refusal') or row['finish_reason'] in ('content_filter','sensitive'):
        row['status']='refusal'
        return
    require(row['finish_reason']!='length','Incomplete reply')
    content=message['content']
    parsed=EventRequests.parse(content)
    row.update(status='success',events=len(json.loads(parsed)['events']),content=content)


async def submit(plan):
    token=credential('online')
    require(token,'Missing ANSWER_API_KEY')
    todo=[]
    for k in plan:
        if receipt(k).exists():
            saved(plan,k)  # Even pending and failed attempts are never resubmitted.
        else:
            todo.append(k)
    if not todo:
        return
    async with httpx.AsyncClient(transport=httpx.AsyncHTTPTransport(retries=0),
                                 timeout=httpx.Timeout(360,connect=25),follow_redirects=False) as client:
        async def once(k):
            row=dict(**plan[k],timestamp=now(),client_request_id=str(uuid.uuid4()),status='pending',
                     http_status=None,usage=None,provider_request_id=None)
            path=receipt(k)
            require(not path.exists(),'Duplicate attempt')
            write_json(path,row)
            print(now(),'start',k,flush=True)
            t=time.monotonic()
            try:
                resp=await client.post(URL,json=row['request']['body'],
                    headers={'Authorization':'Bearer '+token,'X-Client-Request-Id':row['client_request_id']})
            except Exception as exc:
                row.update(status='no_receipt',error_type=type(exc).__name__)
            else:
                row.update(http_status=resp.status_code,provider_request_id=resp.headers.get('x-request-id'),
                           provider_response=resp.text.replace(token,'[redacted]'))
                try:
                    interpret(row)
                except Exception as exc:
                    row.update(status='invalid_response' if resp.status_code==200 else 'http_error',
                               error_type=type(exc).__name__)
            row.update(latency_ms=round((time.monotonic()-t)*1000,3),finished_at=now())
            write_json(path,row)
            print(now(),k,row['status'],row['http_status'],'events',row.get('events'),flush=True)
            return row

        # First request is itself one of the 13 windows, never a separate paid probe.
        first=await once(todo[0])
        if first['status']=='no_receipt' or first['http_status'] in (401,403,402,404,429):
            raise RuntimeError('Check transport, account or quota before continuing')
        async def worker(items):
            for k in items:
                await once(k)
        await asyncio.gather(worker(todo[1::2]),worker(todo[2::2]))


def summarize(plan):
    rows=[saved(plan,k) for k in plan if receipt(k).exists()]
    write_json(OUT/'supplement_summary.json',dict(
        source_run=BASE.name,run_id=OUT.name,mixed_build=True,base_model=COMMON['model_roles']['build']['model'],
        supplemental_model=MODEL,source_ledger_sha256=sha(LEDGER),max_calls_per_window=1,
        selected=len(plan),started=len(rows),counts=dict(Counter(r['status'] for r in rows)),
        event_count=sum(r.get('events',0) for r in rows),
        known_tokens={n:sum((r['usage'] or {}).get(n) or 0 for r in rows)
                      for n in ('prompt_tokens','completion_tokens','total_tokens')},
        missing_usage=sum(not r['usage'] for r in rows),
        windows=[{k:v for k,v in r.items() if k not in ('request','content','provider_response')} for r in rows]))
    with (OUT/'terra_ledger.jsonl').open('w',encoding='utf8',newline='\n') as f:
        for r in rows:
            f.write(json.dumps(r,ensure_ascii=False)+'\n')


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--submit',action='store_true')
    args=cli.parse_args()
    plan=verified()
    print('Verified original GLM refusals:',len(plan),'already reserved:',sum(receipt(k).exists() for k in plan))
    if not args.submit:
        return
    (OUT/'terra').mkdir(exist_ok=True,parents=True)
    with exclusive_resume(OUT):
        if not (OUT/'started.json').exists():
            write_json(OUT/'started.json',dict(start=now(),source=BASE.name,windows=list(plan),
                policy=COMMON['construction_fallback'],request_script_sha256=sha(Path(__file__))))
        try:
            asyncio.run(submit(plan))
        finally:
            summarize(plan)


if __name__=='__main__':
    main()
