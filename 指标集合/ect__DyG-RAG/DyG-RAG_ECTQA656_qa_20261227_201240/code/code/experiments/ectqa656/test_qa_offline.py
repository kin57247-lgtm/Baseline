"""Offline-only QA smoke test with a synthetic question and in-memory responses."""
import asyncio
import json
import os
import random
from pathlib import Path
from tempfile import TemporaryDirectory

import httpx2 as httpx
import tiktoken

from .controlled_build import make_graph, query_params
from .inputs import COMMON, require, read
from .qa_calls import ANSWER, PLAN, Calls, one, observe_retrieval, evidence, history, receipt_ref
from .run_qa_ectqa656 import offline_tokenizer, validate_record, record_file, write_json, sha
from .supplement_terra import OUT


async def smoke(run):
    (run/'ledger').mkdir()
    chunks=read(OUT/'index/kv_store_text_chunks.json')
    async def blocked(*a,**kw):
        raise AssertionError('Unexpected call')
    rag=make_graph(OUT/'index',blocked)
    observe_retrieval(rag)
    q=dict(question='Synthetic test. What was the quarterly revenue of Example Corp?',
           query_id='synthetic-test')
    enc=tiktoken.get_encoding(COMMON['tokenizer'])
    count=[]
    waits=[]
    async def delay(seconds):
        waits.append(seconds)
    def respond(request):
        body=json.loads(request.content)
        count.append(body['max_completion_tokens'])
        if len(count)==1:
            return httpx.Response(429,json={},headers={'Retry-After':'7'})
        if len(count)==3:
            return httpx.Response(503,json={})
        if 'response_format' in body:
            text='{"time_constraints":{"start_time":null,"end_time":null},"entities":["Example"]}'
        else:
            text='Synthetic answer.\nFull explanation.'
        return httpx.Response(200,json=dict(id='local',choices=[dict(message=dict(content=text),finish_reason='stop')]))
    async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as client:
        def call(i=1):
            return Calls(run,i,q,rag,chunks,enc,client,'mock-credential',sleep=delay)
        random.seed(42)
        row,trace,_=await one(call(),query_params())
        assert row['answer'].endswith('Full explanation.') and row['ranked']
        assert trace['ce_batches'] and trace['walk_expansions'] and trace['time_probes']
        assert [p['timestamp'] for p in trace['time_probes']]==['0','static']
        assert trace['answer_request_tokens']<=81920 and trace['evidence_tokens']<=65536
        assert all(row['answer_context'][e['context_start']:e['context_end']]==e['text']
                   and e['sources'] for e in row['delivered'])
        json.dumps(trace,default=lambda x:x.tolist(),allow_nan=False)
        random.seed(42)
        replay=call()
        again,_,_=await one(replay,query_params())
        assert len(replay.reused)==4 and again['context_sha256']==row['context_sha256']
        assert count==[8192,8192,65536,65536] and waits==[7,2]
        path=run/row['ledger_ref']
        (run/'records').mkdir()
        (run/'provenance').mkdir()
        trace_file=run/'provenance/0001.json'
        write_json(trace_file,dict(query_id=q['query_id']))
        write_json(record_file(run,1),dict(result=row,trace_sha256=sha(trace_file),
                   receipt_sha256=[sha(run/ref) for ref in row['ledger_refs']]))
        assert len(validate_record(run,1,q)[1])==4
        assert read(path)['request']['body']['messages'][0]['content'][row['message_start']:row['message_end']]==row['answer_context']
        from unittest.mock import patch
        with patch.dict(COMMON, evidence_proxy_limit=2500):
            _,small=evidence(rag.last_query_trace,chunks,enc)
            assert len(small['delivered'])<len(row['delivered'])
            assert rag.last_query_trace['evidence_tokens']<=2500
        node=next(n for n,d in rag.event_dynamic_graph._graph.degree if d>0)
        walk=await rag._random_walk_graph_traversal(rag.event_dynamic_graph,[node],2,5,3)
        assert len(walk)>1
        print('Native offline smoke passed',len(row['ranked']),len(row['delivered']),count)
    for i,code in enumerate([429,401,0,503,400],2):
        waits.clear()
        sent=[]
        def fail(req):
            sent.append(req.headers['X-Client-Request-Id'])
            if not code:
                raise httpx.ReadTimeout('synthetic')
            return httpx.Response(code,json={'error':{'code':'test'}})
        async with httpx.AsyncClient(transport=httpx.MockTransport(fail)) as client:
            failed,_,_=await one(call(i),query_params())
            assert failed['status']==('FAILED' if code else 'NO_RECEIPT')
            assert failed['answer']=='' and not failed['delivered']
            replay=call(i)
            await one(replay,query_params())
            total=1 if code in (401,400) else 11
            assert len(replay.reused)==len(sent)==len(set(sent))==total
            assert len(history(run,i,q['query_id']))==total and len(waits)==total-1
    sent.clear()
    async def interrupt(seconds):
        raise InterruptedError
    async with httpx.AsyncClient(transport=httpx.MockTransport(fail)) as client:
        code=429
        first=call(7)
        first.sleep=interrupt
        try:
            await one(first,query_params())
        except InterruptedError:
            pass
        else:
            raise AssertionError('Expected interruption during retry wait')
        assert len(sent)==1
        resumed=call(7)
        await one(resumed,query_params())
        assert len(sent)==11 and len(resumed.reused)==1
        pending=read(run/receipt_ref(7,PLAN,1))
        pending.pop('finished_at')
        pending.update(status='NO_RECEIPT',error='interrupted_or_pending',http_status=None)
        write_json(run/receipt_ref(8,PLAN,1),pending)
        await one(call(8),query_params())
        assert len(sent)==11
    print('HTTP failure and timeout tests passed')


if __name__=='__main__':
    os.environ.update(HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1')
    offline_tokenizer()
    with TemporaryDirectory() as temp:
        asyncio.run(smoke(Path(temp)))
