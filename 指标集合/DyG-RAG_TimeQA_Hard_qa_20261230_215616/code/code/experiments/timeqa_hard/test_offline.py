"""Local native integration with artificial text and an injected model."""
import asyncio
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from experiments.graph_checks import check_graph
from experiments.temporal583.job_progress import write_json
from .controlled_build import (EventRequests, bind_time, local_embedding, make_graph,
                               insert_fixed, query_params, request_body)
from .inputs import adapt, normalize_time, require, read


def vectors():
    import numpy as np
    emb = local_embedding()
    matrix = emb.encode_dense_cls(['London is in England.', 'Sample report.'])
    norms = np.linalg.norm(matrix, axis=1)
    require(matrix.shape==(2,1024) and matrix.dtype==np.float32
            and np.allclose(norms,1,atol=1e-5),'BGE forward')
    try:
        emb.encode_dense_cls(['test '*9000])
    except ValueError as exc:
        require('No truncation' in str(exc),'Wrong BGE limit error')
    else:
        raise AssertionError('BGE failed to reject overlength text')
    return dict(device=str(emb._device),dtype=str(matrix.dtype),shape=list(matrix.shape),
                norms=norms.tolist(),oversize_rejected=True)


async def smoke(temp):
    from graphrag.prompt import PROMPTS
    from graphrag._storage.vdb_timestamp import encode_timestamp
    from graphrag import GraphRAG
    import numpy as np
    for raw,expected in [(None,'static'),('yesterday','static'),('2022 Q4','static'),
                         ('2020-02-30','static'),('April 2021','2021-04'),('2021','2021'),
                         ('2022-03-02','2022-03-02')]:
        require(normalize_time(raw)==expected,'Time policy '+str(raw))
    require(not encode_timestamp('static').any() and not encode_timestamp('0').any(),'Unknown time')
    texts = ['Microsoft opened an office in London.', 'Synthetic failure.',
             'Microsoft hired employees in London.', 'Microsoft sells software.']
    docs = [dict(document_id=str(i),title='Demo',text=s) for i,s in enumerate(texts)]
    wins = [dict(document_id=str(i),chunk_id='demo '+str(i),text=s,start=0,end=len(s))
            for i,s in enumerate(texts)]
    docs,chunks = adapt(docs,wins)
    calls=[]
    delays=[]
    async def pause(delay):
        delays.append(delay)
    active=peak=0
    async def send(key,req,request_id):
        nonlocal active,peak
        body=req['body']
        require(body['temperature']==0 and body['max_tokens']==65536 and body['thinking']=={'type':'enabled'},
                'Build request')
        calls.append(key)
        active+=1
        peak=max(active,peak)
        await asyncio.sleep(0.02)
        active-=1
        i=int(key[-1])
        if i==1:
            raise TimeoutError('simulated')
        return dict(status='success',content=json.dumps(
            {'events':[dict(sentence=texts[i],time=['2021-01-01',None,'2021-01-02',None][i])]}))

    async def forbidden(*a,**kw):
        raise AssertionError('Unexpected model call')

    records=temp/'records'
    journal=temp/'journal'
    requests=EventRequests(journal,chunks,send,sleep=pause)
    rag=await asyncio.to_thread(make_graph,temp/'index',forbidden)
    events=[]
    with patch.object(GraphRAG,'ainsert',side_effect=AssertionError('Second chunking')):
        stats=await insert_fixed(rag,docs,chunks,requests,records,lambda **kw:events.append(kw))
    require(len(events)==len(set(calls))==4 and len(calls)==14 and calls.count('demo 1')==11 and peak==2 and
            stats['failed_chunks']==1 and stats['unique_events']==3,'Queue, failure or NER')
    assert delays==list(range(2,21,2))
    from .run_build_timeqa_hard import consolidate
    ledger=consolidate(temp,chunks)
    assert ledger['attempts_including_pending']==14 and ledger['windows_failed']==1
    require(read(records/'demo 1.json')['status']=='failed' and
            read(records/'demo 2.json')['status']=='success','Checkpoint status')
    checks=check_graph(temp/'index',3,1)
    require(stats['relationships']['processes']==1 and stats['ner_extracted_entities']>0,'Graph')
    require(len(await rag.text_chunks.all_keys())==4,'Failed window removed')
    from .controlled_build import event_prompt
    replay=EventRequests(journal,chunks,forbidden)
    for key,c in chunks.items():
        try:
            await replay(event_prompt(c))
            require(key!='demo 1','Timeout reused as success')
        except RuntimeError:
            require(key=='demo 1','Invalid replay')
    require(replay.replayed==4 and replay.blocked==['demo 1'],'Receipt replay')
    first=journal/'demo 0.json'
    row=read(first)
    row['request']['body']['model']='unexpected'
    write_json(first,row)
    try:
        EventRequests(journal,chunks,forbidden)
    except ValueError:
        pass
    else:
        raise AssertionError('Changed request accepted')
    require(np.isfinite(rag.cross_encoder.predict([('Microsoft','Microsoft sells software')])).all(),
            'Invalid CE scores')
    seen=[]
    async def online(prompt,**kwargs):
        if 'response_format' in kwargs:
            require('Current date for reference: static' in prompt,'Clock fallback')
            seen.append('query_keywords')
            return bind_time('{"time_constraints":{"start_time":null,"end_time":null},"entities":["Microsoft"]}',
                             'query_keywords')
        seen.append('answer')
        require('# EVENTS' in prompt and '# TEXT CHUNKS' in prompt,'Time-CoT')
        return 'Example answer.\n\nComplete explanation.'
    rag.best_model_func=rag.cheap_model_func=online
    timestamps=[]
    original=rag.events_vdb.time_weighted_query
    async def capture(**kw):
        timestamps.append(kw['timestamp'])
        return await original(**kw)
    rag.events_vdb.time_weighted_query=capture
    result=await rag.aquery(texts[0],query_params())
    require(timestamps==['0','static'] and seen==['query_keywords','answer'] and
            result.endswith('Complete explanation.') and rag.last_query_trace['delivered_evidence'],
            'Missing query trace, time fallback or response altered')
    await online_tests(temp,rag,chunks)
    return dict(synthetic_windows=4,simulated_timeouts=11,failed_windows=1,progress_events=len(events),
                peak=peak,graph=checks,requests_replayed_without_resending=4,
                changed_request_rejected=True,time_probes=timestamps,
                ce_forward=True,ner_entities=stats['ner_extracted_entities'],full_response=True)


def run_tests():
    with TemporaryDirectory(prefix='dyg_timeqa_offline_') as temp:
        return dict(embedding=vectors(),native=asyncio.run(smoke(Path(temp))))

async def online_tests(temp,rag,chunks):
    import httpx2 as httpx
    import tiktoken
    import random
    from .qa_calls import Calls, observe_retrieval, one, history
    from .usage import write_usage
    from .run_qa_timeqa_hard import validate_record, record_file
    observe_retrieval(rag)
    (temp/'ledger').mkdir()
    (temp/'provenance').mkdir()
    enc=tiktoken.get_encoding('o200k_base')
    sent=[]
    delays=[]
    async def pause(delay):
        delays.append(delay)
    recovered=False
    from collections import Counter
    counter=Counter()
    def respond(request):
        body=json.loads(request.content)
        sent.append(request.headers['x-client-request-id'])
        assert not {'temperature','thinking','max_tokens','top_p'}.intersection(body)
        stage='plan' if 'response_format' in body else 'answer'
        counter[test,stage]+=1
        if test in (5,6,7):
            return httpx.Response((401,403,524)[test-5],text='error')
        if test==8 and counter[test,stage]<=10:
            codes=(401,403,408,429,500,502,503,504,524,200)
            return httpx.Response(codes[counter[test,stage]-1],json={})
        if test==3 and not recovered:
            return httpx.Response(429,json={'error':{'code':'mock'}})
        if test==4:
            raise httpx.ReadTimeout('simulated')
        if 'response_format' in body:
            assert body['max_completion_tokens']==8192
            text='{"time_constraints":{"start_time":null,"end_time":"2021-04"},"entities":["Microsoft"]}'
        else:
            assert body['max_completion_tokens']==65536
            text='UNKNOWN' if test==2 else 'Complete answer.\\nDetails.'
        return httpx.Response(200,json={'choices':[{'message':{'content':text},'finish_reason':'stop'}]})
    all_attempts=[]
    async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as client:
        for test,expected in enumerate(('OK','ABSTAIN','FAILED','NO_RECEIPT','FAILED','FAILED','FAILED','OK'),1):
            delays.clear()
            q=dict(query_id=f'synthetic:{test}',question='Which Microsoft office opened before April 2021?')
            def calls():
                return Calls(temp,test,q,rag,chunks,enc,client,'test-credential',sleep=pause)
            random.seed(42)
            row,trace,_=await one(calls(),query_params())
            assert row['status']==expected
            assert delays==list(range(2,21,2))*(0 if test<3 else 2 if test==8 else 1)
            if test<=2 or test==8:
                assert row['delivered'] and row['answer']==row['raw_response']
                assert all(e['sources'] and row['answer_context'][e['context_start']:e['context_end']]==e['text']
                           for e in row['delivered'])
            else:
                assert not row['answer'] and row['no_ranking_reason'] and row['no_delivery_reason']
            trace_path=temp/'provenance'/f'{test:04d}.json'
            write_json(trace_path,json.loads(json.dumps(trace,default=lambda x:x.tolist(),allow_nan=False)))
            from .inputs import sha
            write_json(record_file(temp,test),dict(result=row,trace_sha256=sha(trace_path),
                       receipt_sha256=[sha(temp/p) for p in row['ledger_refs']]))
            _,attempts=validate_record(temp,test,q)
            all_attempts.extend(attempts)
            random.seed(42)
            replay=calls()
            before=len(sent)
            saved,_,_=await one(replay,query_params())
            assert len(sent)==before
            assert saved['status']==expected and len(replay.reused)==len(history(temp,test,q['query_id']))
            if test==3:
                recovered=True
                manual=calls()
                manual.approved_id=attempts[-1]['client_request_id']
                fixed,_,_=await one(manual,query_params())
                assert fixed['status']=='OK' and len(sent)==before+2
                extra=history(temp,test,q['query_id'])[len(attempts):]
                assert len(extra)==2 and extra[0]['manual_resend'] and extra[0]['retries']==0
                all_attempts.extend(extra)
    assert len(sent)==len(set(sent))==4+55+22+2
    assert write_usage(temp/'usage.csv',all_attempts)==len(sent)
    print('PASS 401/403/524, timeout, 429, mixed errors, independent budgets, reuse and audited retries')
