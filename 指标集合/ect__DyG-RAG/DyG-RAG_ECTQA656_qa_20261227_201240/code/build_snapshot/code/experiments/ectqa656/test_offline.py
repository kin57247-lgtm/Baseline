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
    active=peak=0
    async def send(key,req,request_id):
        nonlocal active,peak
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
    requests=EventRequests(journal,chunks,send,sleep=lambda delay:asyncio.sleep(0))
    rag=await asyncio.to_thread(make_graph,temp/'index',forbidden)
    events=[]
    with patch.object(GraphRAG,'ainsert',side_effect=AssertionError('Second chunking')):
        stats=await insert_fixed(rag,docs,chunks,requests,records,lambda **kw:events.append(kw))
    require(len(events)==len(set(calls))==4 and len(calls)==14 and calls.count('demo 1')==11 and peak==2 and
            stats['failed_chunks']==1 and stats['unique_events']==3,'Queue, failure or NER')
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
    return dict(synthetic_windows=4,simulated_timeouts=11,failed_windows=1,progress_events=len(events),
                peak=peak,graph=checks,requests_replayed_without_resending=4,
                changed_request_rejected=True,time_probes=timestamps,
                ce_forward=True,ner_entities=stats['ner_extracted_entities'],full_response=True)


def run_tests():
    with TemporaryDirectory(prefix='dyg_ect_offline_') as temp:
        return dict(embedding=vectors(),native=asyncio.run(smoke(Path(temp))))
