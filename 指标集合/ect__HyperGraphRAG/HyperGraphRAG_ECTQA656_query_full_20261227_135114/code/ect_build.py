"""Build only the 697 fixed ECT windows. No question file is opened."""
import asyncio
import time
from dataclasses import asdict
from pathlib import Path

from ect_api import Ledger, Failure, STOP
from ect_data import ROLES, STAGE, check, read, save, staged
from ect_run import (ATTEMPTS, copy_dir, graph_path, inventory, launch,
                     matches, native, specification)


async def checkpoint(rag, folder):
    if not folder.exists():
        copy_dir(STAGE/'corpus',folder)
    graph = rag.chunk_entity_relation_graph
    graph._graphml_xml_file = str(folder/Path(graph._graphml_xml_file).name)
    await graph.index_done_callback()
    for index in (rag.entities_vdb,rag.hyperedges_vdb,rag.chunks_vdb):
        index._client.storage_file = str(folder/Path(index._client_file_name).name)
        await index.index_done_callback()
    hashes = inventory(folder)
    check(len(hashes)==6, 'Incomplete graph snapshot')
    return dict(slot=folder.name,hashes=hashes, nodes=graph._graph.number_of_nodes(),
                edges=graph._graph.number_of_edges())


async def extract(rag, ledger, chunk):
    from hypergraphrag import operate
    cid = chunk['chunk_id']
    def observe(name, fields):
        ledger.observe(name,fields)
        if name == 'structured' and not (fields['entities'] and fields['hyperedges']):
            ledger.reject_extraction()
            raise Failure('UNPARSEABLE')
        if name == 'summary':
            node = rag.chunk_entity_relation_graph._graph.nodes.get(fields['item'],{})
            fields['source_ids'] = sorted(set([cid]+node.get('source_id','').split('<SEP>'))-{''})
    token = operate.observer.set(observe)
    # The CLI processes exactly one window at a time. Cancel orphan native subtasks on failure.
    existing = asyncio.all_tasks()
    try:
        graph = await operate.extract_entities({cid:chunk}, rag.chunk_entity_relation_graph,
                    rag.entities_vdb,rag.hyperedges_vdb,asdict(rag))
        check(graph is not None, 'Empty graph')
        await rag.chunks_vdb.upsert({cid:chunk})
    finally:
        operate.observer.reset(token)
        pending = asyncio.all_tasks()-existing
        for task in pending:
            task.cancel()
        if pending:
            await asyncio.gather(*pending,return_exceptions=True)


async def process(job, state, model, rag, ledger, chunk, number, delay=asyncio.sleep):
    started = time.monotonic()
    cid = chunk['chunk_id']
    trace = job.root/'provenance'/'traces'/f'{number:04}.json'
    attempts = read(trace) if trace.exists() else []
    row = {k:chunk[k] for k in ('chunk_id','document_id','start','end','source_sha256')}
    while len(attempts)<ATTEMPTS and not (attempts and attempts[-1]['error'] in STOP):
        n = len(attempts)+1
        ledger.begin(cid,n)
        start = time.monotonic()
        try:
            await extract(rag,ledger,chunk)
        except Exception as exc:
            error = ledger.blocked or (str(exc) if isinstance(exc,Failure) else type(exc).__name__)
            job.log(f'{cid} | 尝试 {n}/{ATTEMPTS} | {error}')
            attempts.append(dict(attempt=n,error=error,calls=ledger.calls,events=ledger.events,
                                 seconds=time.monotonic()-start))
            save(trace,attempts)
            # Parse and transport errors before the structured event cannot mutate the graph.
            if any(e=='structured' for e,_ in ledger.events) and error!='UNPARSEABLE':
                rag = None
            if error in STOP or n==ATTEMPTS:
                break
            if error in ('HTTP_ERROR','RATE_LIMIT','INVALID_RESPONSE','TRUNCATED','UNPARSEABLE'):
                await delay(min(30,2**(n-1)))
            if rag is None:
                rag = native(graph_path(job.root,state),model,ledger)
        else:
            slot = 'B' if state['slot']=='A' else 'A'
            new = await checkpoint(rag,job.root/'provenance'/slot)
            attempts.append(dict(attempt=n,error=None,calls=ledger.calls,events=ledger.events,
                                 seconds=time.monotonic()-start))
            state.update(new)
            row.update(status='OK',error=None)
            break
    else:
        rag = None
    if 'status' not in row:
        error = attempts[-1]['error']
        row.update(status='NO_RECEIPT' if error=='NO_RECEIPT' else 'FAILED',error=error)
    row.update(attempts=attempts,seconds=time.monotonic()-started)
    return row,rag


async def run(job,fresh):
    from complextr_embedding import local_embedding
    _, chunks = staged()
    samples = [{k:c[k] for k in ('chunk_id','document_id','start','end','source_sha256')}
               for c in chunks.values()]
    spec = specification(True)
    previous = None if fresh else next((p for p in matches('build',spec)
                                       if (p/'checkpoint.json').exists()),None)
    job.register(spec,samples,previous)
    ledger = Ledger(job.root,True)
    job.log('加载本地 BGE-M3 | GLM low | 固定窗口 | 每窗口最多 10 次')
    model = local_embedding(ROLES['embedding'],batch_size=4)
    if previous:
        state = read(previous/'checkpoint.json')
        path = graph_path(previous,state)
        copy_dir(path,job.root/'provenance'/state['slot'])
        for i in range(state['processed']):
            row = read(previous/'records'/f'{previous.name}_record_{i:04}.json')
            check(row['chunk_id']==samples[i]['chunk_id'], 'Resume mismatch')
            job.finish_item(i,row,True)
        rag = native(graph_path(job.root,state),model,ledger)
    else:
        path = job.root/'provenance'/'A'
        copy_dir(STAGE/'corpus',path)
        rag = native(path,model,ledger)
        state = dict(processed=0,**await checkpoint(rag,path))
    save(job.root/'checkpoint.json',state)
    job.log('开始原生实体与超边抽取')
    for i, chunk in enumerate(chunks.values()):
        if i < state['processed']:
            continue
        if rag is None:
            rag = native(graph_path(job.root,state),model,ledger)
        row,rag = await process(job,state,model,rag,ledger,chunk,i)
        job.finish_item(i,row)
        state['processed'] = i+1
        save(job.root/'checkpoint.json',state)
    job.meta['graph'] = state
    job.log(f"图已保存 | 节点 {state['nodes']} | 连接 {state['edges']} | 失败清单 {job.file('failures.json')}")


if __name__=='__main__':
    launch('build',697,run)
