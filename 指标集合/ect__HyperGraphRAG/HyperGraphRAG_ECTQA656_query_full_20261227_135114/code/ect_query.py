"""Native ECT hybrid retrieval and answers. Never start on an unfinished graph."""
import time
from dataclasses import asdict

from ect_api import Ledger, Failure
from ect_data import TASK, ROLES, check, encode, read, save, sha, staged, questions
from ect_run import (copy_dir, graph_path, launch, matches, native, params, specification)


def source(chunk):
    return {k:chunk[k] for k in ('document_id','chunk_id','start','end','source_sha256')}


def evidence(ledger,rag,chunks):
    from hypergraphrag.utils import list_of_list_to_csv
    graph = rag.chunk_entity_relation_graph._graph
    routes, quotas = {}, {}
    mode = None
    for event,f in ledger.events:
        if event=='ranking':
            kind = f['kind']
            routes[kind] = [dict(name=r.get('entity_name',r.get('hyperedge_name')),
                           rank=i,score=float(r['distance']),id=r['id'])
                           for i,r in enumerate(f['results'],1)]
        elif event=='quota':
            quotas[f['category']] = f
        elif event=='context':
            mode = f['mode']
    for group in routes.values():
        for r in group:
            r['sources'] = [source(chunks[k]) for k in graph.nodes[r['name']]['source_id'].split('<SEP>')]
    trace = dict(routes=routes,mode=mode,quotas={})
    for key,q in quotas.items():
        trace['quotas'][key] = dict(limit=q['limit'],kept=q['kept'],
            items=[{k:(float(v) if hasattr(v,'dtype') else v) for k,v in t.items()
                    if k not in ('data','description')} for t in q['items']])
    if 'answer' not in ledger.last:
        return trace,'',[]
    context = ledger.context
    delivered = []
    def kept(name):
        q = quotas.get(name,dict(items=[],kept=0))
        return q['items'][:q['kept']]
    def entries(branch):
        entities = ([r['name'] for r in routes.get('entities',[])] if branch=='local' else
                    [r['entity_name'] for r in kept('global_entities')])
        relations = ([r['src_tgt'][1] for r in kept('local_relationships')] if branch=='local' else
                     [r['hyperedge'] for r in kept('global_hyperedges')])
        return [entities,relations,[r['id'] for r in kept(branch+'_sources')]]
    local, glob = entries('local'),entries('global')
    cursor = 0
    for j,kind in enumerate(('entity','hyperedge','chunk')):
        ids = glob[j]+local[j] if mode=='hybrid' else (local[j] if mode=='local' else glob[j])
        seen = {}
        for key in ids:
            if kind=='chunk':
                fields = [chunks[key]['content']]
                cids = [key]
            else:
                node = graph.nodes[key]
                cids = node['source_id'].split('<SEP>')
                fields = ([key,node.get('entity_type','UNKNOWN'),node.get('description','UNKNOWN')]
                          if kind=='entity' else [key,'|'.join(graph.neighbors(key))])
            if mode=='hybrid':
                value = ','.join(fields)
                if value in seen:
                    for cid in cids:
                        src = source(chunks[cid])
                        if src not in seen[value]['sources']:
                            seen[value]['sources'].append(src)
                    continue
                text = f'{len(seen)+1},\t{value}'
            else:
                text = list_of_list_to_csv([[len(seen),*fields]]).removesuffix('\r\n')
            a = context.index(text,cursor)
            cursor = a+len(text)
            unit = dict(rank=len(delivered)+1,unit_id=key,kind=kind,score=None,
                        sources=[source(chunks[c]) for c in cids],
                        context_start=a,context_end=cursor,text=text)
            seen[text if mode!='hybrid' else value] = unit
            delivered.append(unit)
    return trace,context,delivered


async def answer(rag,ledger,q,chunks,i):
    from hypergraphrag import operate
    start = time.monotonic()
    ledger.begin(q['query_id'],1)
    token = operate.observer.set(ledger.observe)
    status, error, result = 'OK',None,''
    try:
        result = await rag.aquery(q['question'],params())
        if 'answer' not in ledger.last or not result.strip():
            raise Failure('No native answer after keyword extraction')
    except Exception as exc:
        error = ledger.blocked or (str(exc) if isinstance(exc,(Failure,ValueError)) else type(exc).__name__)
        status = 'NO_RECEIPT' if error=='NO_RECEIPT' else 'FAILED'
    finally:
        operate.observer.reset(token)
    last = ledger.last.get('answer',{})
    raw = last.get('content','')
    if raw.strip() and last.get('status') in ('UNKNOWN','REFUSED'):
        result,status,error = raw,'ABSTAIN',None
    try:
        trace,context,units = evidence(ledger,rag,chunks)
    except (ValueError, KeyError, TypeError, IndexError) as exc:
        context = ledger.context if last else ''
        trace,units = dict(mapping_error=type(exc).__name__),[]
    ref = f'ledger/questions/{i:04}.json'
    save(ledger.root/ref,dict(calls=ledger.calls,error=error,trace=trace,query_id=q['query_id']))
    return dict(**q,task_id=TASK,status=status,error=error,answer=result if not error else '',
                raw_response=raw,answer_items=None,ledger_ref=ref,
                answer_context=context,context_sha256=sha(context.encode()),delivered=units,
                ranked=[],ranked_reason='Separate native entity and hyperedge ranks in ledger; no joint rank',
                no_delivery_reason=None if units else trace.get('mapping_error') or
                    ('No final answer request' if not last else 'Empty retrieval'),
                retrieval_success=ledger.context is not None,answer_success=not error,
                usage=last.get('usage'),latency_ms=last.get('latency_ms'),seconds=time.monotonic()-start)


async def run(job,fresh):
    from complextr_embedding import local_embedding
    _,chunks = staged()
    qs = questions()
    build = next(matches('build',specification(True)),None)
    check(build is not None,'Run ect_build.py first')
    info = read(build/'run.json')
    check(info['status'] in ('COMPLETE','COMPLETE_WITH_FAILURES') and
          info['graph']['processed']==697 and info['graph']['edges']>0,
          'Need a finished, nonempty ECT graph. Review build failures.')
    missing = 697-info['counts'].get('OK',0)
    job.meta['failed_windows'] = missing
    job.log(f'构图已处理 697 个窗口 | 其中 {missing} 个窗口未入图')
    path = graph_path(build,info['graph'])
    spec = dict(specification(False), graph=info['graph']['hashes'],build_id=build.name,
                query_param=asdict(params()))
    previous = None if fresh else next(matches('query',spec),None)
    job.register(spec,qs,previous)
    job.meta['build_run_id'] = build.name
    job.log(f'加载图 {build.name} | 本地 BGE-M3 | GPT low')
    copy_dir(path,job.root/'provenance'/'graph')
    copy_dir(build/'ledger',job.root/'ledger')
    ledger = Ledger(job.root,False)
    model = local_embedding(ROLES['embedding'],batch_size=4)
    rag = native(job.root/'provenance'/'graph',model,ledger)
    check(rag.text_chunks._data==chunks,'Graph windows do not match ECT')
    with (job.root/'results.jsonl').open('w',encoding='utf8',newline='\n') as out:
        for i,q in enumerate(qs):
            prior = previous and previous/'records'/f'{previous.name}_record_{i:04}.json'
            reuse = bool(prior and prior.exists() and read(prior)['status']!='FAILED')
            if reuse:
                row = read(prior)
                check(all(row[k]==v for k,v in q.items()),'Resume mismatch')
            else:
                row = await answer(rag,ledger,q,chunks,i)
            job.finish_item(i,row,reuse)
            out.write(encode(row)+'\n')
            out.flush()


if __name__=='__main__':
    launch('query',656,run)
