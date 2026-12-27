"""Offline-only update: copy the published GLM index, merge Terra events and rebuild all edges."""
import asyncio
import json
import logging
import os
from pathlib import Path
import shutil
import time
from collections import Counter

from .supplement_terra import BASE, OUT, LEDGER, MODEL, ONLINE, saved, verified, receipt, summarize
from .inputs import REPO, EXEC, read, sha, digest, require
from .controlled_build import make_graph, event_prompt, EventRequests, graph_options
from .run_build_ectqa656 import now, output, exclusive_resume, write_json
from .prepare_ectqa656 import models
from experiments.graph_checks import check_graph, GRAPH


def coverage(index):
    import networkx as nx
    from graphrag.prompt import GRAPH_FIELD_SEP
    graph=nx.read_graphml(index/GRAPH)
    chunks=read(index/'kv_store_text_chunks.json')
    docs=read(index/'kv_store_full_docs.json')
    source_ids={s for _,a in graph.nodes(data=True) for s in a['source_id'].split(GRAPH_FIELD_SEP)}
    require(source_ids<=chunks.keys(),'Unmapped source')
    covered={chunks[k]['source_document_id'] for k in source_ids}
    return dict(windows_with_events=len(source_ids),documents_with_events=len(covered),
                windows_without_events=sorted(set(chunks)-source_ids),
                documents_without_events=sorted(set(docs)-covered))


async def generate(work, rows):
    from graphrag._op import extract_events
    async def no_model(*a,**kw):
        raise RuntimeError('Remote inference disabled')
    chunks=read(work/'kv_store_text_chunks.json')
    selected={k:chunks[k] for k,v in rows.items() if v['status']=='success'}
    prompts={digest(event_prompt(c)):k for k,c in selected.items()}
    async def replay(prompt,**kwargs):
        k=prompts[digest(prompt)]
        require(rows[k]['request']['body']['messages']==[dict(role='user',content=prompt)],'Prompt changed')
        return EventRequests.parse(rows[k]['content'])

    rag=await asyncio.to_thread(make_graph,work,no_model)
    graph=rag.event_dynamic_graph._graph
    old=set(graph)
    require(len(old)==9294 and graph.number_of_edges()==40360,'Incorrect base index')
    # Re-select even old nodes' top six neighbors. Retaining old edges here would leave stale links.
    graph.clear_edges()
    await rag._insert_start()
    def complete(**event):
        print(now(),event['sample_id'],event['status'],flush=True)
    result,stats=await extract_events(selected,rag.event_dynamic_graph,rag.events_vdb,{
        **rag.get_config_dict(),'best_model_func':replay,'resume_chunk_records':False,
        'chunk_record_dir':str(OUT/'records'),'event_extraction_concurrency':1,
        'progress_callback':complete})
    require(result is not None and not stats.get('failed') and stats['failed_chunks']==0
            and stats['total_chunks']==len(selected),'Failed local merge')
    await rag._insert_done()
    added=set()
    for k in selected:
        record=read(OUT/'records'/(k+'.json'))
        require(record['status']=='success' and sum(map(len,record['events'].values()))==rows[k]['events'],k)
        added.update(record['events'])
    require(set(graph)==old|added and stats['relationships']['processes']==1,'Node or relationship mismatch')
    checks=check_graph(work,len(old|added),stats['relationships']['unique_edges'])
    return stats,checks,len(added-old)


def check_vectors(index):
    import base64
    import numpy as np
    def matrix(folder):
        v=read(folder/'vdb_events.json')
        ids=[e['__id__'] for e in v['data']]
        x=np.frombuffer(base64.b64decode(v['matrix']),dtype=np.float32).reshape(len(ids),v['embedding_dim'])
        require(np.isfinite(x).all() and (np.linalg.norm(x,axis=1)>0).all(),'Vector data')
        return ids,x
    ids,previous=matrix(BASE/'index')
    after,updated=matrix(index)
    positions={key:i for i,key in enumerate(after)}
    current=updated[[positions[k] for k in ids]]
    return dict(base_vectors=len(ids),unchanged_vectors=int(np.all(previous==current,axis=1).sum()),
                dimension=updated.shape[1],all_finite=True)


def finish():
    start=now()
    began=time.monotonic()
    plan=verified()
    require(all(receipt(k).exists() for k in plan),'Incomplete Terra ledger')
    rows={k:saved(plan,k) for k in plan}
    require(all(v['status']!='pending' for v in rows.values()),'Check interrupted requests')
    require(len({r['client_request_id'] for r in rows.values()})==13,'Duplicate attempt IDs')
    summarize(plan)
    summary=read(OUT/'supplement_summary.json')
    require(summary['event_count']>0,'No Terra events')
    require(not (OUT/'index').exists(),'Mixed graph already published')
    print(now(),'Validated receipts',summary['counts'],summary['event_count'],flush=True)
    models()
    base=read(output(BASE,'metrics.json'))
    work=OUT/('working_'+str(time.time_ns()))
    shutil.copytree(BASE/'index',work)
    before=coverage(work)
    stats,checks,added=asyncio.run(generate(work,rows))
    after=coverage(work)
    require(set(before['windows_without_events'])-set(after['windows_without_events'])==
            {k for k,v in rows.items() if v.get('events')},'Unexpected change in source coverage')
    for name,h in base['index_sha256'].items():
        require(sha(BASE/'index'/name)==h,'Base changed')
        if name.startswith('kv_store'):
            require(sha(work/name)==h,'Corpus changed')
    vector_report=check_vectors(work)
    failed=[k for k,v in rows.items() if v['status']!='success']
    mappings=[]
    for k,v in rows.items():
        events=read(OUT/'records'/(k+'.json'))['events'] if v['status']=='success' else {}
        mappings.append(dict(chunk_id=k,document_id=v['document_id'],source_model=MODEL,
            status=v['status'],event_ids=list(events),glm_request_id=v['glm_request_id'],
            terra_request_id=v['client_request_id'],prompt_sha256=v['prompt_sha256'],
            provider_request_id=v.get('provider_request_id'),receipt_sha256=sha(receipt(k))))
    write_json(OUT/'mixed_window_provenance.json',mappings)
    write_json(output(OUT,'failures.json'),[m for m in mappings if m['chunk_id'] in failed])
    combined=output(OUT,'request_ledger.jsonl')
    with combined.open('wb') as f:
        for file in [LEDGER,OUT/'terra_ledger.jsonl']:
            with file.open('rb') as src:
                shutil.copyfileobj(src,f)
    with combined.open('rb') as f:
        ledger=[json.loads(line) for line in f]
    require(len(ledger)==710 and len({a['client_request_id'] for a in ledger})==710,'Ledger mismatch')
    require(Counter(a['window'] for a in ledger)==Counter({k:2 if k in plan else 1
            for k in read(work/'kv_store_text_chunks.json')}),'Unexpected attempt distribution')
    run=dict(task_id='ect__DyG-RAG',run_id=OUT.name,source_run=BASE.name,
        status='completed_with_failures' if failed else 'completed',mixed_build=True,
        base_index_sha256=base['index_sha256'],base_ledger_sha256=sha(LEDGER),
        ledger_sha256=sha(combined),base_model=summary['base_model'],supplement_model=MODEL,
        stage='offline_build',supplement_started=read(OUT/'started.json')['start'],
        merge_started=start,merge_seconds=round(time.monotonic()-began,3),finished_at=now(),
        base_windows_success=684,base_refusals=13,terra_attempts=13,terra_retries=0,
        base_ledger=base['ledger'],terra_ledger={k:v for k,v in summary.items() if k!='windows'},
        distinct_windows=697,successful_windows=697-len(failed),unresolved_windows=failed,
        native_template_preserved=True,additional_remote_calls_during_merge=0,
        strategy='Reuse GLM nodes and vectors. Merge new events. Clear all links and recompute native relationships.',
        graph_options=graph_options(),base_graph=base['graph_checks'],graph_checks=checks,
        new_unique_nodes=added,additional_edges=checks['edges']-base['graph_checks']['edges'],
        supplemental_extraction=stats,coverage_before=before,coverage_after=after,vector_checks=vector_report,
        cost_amount='NA',index_sha256={p.name:sha(p) for p in work.iterdir() if p.is_file()})
    for p in [Path(__file__),Path(__file__).with_name('supplement_terra.py')]:
        shutil.copyfile(p,OUT/p.name)
    shutil.copyfile(output(BASE,'config.json'),OUT/'source_config.json')
    write_json(OUT/'run.json',run)
    write_json(output(OUT,'metrics.json'),run)
    work.rename(OUT/'index')
    print('Completed',checks,after,vector_report,flush=True)


if __name__=='__main__':
    require(os.environ.get('PYTHONHASHSEED')=='42','Set PYTHONHASHSEED=42')
    os.environ.update(HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1')
    with exclusive_resume(OUT):
        logging.basicConfig(level=logging.INFO,filename=OUT/'merge.log',encoding='utf8')
        finish()
