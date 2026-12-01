"""Native hypergraph rebuilt solely from381 frozen windows and audited caches."""
import asyncio
from collections import Counter
from dataclasses import asdict
import importlib.metadata
from pathlib import Path
import shutil
import subprocess
import sys
import time
import uuid

from .build import REPO,STORE_FILES,code_hashes,now,sha,verify_in_subprocess,write_jsonl
from .config import SOURCE_COMMIT,WORKSPACE
from .embedding import embedding_batch_size,encode,requested_device
from .factory import create_rag
from .graph_bundle import read_json,save_json,publish_version,verify_version
from .llm import digest
from .v3_cache import BuildLLM
from .v3_inputs import PROFILE,SPEC,INPUTS,load_windows,export_chunks,verify_export

BUNDLE=REPO/'output/HyperGraphRAG_Temporal583_GoldDocUnion305_V3_Graph'


def source_hashes():
    result=code_hashes()
    for path in [*REPO.glob('scripts/*temporal583_v3*'),
                 WORKSPACE/'preparation/cpu_bge_m3.py',WORKSPACE/'preparation/gpu_bge_m3.py']:
        if path.is_file():
            result[str(path.resolve())]=sha(path)
    return result


def resolved_config(config):
    actual=subprocess.check_output(['git','rev-parse','HEAD'],cwd=REPO,text=True).strip()
    spec=read_json(SPEC/'baseline_config.json')
    if (actual!=SOURCE_COMMIT or config.build_model!='glm-5.3-flash'
        or config.build_url!=spec['model_roles']['build']['chat_completions_url']):
        raise ValueError('V3 requires pinned native commit and Flash BUILD')
    versions={name:importlib.metadata.version(name) for name in
        ('torch','numpy','transformers','sentence-transformers','nano-vectordb','tiktoken')}
    if versions['tiktoken']!='0.14.0':
        raise ValueError('V3 requires tiktoken0.14.0')
    return {'profile':PROFILE,'source_commit':actual,'method':'HyperGraphRAG','source_sha256':source_hashes(),
        'scope_spec_sha256':{p.name:sha(p) for p in SPEC.iterdir() if p.is_file()},
        'input_sha256':{n:sha(INPUTS/n) for n in ('corpus_305.jsonl','windows_381.jsonl')},
        'counts':{'documents':305,'windows':381,'questions':583},'splitter':'BYPASSED_EXACT_FIXED_BODY_WINDOWS',
        'native_parameters':{'mode':'hybrid','top_k':60,'cosine_threshold':0.2,'gleaning':0,
            'summary_target':500,'max_token_for_text_unit':4000,'max_token_for_global_context':4000,
            'max_token_for_local_context':4000},'api':config.public(),'automatic_retries':0,'GPT_fallback':False,
        'HTTP_concurrency':1,'minimum_dispatch_interval_seconds':3,
        'embedding':{'revision':'5617a9f61b028005a4858fdac845db406aefb181','mode':'dense CLS FP32 L2 cosine',
            'device':requested_device(),'batch_size':embedding_batch_size(),'max_bge_tokens':8192,'silent_truncation':False},
        'dependencies':versions,'prompt_file_sha256':sha(REPO/'hypergraphrag/prompt.py'),
        'dependency_lock_sha256':sha(WORKSPACE/'environment/hypergraphrag/gpu/requirements-gpu.lock.txt'),
        'preparation_guard_sha256':sha(SPEC/'scope_guard.py'),'Gold_read':False,'online_questions_read':False}


async def raw_vectors(rag,chunks,cache,run):
    """Project exact independent chunk vectors only, verify parity on this GPU."""
    import numpy as np
    from nano_vectordb import NanoVectorDB
    old_path=Path(cache['old_graph'])/'index/vdb_chunks.json'
    if cache['vectors'] and sha(old_path)!=cache['old_index_sha256']['vdb_chunks.json']:
        raise ValueError('Audited source vector index changed')
    old=NanoVectorDB(1024,storage_file=str(old_path))
    storage=getattr(old,'_NanoVectorDB__storage')
    positions={d['__id__']:i for i,d in enumerate(storage['data'])}
    ids=list(cache['vectors']);matrix=np.array([storage['matrix'][positions[cache['vectors'][cid]]] for cid in ids],dtype=np.float32).reshape(-1,1024)
    if len(ids):
        fresh=await asyncio.to_thread(encode,[chunks[cid]['content'] for cid in ids])
        cosines=np.sum(matrix*fresh,axis=1)/(np.linalg.norm(matrix,axis=1)*np.linalg.norm(fresh,axis=1))
        drift=float(np.max(np.abs(matrix-fresh)))
        if float(cosines.min())<.99999 or drift>2e-5:
            raise ValueError('Cached vectors fail current pinned encoder parity')
    else:
        cosines=np.array([]);drift=0.
    target=rag.chunks_vdb.client_storage
    target['data']=[{'__id__':cid} for cid in ids]
    target['matrix']=matrix.copy()
    await rag.chunks_vdb.upsert({cid:chunk for cid,chunk in chunks.items() if cid not in cache['vectors']})
    if len(target['data'])!=381 or target['matrix'].dtype!=np.float32:
        raise ValueError('V3 raw-vector projection is incomplete')
    save_json(run/'raw_vector_reuse_receipt.json',{'status':'PASS','reused':len(ids),'newly_encoded':len(chunks)-len(ids),
        'old_index_sha256':cache['old_index_sha256']['vdb_chunks.json'],'minimum_cosine':float(cosines.min()) if len(ids) else 'NA',
        'maximum_absolute_drift':drift,'vector_parity_probe_rows':len(ids),
        'parity_probes_are_not_new_cache_entries':True,'dtype':'float32','batch_size':embedding_batch_size()})


def summarize_requests(records,peak):
    from .online_protocol import protocol_module
    helper=protocol_module('reassessment_efficiency')
    current=[r for r in records if not r['cache_reuse']]
    historical=[r for r in records if r.get('cache_scope')]
    return {'new_build':helper._requests(current),'reused_independent_extractions':helper._requests(historical),
        'cache_reuse_count':sum(r['cache_reuse'] for r in records),'actual_new_sends':sum(r.get('dispatch_count',0) for r in current),
        'observed_peak_HTTP_concurrency_this_process':peak,'automatic_retries':0,
        'historical_cost_policy':'Original reused receipts retain original usage/cost. Reuse causes zero new physical sends; unknown price remains NA'}


async def build_v3(run,config,cache,*,transport=None):
    from hypergraphrag.operate import extract_entities
    from hypergraphrag.prompt import GRAPH_FIELD_SEP
    run=Path(run);run.mkdir(parents=True,exist_ok=True);start=time.perf_counter()
    documents,metadata,full,chunks,occurrences=load_windows()
    resolved=resolved_config(config)
    plan_path=run/'resolved_config.json'
    if plan_path.exists() and read_json(plan_path)!=resolved:
        raise ValueError('V3 config/source changed since this build started')
    save_json(plan_path,resolved);save_json(run/'build_plan.json',resolved)
    prepare=run/'inputs';prepare.mkdir(exist_ok=True)
    export_chunks(chunks,run/'build_source_windows.jsonl')
    verify_export(run/'build_source_windows.jsonl',run/'scope_build_receipt.json')
    save_json(prepare/'full_docs.json',full);save_json(prepare/'text_chunks.json',chunks)
    write_jsonl(prepare/'source_chunks.jsonl',occurrences)
    for name in ('corpus_305.jsonl','windows_381.jsonl'):
        shutil.copy2(INPUTS/name,prepare/name)
    spec_snapshot=run/'requirements';spec_snapshot.mkdir(exist_ok=True)
    for path in SPEC.iterdir():
        if path.is_file():shutil.copy2(path,spec_snapshot/path.name)
    snapshot=run/'source_snapshot';snapshot.mkdir(exist_ok=True)
    for name,value in resolved['source_sha256'].items():
        source=Path(name) if Path(name).is_absolute() else REPO/name
        dest=snapshot/(source.relative_to(WORKSPACE) if source.is_relative_to(WORKSPACE) else source.name)
        dest.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(source,dest)
        if sha(dest)!=value:raise ValueError('Source snapshot changed')
    shutil.copy2(WORKSPACE/'environment/hypergraphrag/gpu/requirements-gpu.lock.txt',run/'requirements-gpu.lock.txt')
    state_dir=run/'chunk_states';state_dir.mkdir(exist_ok=True)
    router=BuildLLM(run,config,cache,transport=transport)
    async def callback(*args,**kwargs):
        return await router(*args,**kwargs)
    done=0
    async def observer(cid,result,error):
        nonlocal done
        nodes,edges=result if result else ({},{})
        state={'chunk_id':cid,'status':getattr(error,'status','UNPARSED') if error else 'OK' if nodes and edges else 'EMPTY_EXTRACTION',
            'entity_count':len(nodes),'hyperedge_count':len(edges),'error_type':type(error).__name__ if error else None,
            'request_records':[r for r in router.records if r.get('object_id')==cid], 'source_occurrences':1,'updated_at_utc':now()}
        save_json(state_dir/f'{cid}.json',state);done+=1
        print(f'[V3 extraction] {done}/381 {cid} {state["status"]}',flush=True)
    staging=run/'index_attempts'/uuid.uuid4().hex
    rag=create_rag(staging,llm_model_func=callback,llm_role_routing=True,
        addon_params={'build_observer':observer,'continue_on_extraction_error':True})
    # No framework insertion/splitter is called. These are exactly the381 keys.
    phases=[]
    try:
        begin=time.perf_counter();await raw_vectors(rag,chunks,cache,run)
        phases.append({'phase':'raw_vectors_and_parity','wall_seconds':time.perf_counter()-begin})
        save_json(run/'build_status.json',{'status':'EXTRACTING_FIXED381','profile':PROFILE,'started_at_utc':now()})
        begin=time.perf_counter()
        graph=await extract_entities(chunks,rag.chunk_entity_relation_graph,rag.entities_vdb,rag.hyperedges_vdb,asdict(rag))
        phases.append({'phase':'native_extraction_aggregate_summary_derived_vectors','wall_seconds':time.perf_counter()-begin})
        if graph is None:raise ValueError('V3 produced no usable graph')
        rows=[read_json(state_dir/f'{cid}.json') for cid in chunks]
        successful={r['chunk_id'] for r in rows if r['status']=='OK'}
        for _,data in graph._graph.nodes(data=True):
            if not set(data.get('source_id','').split(GRAPH_FIELD_SEP))<=successful:
                raise ValueError('Rebuilt graph contains a source outside accepted V3 windows')
        for _,_,data in graph._graph.edges(data=True):
            if not set(data.get('source_id','').split(GRAPH_FIELD_SEP))<=successful:
                raise ValueError('Rebuilt graph edge has an out-of-scope source')
        rag.chunk_entity_relation_graph=graph
        await rag.full_docs.upsert(full);await rag.text_chunks.upsert(chunks);await rag._insert_done()
        counts={n:len(getattr(rag,n+'_vdb').client_storage['data']) for n in ('entities','hyperedges','chunks')}
        if counts['chunks']!=381 or not all(counts.values()):raise ValueError('V3 vector store count failure')
        expected={'full_docs':305,'chunks':381,'graph_nodes':graph._graph.number_of_nodes(),
            'graph_edges':graph._graph.number_of_edges(),'vector_counts':counts,'probe_text':documents[0]['body'][:300]}
        save_json(staging/'storage_expected.json',expected)
        if resolved_config(config)!=resolved:raise ValueError('V3 source/input/config drifted during build')
        if (run/'index').exists():raise ValueError('V3 index already published')
        staging.replace(run/'index')
        export_chunks(read_json(run/'index/kv_store_text_chunks.json'),run/'index_source_windows.jsonl')
        verify_export(run/'index_source_windows.jsonl',run/'scope_index_receipt.json')
        roles=Counter(d['role'] for _,d in graph._graph.nodes(data=True))
        manifest={'status':'COMPLETE' if len(successful)==381 else 'INCOMPLETE','profile':PROFILE,
            'source_documents':305,'unique_chunks':381,'source_chunk_occurrences':381,'successful_chunks':len(successful),
            'missing_chunks':{r['chunk_id']:r['status'] for r in rows if r['status']!='OK'},
            'entities':roles['entity'],'hyperedges':roles['hyperedge'],'graph_edges':expected['graph_edges'],
            'vector_counts':counts,'index_sha256':{n:sha(run/'index'/n) for n in (*STORE_FILES,'storage_expected.json')},
            'source_mapping_sha256':sha(prepare/'source_chunks.jsonl'),'scope_manifest_sha256':sha(SPEC/'scope_manifest.json'),
            'scope_receipts':{n:sha(run/n) for n in ('scope_build_receipt.json','scope_index_receipt.json')},
            'build_plan_sha256':sha(plan_path),'cache_audit_sha256':digest(cache),'extraction_model_counts':{'glm-5.3-flash':len(successful)},
            'mixed_extraction_models':False,'automatic_retries':0,'global_graphs_reused':0,
            'storage_reload':{'status':'PENDING'},'completed_at_utc':now(),'Gold_read':False,'online_questions_read':False}
        save_json(run/'build_manifest.json',manifest)
        return manifest
    finally:
        router.close()
        save_json(run/'build_request_accounting.json',summarize_requests(router.records,router.peak_concurrency))
        save_json(run/'build_timings.json',{'phases':phases,'build_driver_wall_seconds':time.perf_counter()-start,
            'includes_network_waiting':True,'excludes_new_process_reload_and_publication':True})


def publish(run,*,bundle=BUNDLE):
    run=Path(run).resolve();bundle=Path(bundle).resolve()
    manifest=verify_version(run)
    if manifest['profile']!=PROFILE or manifest['status']!='COMPLETE' or manifest['successful_chunks']!=381:
        raise ValueError('Only a complete381 V3 graph can be shared')
    if read_json(run/'storage_reload.json')['status']!='PASS_RELOAD':
        raise ValueError('V3 graph must pass new-process GPU reload')
    version=bundle/'versions'/(run.parent.name+'_'+run.name)
    version.parent.mkdir(parents=True,exist_ok=True)
    if version.exists():
        if sha(version/'build_manifest.json')!=sha(run/'build_manifest.json'):
            raise ValueError('Published V3 version already differs')
    else:
        temp=version.parent/('.publish-'+uuid.uuid4().hex)
        shutil.copytree(run,temp,ignore=shutil.ignore_patterns('index_attempts','.build.lock'))
        verify_version(temp);temp.replace(version)
    publish_version(bundle,version)
    save_json(bundle/'bundle.json',{'schema':'HGR_SHARED_V3_GRAPH','profile':PROFILE,'source_run':str(run),
        'version':str(version.relative_to(bundle)),'status':'COMPLETE','documents':305,'windows':381,
        'build_scope':'PASS','index_scope':'PASS','new_process_GPU_reload':'PASS','published_at_utc':now()})
    return version
