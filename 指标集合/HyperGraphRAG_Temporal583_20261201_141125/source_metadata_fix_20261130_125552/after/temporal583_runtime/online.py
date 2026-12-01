"""Native hybrid query audit on an immutable graph; never opens scoring Gold."""
from contextlib import ExitStack
import asyncio
import csv
from dataclasses import asdict
import hashlib
import io
from pathlib import Path
import time
from unittest.mock import patch

from .build import REPO, code_hashes, sha
from .config import CORPUS_PROFILE, WORKSPACE
from .data import load_online_queries
from .graph_bundle import read_json, save_json, verify_version
from .llm import make_llm_func
from .online_protocol import PROTOCOL_FILE, RULES_FILE, protocol_sources, question_contract
from .source_metadata import POLICY as METADATA_POLICY, SCHEMA as METADATA_SCHEMA
from .source_metadata import source_metadata_rows, render_source_metadata

GRAPH_VERSION = 'repair_gpt7_job385892_73d336b0'
GRAPH = REPO / 'output/HyperGraphRAG_Temporal583_FullCorpus609_Graph/versions' / GRAPH_VERSION


def online_code_hashes():
    result = {str(REPO / name): digest for name, digest in code_hashes().items()}
    for p in protocol_sources() + [REPO / 'scripts/run_hypergraphrag_temporal583_full.py',
                                  REPO / 'scripts/run_hypergraphrag_temporal583_full.sbatch']:
        result[str(p)] = sha(p)
    for pattern in ('scripts/*temporal583_v3_qa*', 'scripts/audit_hypergraphrag_temporal583_source_coverage.py'):
        for p in REPO.glob(pattern):
            if p.is_file():result[str(p)]=sha(p)
    for p in (WORKSPACE/'最新要求').glob('*'):
        if p.is_file():result[str(p)]=sha(p)
    v3_rules=WORKSPACE/'TH-RAG/evaluate/reassessment_rules_temporal583_v3.json'
    if v3_rules.is_file():result[str(v3_rules)]=sha(v3_rules)
    return result


def preflight(graph=GRAPH):
    graph = Path(graph).resolve(); manifest = verify_version(graph)
    if manifest['status'] != 'COMPLETE' or manifest['successful_chunks'] != 1533 or manifest['missing_chunks']:
        raise ValueError('Require the complete1533-chunk frozen graph')
    if read_json(graph / 'storage_reload.json')['status'] != 'PASS_RELOAD':
        raise ValueError('Frozen graph did not pass reload')
    queries = load_online_queries()
    return {'graph_version': str(graph), 'graph_manifest_sha256': sha(graph / 'build_manifest.json'),
        'index_sha256': manifest['index_sha256'], 'question_count': len(queries),
        'queries_sha256': sha(WORKSPACE / 'datasets/temporal583/online/queries.jsonl'),
        'mixed_extraction_models': manifest.get('mixed_extraction_models', False),
        'extraction_model_counts': manifest.get('extraction_model_counts'),
        'protocol_sha256': sha(PROTOCOL_FILE), 'rules_sha256': sha(RULES_FILE),
        'source_sha256': online_code_hashes(), 'graph_rebuilt': False, 'gold_read': False}


def csv_contents(text):
    if not text.strip():return []
    rows = list(csv.reader(io.StringIO(text.strip())))
    if [v.strip() for v in rows[0]] != ['id','content']:
        raise ValueError('Native source table header changed')
    if any(len(row)!=2 for row in rows[1:]):raise ValueError('Malformed native source CSV')
    return [row[1] for row in rows[1:]]


def decode_sources(source_table, chunks, combined_contents=None):
    """Verify native rendered source content, including its CSV-like combined form."""
    contents = csv_contents(source_table) if combined_contents is None else combined_contents
    if combined_contents is not None:
        # Native process_combine_contexts emits unquoted content. Do not silently
        # repair or reserialize it; verify its exact literal rendering instead.
        if any(f'{i},\t{text}' not in source_table for i,text in enumerate(contents,1)):
            raise ValueError('Combined native source rendering mismatch')
    lookup = {}
    for cid, chunk in chunks.items():
        lookup.setdefault(hashlib.sha256(chunk['content'].encode()).hexdigest(), []).append((cid,chunk))
    objects=[]; unmatched=[]
    for ordinal, content in enumerate(contents,1):
        matches = [(cid,c) for cid,c in lookup.get(hashlib.sha256(content.encode()).hexdigest(),[])
                   if c['content']==content]
        if not matches:unmatched.append({'source_row':ordinal,'content_sha256':hashlib.sha256(content.encode()).hexdigest()})
        for cid,chunk in matches:
            for source in chunk['source_mappings']:
                objects.append({'kind':'chunk','chunk_id':cid,'source':source,'raw_text':content,
                    'text':'Decoded native source cell\n'+content,'derived_summary':False,
                    'delivery_representation':'Lossless source-cell audit view; prefix is not injected text',
                    'serialized_request_locator':{'section':'Sources','source_row':ordinal}})
    return objects,unmatched


class QueryTrace:
    def __init__(self,chunks,*,include_source_metadata=False):
        self.chunks=chunks;self.include_source_metadata=include_source_metadata
        self.token_cache={};self.reset()

    def reset(self):
        self.context=None;self.tables=[];self.searches=[];self.selection=[]
        self.objects=[];self.unmatched=[];self.source_table=None;self.combined_contents=None
        self.mapping_verified=False
        self.native_context=None;self.metadata_rows=[];self.metadata_section=None

    def install(self,rag,stack):
        from hypergraphrag import operate
        from hypergraphrag.utils import encode_string_by_tiktoken
        original_context=operate._build_query_context
        original_combine=operate.combine_contexts
        original_truncate=operate.truncate_list_by_token_size
        def combine(entities,relationships,sources):
            result=original_combine(entities,relationships,sources)
            contents=list(dict.fromkeys(csv_contents(sources[0])+csv_contents(sources[1])))
            self.tables.append((result[2],contents));return result
        async def context(*args,**kwargs):
            result=await original_context(*args,**kwargs);self.native_context=result
            if isinstance(result,str):
                found=[x for x in self.tables if result.endswith('\n'+x[0]+'\n```\n')]
                if found:
                    self.source_table,self.combined_contents=max(found,key=lambda x:len(x[0]))
                    self.objects,self.unmatched=decode_sources(self.source_table,self.chunks,self.combined_contents)
                    self.mapping_verified=not self.unmatched
                if self.include_source_metadata:
                    if not self.mapping_verified:
                        raise ValueError('Cannot attach public metadata to unverified native source cells')
                    self.metadata_rows=source_metadata_rows(self.objects)
                    self.metadata_section=render_source_metadata(self.metadata_rows)
                    result += self.metadata_section
            self.context=result
            return result
        for name in ('_get_node_data','_get_edge_data'):
            original=getattr(operate,name)
            async def capture(*args,_original=original,**kwargs):
                value=await _original(*args,**kwargs);self.tables.append((value[2],None));return value
            stack.enter_context(patch.object(operate,name,capture))
        def tokens(text):
            key=hashlib.sha256(text.encode()).hexdigest()
            if key not in self.token_cache:self.token_cache[key]=len(encode_string_by_tiktoken(text))
            return self.token_cache[key]
        def truncate(data,key,max_token_size):
            result=original_truncate(data,key,max_token_size)
            self.selection.append({'stage':'native_retrieval_context_selection','reason':'native_token_budget',
                'callsite':getattr(key,'__qualname__','unknown'),'original_units':len(data),
                'retained_units':len(result),'dropped_units':len(data)-len(result),
                'original_proxy_tokens':sum(tokens(key(x)) for x in data),
                'retained_proxy_tokens':sum(tokens(key(x)) for x in result),'max_token_size':max_token_size})
            return result
        stack.enter_context(patch.object(operate,'combine_contexts',combine))
        stack.enter_context(patch.object(operate,'_build_query_context',context))
        stack.enter_context(patch.object(operate,'truncate_list_by_token_size',truncate))
        for name in ('entities','hyperedges'):
            storage=getattr(rag,name+'_vdb');original=storage.query
            async def search(*args,_original=original,_kind=name,**kwargs):
                result=await _original(*args,**kwargs)
                self.searches.append({'unit':_kind,'top_k':kwargs.get('top_k'),
                    'candidates':[{'rank':i+1,'id':r['id'],'distance':float(r['distance']),
                        'entity_name':r.get('entity_name'),'hyperedge_name':r.get('hyperedge_name')}
                        for i,r in enumerate(result)]})
                return result
            stack.enter_context(patch.object(storage,'query',search))


def protect_index(rag,stack):
    async def forbidden(*args,**kwargs):raise RuntimeError('Online query attempted to modify the frozen graph/index')
    targets=[(rag.full_docs,('upsert','drop','index_done_callback')),
        (rag.text_chunks,('upsert','drop','index_done_callback')),
        (rag.chunk_entity_relation_graph,('upsert_node','upsert_edge','delete_node','index_done_callback'))]
    targets += [(getattr(rag,name+'_vdb'),('upsert','index_done_callback','delete_entity','delete_relation'))
                for name in ('entities','hyperedges','chunks')]
    for target,methods in targets:
        for name in methods:
            if hasattr(target,name):stack.enter_context(patch.object(target,name,forbidden))


async def generate(run_dir,config,*,graph=GRAPH,transport=None,queries=None,allow_subset=False,
                   scope_preflight=None,corpus_profile=CORPUS_PROFILE,rules_file=RULES_FILE,
                   include_source_metadata=False):
    from .factory import create_rag
    from hypergraphrag import QueryParam
    graph=Path(graph).resolve();run_dir=Path(run_dir).resolve()
    audit=(scope_preflight or preflight)(graph) if not allow_subset else {'graph_version':str(graph),
        'graph_manifest_sha256':sha(graph/'build_manifest.json'),'source_sha256':online_code_hashes()}
    queries=load_online_queries() if queries is None else queries
    if not allow_subset and len(queries)!=583:raise ValueError('Need all583 questions')
    run_dir.mkdir(parents=True,exist_ok=True)
    params=QueryParam(response_type='One JSON object with final_answer and explanation')
    plan={**audit,'profile':corpus_profile,'schema':'HYPERGRAPHRAG_TEMPORAL583_FULL_V1','api':config.public(),
        'query_parameters':asdict(params),'HTTP_concurrency':1,
        'answer_contract':'question-only explicit short final_answer JSON; reasoning in explanation',
        'source_metadata_policy':METADATA_POLICY if include_source_metadata else {'enabled':False},
        'fresh_run_does_not_import_answer_cache':True,
        'phase_order':['online_without_gold','freeze_without_gold','offline_score_without_network','report']}
    plan_path=run_dir/'experiment_plan.json'
    if plan_path.exists() and read_json(plan_path)!=plan:raise ValueError('Online code/config/graph changed; use a new run')
    save_json(plan_path,plan)
    save_json(run_dir/'shared_graph_source.json',{'status':'COMPLETE','source_directory':str(graph),
        'shared_directory':str(graph.parents[1]),'successful_chunks':read_json(graph/'build_manifest.json')['successful_chunks'],
        'missing_chunks':{},'manifest_sha256':sha(graph/'build_manifest.json')})
    protocols={q['question_id']:question_contract(q['query'],rules_file) for q in queries}
    state={};callback=make_llm_func(run_dir,config=config,transport=transport)
    next_dispatch=0.0
    # Use the same checksum-covered chunk KV as the native query, including its
    # source mappings, rather than a separate preparation copy.
    trace=QueryTrace(read_json(graph/'index/kv_store_text_chunks.json'),include_source_metadata=include_source_metadata)
    async def llm(prompt,system_prompt=None,history_messages=None,*,request_stage=None,**kwargs):
        nonlocal next_dispatch
        if request_stage not in {'query_keywords','final_answer'}:raise ValueError('Online callback forbids BUILD and scoring')
        kwargs['object_id']=state['qid']
        if request_stage=='final_answer':
            state['retrieval_seconds']=time.perf_counter()-state['started']
            system_prompt += '\n\n---Frozen answer format contract---\n'+protocols[state['qid']][1]
        wait=next_dispatch-time.perf_counter()
        if wait>0:await asyncio.sleep(wait)
        next_dispatch=time.perf_counter()+3
        before=len(callback.router.records)
        try:
            return await callback(prompt,system_prompt,history_messages,request_stage=request_stage,**kwargs)
        finally:
            latest=callback.router.records[before:]
            if latest and latest[-1].get('http_status')==429:
                next_dispatch=max(next_dispatch,time.perf_counter()+60)
    rag=create_rag(graph/'index',llm_model_func=llm,llm_role_routing=True)
    folder=run_dir/'questions';folder.mkdir(exist_ok=True);predictions=[]
    try:
        with ExitStack() as stack:
            protect_index(rag,stack);trace.install(rag,stack)
            for i,q in enumerate(queries):
                qid=q['question_id'];path=folder/(str(qid)+'.json')
                if path.exists():
                    old=read_json(path)
                    if old['query']!=q['query']:raise ValueError('Resumed query changed')
                    predictions.append(old);continue
                state.clear();state.update(qid=qid,started=time.perf_counter());trace.reset()
                start=len(callback.router.records);result=None;error=None
                try:result=await rag.aquery(q['query'],QueryParam(**asdict(params)))
                except Exception as caught:error=caught
                events=[dict(r) for r in callback.router.records[start:]]
                finals=[r for r in events if r['stage']=='final_answer']
                final=read_json(finals[-1]['reference']) if finals else None
                raw=final.get('content') if final else None
                status=final['status'] if final else ('RETRIEVAL_'+getattr(error,'status','ERROR') if error else 'RETRIEVAL_EMPTY')
                verified=bool(final and trace.mapping_verified and trace.context is not None and
                    any(trace.context in m.get('content','') for m in final['request']['messages']))
                if final and final.get('http_status')==200:
                    delivery='ACCEPTED' if final['status']=='OK' else 'HTTP_ACCEPTED_ANSWER_FAILED'
                elif final and final['status']=='DISPATCH_UNKNOWN':delivery='UNKNOWN'
                else:delivery='UNKNOWN' if final and final.get('dispatch_count',0)>0 else 'NOT_DISPATCHED'
                cap=dict(final.get('capacity') or {}) if final else None
                if cap is not None:cap['native_context_selection']=trace.selection
                row={'method':'HyperGraphRAG','run_id':run_dir.name,'corpus_profile':corpus_profile,**q,
                    'prediction_status':status,'final_answer':raw,'result':raw,'native_returned_response':result,
                    'finish_reason':final.get('finish_reason') if final else None,'requests':events,
                    'request_reference':[e['reference'] for e in events],
                    'response_reference':finals[-1]['reference'] if finals else None,
                    'raw_response_ref':finals[-1]['reference'] if finals else None,
                    'native_candidates':{'searches':trace.searches,'edges':None,
                        'rank_unit':'entities/hyperedges; no invented native document order'},
                    'ordered_delivered_evidence':trace.objects,'delivered_sources':[o['source'] for o in trace.objects],
                    'evidence_delivery_state':delivery,'delivery_verified_against_raw_request':verified,
                    'evidence_sha256':hashlib.sha256(trace.context.encode()).hexdigest() if trace.context is not None else None,
                    'delivery_trace':{'source_table':trace.source_table,'combined_contents':trace.combined_contents,
                        'context':trace.context,'unmatched_cells':trace.unmatched,
                        'native_context':trace.native_context,
                        'source_metadata_schema':METADATA_SCHEMA if include_source_metadata else None,
                        'source_metadata':trace.metadata_rows,'source_metadata_section':trace.metadata_section},
                    'source_metadata_verified_against_raw_request':bool(verified and include_source_metadata),
                    'capacity_accounting':cap,'native_context_selection':trace.selection,
                    'usage':final.get('usage') if final else None,
                    'retrieval_seconds':state.get('retrieval_seconds',time.perf_counter()-state['started']),
                    'latency':{'total_seconds':time.perf_counter()-state['started']},
                    'error_type':type(error).__name__ if error else None}
                save_json(path,row);predictions.append(row)
                print(f'[ONLINE] {i+1}/{len(queries)} qid={qid} {status}',flush=True)
                if events and events[-1].get('http_status') in {401,403}:
                    raise RuntimeError('API authentication/authorization rejected; checkpoints retained, no further questions dispatched')
    finally:callback.router.close()
    generated=run_dir/'generated';generated.mkdir(exist_ok=True)
    save_json(generated/'temporal583_answers_short.json',predictions)
    if online_code_hashes()!=audit['source_sha256']:raise ValueError('Online source changed during the job')
    if not allow_subset:verify_version(graph)
    return predictions
