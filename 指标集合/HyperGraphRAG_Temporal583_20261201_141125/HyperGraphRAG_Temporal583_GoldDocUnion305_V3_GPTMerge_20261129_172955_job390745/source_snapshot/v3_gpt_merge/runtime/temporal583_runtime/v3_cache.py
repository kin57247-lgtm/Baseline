"""Audit independent extraction/vector caches; no reuse of609 global graph."""
import asyncio
from contextlib import redirect_stdout
from dataclasses import asdict
import hashlib
import io
from pathlib import Path
import time

from .build import REPO,now,sha
from .graph_bundle import read_json,save_json,verify_version
from .llm import LLMConfig,StageError,digest,make_llm_func,prepare_messages,wire_body
from .recovery import accepted_extraction
from .v3_inputs import PROFILE,SPEC,WORKSPACE,text_sha

OLD_GRAPH=REPO/'output/HyperGraphRAG_Temporal583_FullCorpus609_Graph/versions/repair_gpt7_job385892_73d336b0'


async def extraction_requests(chunks,config):
    """Ask the pinned native extractor to render requests, without sending any."""
    from hypergraphrag.operate import extract_entities
    captured={}
    class Captured(RuntimeError):
        pass
    async def callback(prompt,system_prompt=None,history_messages=None,*,request_stage=None,object_id=None,**kwargs):
        messages,_=prepare_messages(prompt,system_prompt,history_messages,request_stage=request_stage,**kwargs)
        captured[object_id]=wire_body(config,request_stage,messages)
        raise Captured()
    async def observer(*args):
        pass
    global_config={'llm_model_func':callback,'entity_extract_max_gleaning':0,
        'addon_params':{'llm_role_routing':True,'build_observer':observer,'continue_on_extraction_error':True}}
    with redirect_stdout(io.StringIO()):
        await extract_entities(chunks,None,None,None,global_config)
    if set(captured)!=set(chunks):
        raise ValueError('Native request capture missed windows')
    return captured


def verify_receipt(record,body):
    if record.get('stage')!='build_extraction' or record.get('status')!='OK' or record.get('request')!=body:
        raise ValueError('Extraction cache model/template/full request differs')
    if record.get('finish_reason') not in {'stop','end_turn','eos_token'}:
        raise ValueError('Extraction cache was not normally completed')
    if text_sha(record['raw_response'])!=record['response_sha256']:
        raise ValueError('Cached raw provider response hash mismatch')
    response=record.get('response')
    if not response or response['choices'][0]['message']['content']!=record['content']:
        raise ValueError('Cached content is not the recorded provider message')


async def audit_cache(directory,chunks,config,*,old_graph=OLD_GRAPH):
    directory=Path(directory);directory.mkdir(parents=True,exist_ok=True)
    old_graph=Path(old_graph).resolve();old_manifest=verify_version(old_graph)
    bundle=old_graph.parents[1];base=bundle/'versions/base_job385594'
    plan=read_json(base/'build_plan.json')
    if plan['source_commit']!='d587cdf8c3fe2be7719557f845324cb3a321f5e2':
        raise ValueError('Old native code revision is not compatible')
    old_chunks=read_json(old_graph/'index/kv_store_text_chunks.json')
    expected=await extraction_requests(chunks,config)
    by_span={}
    for cid,chunk in old_chunks.items():
        for source in chunk['source_mappings']:
            by_span[(source['corpus_index'],source['char_start'],source['char_end'],text_sha(chunk['content']))]=cid
    native_files=('hypergraphrag/operate.py','hypergraphrag/prompt.py','hypergraphrag/utils.py')
    native_dependencies={name:sha(REPO/name) for name in native_files}
    env_hashes=plan['environment_reference_sha256']
    if any(sha(path)!=value for path,value in env_hashes.items()):
        raise ValueError('Old embedding lock/model configuration dependency changed')
    if sha(REPO/'temporal583_runtime/embedding.py')!=plan['source_sha256']['temporal583_runtime/embedding.py']:
        raise ValueError('Embedding stage implementation differs from archived build')
    spec=read_json(SPEC/'baseline_config.json')['model_roles']['embedding']
    model=WORKSPACE/'models/bge-m3'/spec['revision']
    if (sha(model/'pytorch_model.bin')!=spec['pytorch_model_bin_sha256']
        or sha(model/'1_Pooling/config.json')!=spec['pooling_config_sha256']):
        raise ValueError('Actual BGE weight/pooling files differ from V3')
    rows=[];seeds={};vectors={}
    for cid,chunk in chunks.items():
        source=chunk['source_mappings'][0]
        old_id=by_span.get((source['corpus_index'],source['char_start'],source['char_end'],text_sha(chunk['content'])))
        row={'window_id':cid,'body_sha256':text_sha(chunk['content']),'old_chunk_id':old_id,
             'vector_reuse':False,'extraction_reuse':False}
        if old_id is None:
            row['reason']='No exact article/span/verbatim-body match in609 index'
            rows.append(row);continue
        row['vector_reuse']=True;vectors[cid]=old_id
        state=read_json(old_graph/'chunk_states'/f'{old_id}.json')
        candidates=[e for e in state['request_records'] if e['stage']=='build_extraction' and e['status']=='OK']
        for event in candidates:
            path=Path(event['reference']).resolve()
            # Resolve only declared archived source paths, not an arbitrary glob.
            if not path.is_relative_to(bundle):
                original=Path(read_json(bundle/'bundle.json')['source_run'])
                path=base/path.relative_to(original)
            record=read_json(path)
            if record.get('endpoint')!=config.build_url:
                row['reason']='Extraction endpoint changed';continue
            try:
                verify_receipt(record,expected[cid])
                dependency=path.parent.parent/'dependencies'/f'{record["dependency_hash"]}.json'
                dep=read_json(dependency)
                if digest(dep)!=record['dependency_hash'] or any(dep['source_sha256'].get(n)!=v for n,v in native_dependencies.items()):
                    raise ValueError('Native extraction/parser/template dependencies differ')
                if not await accepted_extraction(record['content'],cid):
                    raise ValueError('Cached extraction has no native entity+hyperedge pair')
            except (ValueError,KeyError) as error:
                row['reason']=str(error);continue
            copied=directory/'extraction_receipts'/f'{cid}.json'
            copied.parent.mkdir(exist_ok=True);copied.write_bytes(path.read_bytes())
            seeds[cid]={'receipt':str(copied.resolve()),'sha256':sha(copied),
                'original_receipt':str(path),'original_receipt_sha256':sha(path),
                'dependency_file':str(dependency),'dependency_sha256':sha(dependency),
                'request_sha256':digest(expected[cid]),'old_chunk_id':old_id,
                'original_dispatch_count':record['dispatch_count'],'original_usage':record.get('usage'),
                'original_cost':record.get('cost'),'original_latency_seconds':record.get('latency_seconds')}
            row.update(extraction_reuse=True,reason='Exact body/span, Flash wire body, parser/template and successful response verified')
            break
        rows.append(row)
    receipt={'schema':'HGR_V3_INDEPENDENT_CACHE_AUDIT','status':'PASS_AUDIT','profile':PROFILE,
        'created_at_utc':now(),'old_graph':str(old_graph),'old_graph_manifest_sha256':sha(old_graph/'build_manifest.json'),
        'old_index_sha256':old_manifest['index_sha256'],'native_dependencies':native_dependencies,
        'embedding_dependencies':env_hashes,'windows':len(chunks),'exact_body_span_matches':len(vectors),
        'accepted_extractions':len(seeds),'accepted_raw_vectors':len(vectors),
        'new_extractions_required':len(chunks)-len(seeds),'new_raw_vectors_required':len(chunks)-len(vectors),
        'metadata_wrapper':'Native extraction/embedding consumes body only; metadata is a separately verified provenance mapping',
        'source_id_projection':'Old native content IDs are explicitly mapped to fixed V3 window IDs during reparsing',
        'reused_global_graphs':0,'reused_global_entity_descriptions':0,'reused_global_entity_or_hyperedge_vectors':0,
        'reused_summary_requests':0,'scope_manifest_sha256':sha(SPEC/'scope_manifest.json'),
        'seeds':seeds,'vectors':vectors,'per_window':rows,'new_model_requests_in_audit':0}
    save_json(directory/'cache_audit.json',receipt)
    return receipt


class BuildLLM:
    """Single-send BUILD with audited Flash seeds, no retries or GPT fallback."""
    def __init__(self,run_dir,config,cache,*,transport=None,interval=3):
        self.callback=make_llm_func(run_dir,config=config,transport=transport)
        self.config=config;self.cache=cache;self.interval=interval
        self.lock=asyncio.Lock();self.next_at=0.;self.records=[];self.peak_concurrency=0
        self.auth_stopped=False

    async def __call__(self,prompt,system_prompt=None,history_messages=None,*,request_stage=None,object_id=None,evidence=None,**kwargs):
        if request_stage not in {'build_extraction','build_summary'}:
            raise ValueError('V3 BUILD forbids online/gleaning/Gold requests')
        messages,_=prepare_messages(prompt,system_prompt,history_messages,request_stage=request_stage,evidence=evidence,**kwargs)
        body=wire_body(self.config,request_stage,messages)
        seed=self.cache['seeds'].get(object_id) if request_stage=='build_extraction' else None
        if seed:
            if sha(seed['receipt'])!=seed['sha256'] or digest(body)!=seed['request_sha256']:
                raise ValueError('Audited extraction cache changed')
            record=read_json(seed['receipt']);verify_receipt(record,body)
            event={k:record.get(k) for k in ('stage','status','dispatch_count','usage','cost','latency_seconds','finish_reason','request_hash')}
            event.update(object_id=object_id,original_object_id=record['object_id'],cache_reuse=True,
                reference=seed['receipt'],cache_scope='Audited independent609 window projected to305 V3')
            self.records.append(event)
            return record['content']
        async with self.lock:
            if self.auth_stopped:
                raise StageError('AUTH_STOPPED','No further V3 requests after401/403')
            delay=self.next_at-time.monotonic()
            if delay>0:
                await asyncio.sleep(delay)
            self.next_at=time.monotonic()+self.interval
            before=len(self.callback.router.records)
            try:
                result=await self.callback(prompt,system_prompt,history_messages,request_stage=request_stage,
                    object_id=object_id,evidence=evidence,**kwargs)
                return result
            finally:
                events=self.callback.router.records[before:];self.records.extend(events)
                for event in events:
                    if event.get('http_status') in {401,403}:
                        self.auth_stopped=True
                    if not event['cache_reuse'] and event.get('dispatch_count'):
                        self.peak_concurrency=1
                    if event.get('http_status')==429:
                        self.next_at=max(self.next_at,time.monotonic()+60)

    def close(self):
        self.callback.router.close()
