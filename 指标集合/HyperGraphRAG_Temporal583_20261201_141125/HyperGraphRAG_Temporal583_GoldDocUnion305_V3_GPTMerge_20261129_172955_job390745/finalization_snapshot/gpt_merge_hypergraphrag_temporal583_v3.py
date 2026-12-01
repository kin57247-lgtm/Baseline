#!/usr/bin/env python3
"""Use one explicit GPT extraction exception and merge it into the frozen V3 graph."""
import argparse
import asyncio
from collections import Counter
from dataclasses import asdict
import fcntl
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time

REPO=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(REPO))
from temporal583_runtime.build import STORE_FILES,code_hashes,now,sha,verify_in_subprocess,verify_index,write_jsonl
from temporal583_runtime.config import SOURCE_COMMIT,WORKSPACE
from temporal583_runtime.factory import create_rag
from temporal583_runtime.graph_bundle import read_json,save_json,publish_version,verify_version
from temporal583_runtime.gpt_recovery import gpt_config
from temporal583_runtime.llm import LLMConfig,StageError,digest,make_llm_func,prepare_messages,wire_body
from temporal583_runtime.online_protocol import protocol_module
from temporal583_runtime.recovery import accepted_extraction
from temporal583_runtime.v3_cache import verify_receipt
from temporal583_runtime.v3_inputs import (PROFILE,SPEC,export_chunks,load_windows,verify_export)

spec=importlib.util.spec_from_file_location('hgr_v3_gpt_merge_tunnel',REPO/'scripts/build_hypergraphrag_temporal583.py')
tunnel=importlib.util.module_from_spec(spec);spec.loader.exec_module(tunnel)




def split_request(record):
    messages=record['request']['messages']
    if not messages or messages[-1]['role']!='user':
        raise ValueError('Unsupported frozen native extraction message layout')
    history=list(messages[:-1]);system=None
    if history and history[0]['role']=='system':system=history.pop(0)['content']
    return messages[-1]['content'],system,history


def replay_native_messages(record):
    prompt,system,history=split_request(record)
    messages,_=prepare_messages(prompt,system,history,request_stage='build_extraction')
    return prompt,system,history,messages


def sha256_text(value):
    return hashlib.sha256(value.encode()).hexdigest()






def verify_original_exception(source,manual_ledger):
    source=Path(source);ledger=Path(manual_ledger)
    data=read_json(ledger)
    if data.get('source_run')!=str(source.resolve()) or data.get('status')!='PARTIAL_RECOVERY':
        raise ValueError('The approved one-time Flash recovery ledger is not complete')
    if set(data['attempts'])!={'chunk-00247','chunk-00757'}:
        raise ValueError('Flash recovery ledger has a different target set')
    flash_records={}
    for cid in data['attempts']:
        item=data['attempts'][cid]
        receipt=Path(item['receipt']).resolve()
        if sha(receipt)!=item['receipt_sha256']:raise ValueError('Flash retry receipt changed')
        record=read_json(receipt)
        if record.get('object_id')!=cid or record.get('stage')!='build_extraction' or record.get('dispatch_count')!=1:
            raise ValueError('Flash retry receipt identity/count mismatch')
        original_info=data['original_failure_receipts'][cid]
        original_path=Path(original_info['path']).resolve()
        if sha(original_path)!=original_info['sha256']:raise ValueError('Original refused receipt changed')
        original=read_json(original_path)
        if original.get('request')!=record.get('request'):
            raise ValueError('Flash retry changed the original request')
        if cid=='chunk-00247':
            if record.get('status')!='PROVIDER_ERROR' or str((record.get('response') or {}).get('error',{}).get('code'))!='1301':
                raise ValueError('Expected the recorded unresolved1301 refusal')
        elif record.get('status')!='OK' or not valid_success_receipt(record):
            raise ValueError('The Flash recovery for chunk-00757 is not successful')
        flash_records[cid]={'path':str(receipt),'sha256':sha(receipt),'record':record,
            'original_path':str(original_path),'original_sha256':sha(original_path)}
    if data.get('automatic_retries')!=0 or data.get('prompt_changes') is not False:
        raise ValueError('Manual Flash recovery exceeded its authorized policy')
    return data,flash_records


def valid_success_receipt(record):
    return bool(record.get('content') and record.get('response_sha256')
        and sha256_text(record['raw_response'])==record['response_sha256'])


async def gpt_exception_request(run,original,original_request,gpt,*,transport=None):
    content,system,history,messages=replay_native_messages(original)
    if messages!=original_request['messages']:
        raise ValueError('Native HyperGraphRAG prompt messages changed before the GPT exception')
    body=wire_body(gpt,'build_extraction',messages)
    if (body.get('model')!=gpt.build_model or body.get('max_completion_tokens')!=65536
        or 'thinking' in body or 'max_tokens' in body or 'temperature' in body or 'top_p' in body
        or body.get('reasoning_effort')!='low' or body.get('stream') is not False or body.get('n')!=1):
        raise ValueError('GPT exception request fields do not match the shared online wire contract')
    callback=make_llm_func(run,config=gpt,transport=transport)
    try:
        result=await callback(content,system,history,request_stage='build_extraction',object_id='chunk-00247')
        record=read_json(callback.router.records[-1]['reference'])
        if record.get('request')!=body:raise ValueError('GPT provider receipt is not the authorized exception request')
        if not await accepted_extraction(result,'chunk-00247'):
            raise StageError('EMPTY_EXTRACTION','GPT result did not pass the pinned native entity/hyperedge parser',
                reference=callback.router.records[-1]['reference'])
        verify_receipt(record,body)
        return result,record,callback.router.records[-1],callback
    except BaseException:
        callback.router.close()
        raise


async def integrate(run,source,manual_ledger,flash_records,gpt_content,gpt_record,gpt_event,flash_config,*,transport=None):
    from hypergraphrag.operate import extract_entities
    from hypergraphrag.prompt import GRAPH_FIELD_SEP
    source=Path(source).resolve();run=Path(run).resolve()
    values=load_windows();documents,metadata,full,chunks,occurrences=values
    selected={cid:chunks[cid] for cid in ('chunk-00247','chunk-00757')}
    flash_content=flash_records['chunk-00757']['record']['content']
    cached={'chunk-00247':gpt_content,'chunk-00757':flash_content}
    if set(selected)!=set(cached) or len(selected)!=2:
        raise ValueError('Exactly the two missing V3 windows must be merged')
    for cid,content in cached.items():
        if not await accepted_extraction(content,cid):
            raise ValueError('Recovered raw output is not accepted by the native parser: '+cid)
    # Rebuild in a copied version directory. The first 379-window graph and
    # its 381 original-window vectors remain untouched.
    flash=make_llm_func(run,config=flash_config,transport=transport)
    selection_log=[]
    async def routed(prompt,system_prompt=None,history_messages=None,*,request_stage=None,object_id=None,**kwargs):
        if request_stage=='build_extraction':
            if object_id not in cached:raise ValueError('Unexpected V3 extraction id during merge')
            selection_log.append({'stage':request_stage,'object_id':object_id,'status':'REUSED_RAW_RECEIPT',
                'model':('gpt-5.6-terra' if object_id=='chunk-00247' else 'glm-5.3-flash'),
                'receipt_sha256':(sha(gpt_event['reference']) if object_id=='chunk-00247'
                    else flash_records[object_id]['sha256'])})
            return cached[object_id]
        if request_stage=='build_summary':
            return await flash(prompt,system_prompt,history_messages,request_stage=request_stage,
                object_id=object_id,**kwargs)
        raise ValueError('Only the two authorized extractions and native BUILD summaries are allowed')
    # Native request routing stays serialized. summaries use Flash; only the
    # refused window uses the explicitly authorized GPT exception receipt.
    rag=create_rag(run/'index',llm_model_func=routed,llm_role_routing=True,
        addon_params={'build_observer':None,'continue_on_extraction_error':False})
    observed={}
    async def observer(cid,result,error):
        if error:raise error
        nodes,edges=result
        observed[cid]={'status':'OK' if nodes and edges else 'EMPTY_EXTRACTION',
            'entity_count':len(nodes),'hyperedge_count':len(edges)}
    rag.addon_params['build_observer']=observer
    rag.addon_params['continue_on_extraction_error']=False
    begin=time.perf_counter()
    try:
        graph=await extract_entities(selected,rag.chunk_entity_relation_graph,rag.entities_vdb,
            rag.hyperedges_vdb,asdict(rag))
        if graph is None or set(observed)!=set(selected) or any(v['status']!='OK' for v in observed.values()):
            raise ValueError('Both failed windows did not merge into the native graph')
        rag.chunk_entity_relation_graph=graph
        await rag.full_docs.upsert(full)
        await rag.text_chunks.upsert(chunks)
        await rag._insert_done()
    finally:
        flash.router.close()
    expected_ids=set(chunks)
    for _,data in graph._graph.nodes(data=True):
        if not set(data.get('source_id','').split(GRAPH_FIELD_SEP))<=expected_ids:
            raise ValueError('Reintegrated native node points outside the V3 window set')
    for _,_,data in graph._graph.edges(data=True):
        if not set(data.get('source_id','').split(GRAPH_FIELD_SEP))<=expected_ids:
            raise ValueError('Reintegrated native edge points outside the V3 window set')
    represented=set()
    for _,data in graph._graph.nodes(data=True):
        represented.update(x for x in data.get('source_id','').split(GRAPH_FIELD_SEP) if x)
    if not expected_ids<=represented:
        raise ValueError('Final native graph does not represent every fixed window')
    counts={name:len(getattr(rag,name+'_vdb').client_storage['data']) for name in ('entities','hyperedges','chunks')}
    if counts['chunks']!=381 or not all(counts.values()):raise ValueError('Final index/vector count mismatch')
    expected={'full_docs':305,'chunks':381,'graph_nodes':graph._graph.number_of_nodes(),
        'graph_edges':graph._graph.number_of_edges(),'vector_counts':counts,'probe_text':documents[0]['body'][:300]}
    save_json(run/'index/storage_expected.json',expected)
    export_chunks(read_json(run/'index/kv_store_text_chunks.json'),run/'index_source_windows.jsonl')
    index_scope=verify_export(run/'index_source_windows.jsonl',run/'scope_index_receipt.json')
    ids=Counter(state.get('status') for state in observed.values())
    if ids['OK']!=2:raise ValueError('Final integration did not complete exactly two cached extraction results')
    for cid in ('chunk-00247','chunk-00757'):
        state_path=run/'chunk_states'/f'{cid}.json';old_state=read_json(state_path)
        model='gpt-5.6-terra' if cid=='chunk-00247' else 'glm-5.3-flash'
        evidence=(str(gpt_event['reference']) if cid=='chunk-00247' else flash_records[cid]['path'])
        old_state.update(status='OK',base_status='PROVIDER_ERROR',model=model,
            model_exception=cid=='chunk-00247',entity_count=observed[cid]['entity_count'],
            hyperedge_count=observed[cid]['hyperedge_count'],
            request_records=list(old_state.get('request_records') or [])+[{
                'stage':'build_extraction','object_id':cid,'status':'OK',
                'dispatch_count':1,'model':model,'reference':evidence,
                'receipt_sha256':sha(evidence),'cache_reuse':False,
                'model_exception':cid=='chunk-00247'}],
            updated_at_utc=now())
        save_json(state_path,old_state)
    old=read_json(source/'build_manifest.json')
    final={**old,'status':'COMPLETE','profile':PROFILE,'successful_chunks':381,'unique_chunks':381,
        'completed_at_utc':now(),
        'source_chunk_occurrences':381,'missing_chunks':{},'chunk_status_counts':{'OK':381},
        'entities':counts['entities'],'hyperedges':counts['hyperedges'],'graph_edges':expected['graph_edges'],
        'vector_counts':counts,'index_sha256':{name:sha(run/'index'/name) for name in (*STORE_FILES,'storage_expected.json')},
        'source_mapping_sha256':sha(run/'inputs/source_chunks.jsonl'),
        'scope_manifest_sha256':sha(SPEC/'scope_manifest.json'),
        'scope_receipts':{'build':sha(run/'scope_build_receipt.json'),'index':sha(run/'scope_index_receipt.json')},
        'mixed_extraction_models':True,'extraction_model_counts':{'glm-5.3-flash':380,'gpt-5.6-terra':1},
        'mixed_extraction_model_chunks':{'glm-5.3-flash':sorted(set(chunks)-{'chunk-00247'}),
            'gpt-5.6-terra':['chunk-00247']},
        'manual_flash_recovered_chunks':['chunk-00757'],
        'reproduction_variant':'Temporal583-GoldDocUnion305-v3; one user-authorized GPT-5.6-terra extraction exception for chunk-00247 after GLM provider HTTP400/1301; the native original prompt and parser were retained',
        'graph_merge_method':'Copied the379-window V3 graph/index, then incrementally inserted the successful original Flash chunk-00757 manual receipt and one GPT exception chunk-00247. Native entity/edge weight aggregation and affected entity summary/vector upserts run once; no 609 global graph imported.',
        'manual_recovery_ledger_sha256':sha(manual_ledger),
        'model_receipts':{'gpt_exception':str(gpt_event['reference']),'gpt_receipt_sha256':sha(gpt_event['reference']),
            'flash_manual_retry':flash_records['chunk-00757']['path'],
            'flash_manual_retry_sha256':flash_records['chunk-00757']['sha256']},
        'integration_counts':observed,'integration_wall_seconds':time.perf_counter()-begin,
        'build_scope_status':'PASS','index_scope_status':index_scope['status'],
        'automatic_retries':0,'GPT_fallback':False,'Gold_read':False,'online_questions_read':False,
        'storage_reload':{'status':'PENDING_NEW_PROCESS_VERIFICATION'}}
    save_json(run/'build_manifest.json',final)
    save_json(run/'build_status.json',final)
    save_json(run/'model_exception.json',{'status':'EXPLICIT_USER_AUTHORIZED_MIXED_EXTRACTION',
        'reason':'GLM provider returned HTTP400 code1301 for chunk-00247 and its single exact Flash retry was also refused',
        'GPT_model':'gpt-5.6-terra','GPT_endpoint':gpt_record['endpoint'],
        'chunk_id':'chunk-00247','prompt_sha256':digest(gpt_record['request']['messages']),
        'original_native_GLM_request_sha256':sha(source/'runtime/llm/requests'/
            Path(read_json(manual_ledger)['original_failure_receipts']['chunk-00247']['path']).name),
        'raw_GPT_receipt_sha256':sha(gpt_event['reference']),'prompt_or_native_parser_modified':False,
        'GPT_attempts':1,'automatic_retries':0,'other_380_chunks':'glm-5.3-flash'})
    summary_records=[x for x in flash.router.records if x['stage']=='build_summary']
    manual_flash_events=[{'stage':'build_extraction','object_id':cid,'model':'glm-5.3-flash',
        'status':item['record'].get('status'),'dispatch_count':item['record'].get('dispatch_count'),
        'usage':item['record'].get('usage'),'cost':item['record'].get('cost'),
        'latency_seconds':item['record'].get('latency_seconds'),'reference':item['path'],
        'original_failed_receipt':item['original_path'],'cache_reuse':False}
        for cid,item in flash_records.items()]
    first_accounting=read_json(source/'build_request_accounting.json')
    save_json(run/'integrated_build_request_accounting.json',{
        'first_379_window_build':first_accounting['new_build'],
        'historical_extraction_cache_reuse':first_accounting['reused_independent_extractions'],
        'manual_flash_retries':[{'chunk_id':e['object_id'],'status':e['status'],'dispatch_count':e['dispatch_count'],
            'usage':e['usage'],'receipt':e['reference']} for e in manual_flash_events],
        'gpt_exception':{'logical_window_positions':1,'actual_sends':gpt_record['dispatch_count'],
            'status':gpt_record['status'],'usage':gpt_record.get('usage'),'cost':gpt_record.get('cost'),
            'latency_seconds':gpt_record.get('latency_seconds'),'receipt':str(gpt_event['reference'])},
        'new_flash_summary_requests':{'logical_request_positions':len(summary_records),
            'actual_sends':sum(x.get('dispatch_count',0) for x in summary_records),
            'statuses':dict(Counter(x['status'] for x in summary_records)),
            'usage':{'prompt_tokens':sum((x.get('usage') or {}).get('prompt_tokens',0) for x in summary_records),
                'completion_tokens':sum((x.get('usage') or {}).get('completion_tokens',0) for x in summary_records)},
            'receipts':[x['reference'] for x in summary_records]},
        'observed_peak_concurrency':1,'automatic_retries':0,
        'all_extraction_models':{'glm-5.3-flash':380,'gpt-5.6-terra':1},
        'costs':'Provider cost field only; absent price remains NA'})
    # Keep source references and request receipts in the exported graph version.
    final['build_plan_sha256']=sha(run/'build_plan.json')
    final['source_build_manifest_sha256']=sha(source/'build_manifest.json')
    save_json(run/'build_manifest.json',final)
    return final,observed


async def run(source,run,*,transport=None):
    source=Path(source).resolve();run=Path(run).resolve()
    source_manifest=verify_version(source);source_status=read_json(source/'job_result.json')
    if source_status['status']!='INCOMPLETE' or source_manifest['successful_chunks']!=379:
        raise ValueError('Expected the verified379/381 V3 source graph')
    manual_root=source.parent
    ledgers=[]
    for folder in sorted(manual_root.glob('HyperGraphRAG_Temporal583_GoldDocUnion305_V3_ManualRecovery_*')):
        path=folder/'manual_recovery_ledger.json'
        if path.is_file():
            record=read_json(path)
            if record.get('source_run')==str(source):ledgers.append((path,record))
    successful=[(p,d) for p,d in ledgers if d.get('status')=='PARTIAL_RECOVERY'
        and d.get('attempts',{}).get('chunk-00757',{}).get('status')=='OK']
    if len(successful)!=1:raise ValueError('Expected exactly one successful one-time Flash receipt for chunk-00757')
    manual_path,manual_ledger=successful[0]
    _,flash_records=verify_original_exception(source,manual_path)
    if flash_records['chunk-00247']['record']['status']!='PROVIDER_ERROR':
        raise ValueError('Chunk00247 is not the unresolved provider refusal')
    for name in ('index','inputs','chunk_states','source_snapshot','requirements','cache_audit','runtime/llm'):
        shutil.copytree(source/name,run/name,dirs_exist_ok=True)
    for name in ('build_plan.json','resolved_config.json','build_source_windows.jsonl','scope_build_receipt.json',
                 'index_source_windows.jsonl','scope_index_receipt.json','raw_vector_reuse_receipt.json',
                 'build_request_accounting.json','build_timings.json','build_manifest.json','job_result.json'):
        shutil.copy2(source/name,run/name)
    for folder in sorted(manual_root.glob('HyperGraphRAG_Temporal583_GoldDocUnion305_V3_ManualRecovery_*')):
        path=folder/'manual_recovery_ledger.json'
        if not path.is_file():continue
        record=read_json(path)
        if record.get('source_run')!=str(source):continue
        for receipt in sorted((folder/'runtime/llm/requests').glob('*.json')):
            target=run/'runtime/llm/manual_recovery'/folder.name/receipt.name
            target.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(receipt,target)
        target=run/'runtime/llm/manual_recovery'/folder.name/'manual_recovery_ledger.json'
        target.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(path,target)
    config=LLMConfig.from_environment(WORKSPACE/'api.env',file_only=True);config.require_role('build')
    gpt=gpt_config(WORKSPACE/'api.env')
    if gpt.build_model!='gpt-5.6-terra':raise ValueError('Approved exception model must be GPT-5.6-terra')
    for prior in sorted(source.parent.glob('HyperGraphRAG_Temporal583_GoldDocUnion305_V3_GPTMerge_*')):
        if prior.resolve()==run.resolve():
            continue
        for path in (prior/'runtime/llm/requests').glob('*.json'):
            receipt=read_json(path)
            if (receipt.get('stage')=='build_extraction' and receipt.get('object_id')=='chunk-00247'
                and str(receipt.get('request',{}).get('model','')).lower().startswith('gpt-')
                and (receipt.get('dispatch_count') or 0)>0):
                raise ValueError('The single authorized GPT exception request was already dispatched; refusing another GPT call')
    failed=read_json(source/'runtime/llm/requests'/
        Path(manual_ledger['original_failure_receipts']['chunk-00247']['path']).name)
    content,system,history,messages=replay_native_messages(failed)
    from temporal583_runtime.v3_cache import extraction_requests
    captured=await extraction_requests(load_windows()[3],config)
    if captured['chunk-00247']['messages']!=messages:
        raise ValueError('GPT exception must preserve the exact original native prompt messages')
    gpt_body=wire_body(gpt,'build_extraction',messages)
    if gpt_body['model']!='gpt-5.6-terra' or 'thinking' in gpt_body or 'max_tokens' in gpt_body:
        raise ValueError('GPT exception wire contract mismatch')
    save_json(run/'model_exception_plan.json',{'profile':PROFILE,'authorized_by_user':True,
        'authorization_scope':'One GPT extraction for remaining chunk-00247, then merge into the existing379-window graph',
        'chunk_id':'chunk-00247','model':gpt.build_model,'endpoint':gpt.build_url,
        'native_prompt_messages_sha256':digest(messages),'wire_body_sha256':digest(gpt_body),
        'provider_refusal_receipt_sha256':sha(manual_ledger['original_failure_receipts']['chunk-00247']['path']),
        'manual_flash_retry_receipt_sha256':flash_records['chunk-00247']['sha256'],
        'prompt_changed':False,'automatic_retries':0})
    merge_sources=run/'source_snapshot/v3_gpt_merge';merge_sources.mkdir(parents=True,exist_ok=True)
    for source_file in (Path(__file__).resolve(),Path(__file__).resolve().with_name('run_hypergraphrag_temporal583_v3_gpt_merge.sbatch'),
                        SPEC/'baseline_config.json',SPEC/'scope_manifest.json',SPEC/'scope_guard.py'):
        if source_file.is_file():shutil.copy2(source_file,merge_sources/source_file.name)
    for relative in code_hashes():
        current=REPO/relative
        target=merge_sources/'runtime'/relative
        target.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(current,target)
    save_json(run/'resolved_config_v3_final.json',{'profile':PROFILE,'source_commit':SOURCE_COMMIT,
        'baseline_config_sha256':sha(SPEC/'baseline_config.json'),'scope_manifest_sha256':sha(SPEC/'scope_manifest.json'),
        'scope_guard_sha256':sha(SPEC/'scope_guard.py'),'source_code_sha256':code_hashes(),
        'merge_entry_sha256':sha(Path(__file__).resolve()),'native_prompt_sha256':sha(REPO/'hypergraphrag/prompt.py'),
        'models':{'381_fixed_windows':'BAAI/bge-m3@5617a9f61b028005a4858fdac845db406aefb181',
            'extraction':'glm-5.3-flash for380 windows; one explicit gpt-5.6-terra exception for chunk-00247',
            'incremental_summary':'glm-5.3-flash'},
        'parameters':{'mode':'hybrid','top_k':60,'cosine_threshold':0.2,'gleaning':0,
            'entity_summary_tokens':500,'native_context_category_tokens':4000,
            'embedding_batch_size':4,'vector_reuse':'381 exact fixed-window BGE vectors from V3 first pass'},
        'gpt_exception':{'model':gpt.build_model,'endpoint':gpt.build_url,
            'wire_fields':'max_completion_tokens=65536, reasoning_effort=low, n=1, stream=false; omit temperature/top_p/thinking/max_tokens',
            'prompt_changes':False,'attempt_limit':1,'old_609_global_graph_reused':False},
        'flash_summary_config':config.public(),'gpt_exception_config':gpt.public(),
        'original_partial_build_manifest_sha256':sha(source/'build_manifest.json'),
        'first_pass_code_snapshot_sha256':read_json(source/'build_plan.json')['source_sha256']})
    started=time.perf_counter()
    response=None;record=None;event=None;callback=None
    try:
        response,record,event,callback=await gpt_exception_request(run,failed,gpt_body,gpt,transport=transport)
    finally:
        if callback is not None:callback.router.close()
    receipt_path=Path(event['reference'])
    copied=run/'runtime/llm/gpt_exception/chunk-00247.json';copied.parent.mkdir(parents=True,exist_ok=True)
    shutil.copy2(receipt_path,copied)
    # the final merge references the preserved copy inside the graph artifact.
    event={**event,'reference':str(copied.resolve())}
    flash_receipt=Path(manual_ledger['attempts']['chunk-00757']['receipt']).resolve()
    local_flash=run/'runtime/llm/manual_recovery'/Path(manual_ledger['original_failure_receipts']['chunk-00757']['path']).resolve().parents[3].name/flash_receipt.name
    if not local_flash.is_file():
        candidates=list((run/'runtime/llm/manual_recovery').glob('*/'+flash_receipt.name))
        if len(candidates)!=1:raise ValueError('Copied one-time Flash retry receipt is missing/ambiguous')
        local_flash=candidates[0]
    flash_records['chunk-00757']={**flash_records['chunk-00757'],'path':str(local_flash.resolve())}
    result,observed=await integrate(run,source,manual_path,flash_records,response,record,event,config,transport=transport)
    import gc,torch
    from temporal583_runtime import embedding
    embedding._ENCODER=None;embedding._DEVICE=None;gc.collect();torch.cuda.empty_cache()
    reload=verify_in_subprocess(run,Path(__file__).resolve())
    if reload['status']!='PASS_RELOAD':raise ValueError('Final mixed-model V3 graph failed GPU reload')
    result['storage_reload']={'status':reload['status'],'new_process':True,'sha256':sha(run/'storage_reload.json')}
    save_json(run/'build_manifest.json',result);save_json(run/'build_status.json',result)
    verify_version(run)
    from temporal583_runtime.v3_build import BUNDLE
    bundle=BUNDLE.resolve();version=bundle/'versions'/run.name;version.parent.mkdir(parents=True,exist_ok=True)
    if version.exists():raise ValueError('V3 shared version already exists; inspect before republishing')
    total={'status':'COMPLETE','profile':PROFILE,'source_partial_run':str(source),
        'manual_flash_recovery_ledger':str(manual_path),'final_graph_directory':str(version),
        'shared_bundle':str(bundle),'final_windows':381,'successful_windows':381,
        'build_scope':'PASS','index_scope':'PASS','new_process_GPU_reload':'PASS_RELOAD',
        'extraction_model_counts':{'glm-5.3-flash':380,'gpt-5.6-terra':1},
        'gpt_exception_receipt':str(copied),'gpt_exception_receipt_sha256':sha(copied),
        'flash_recovered_chunk':'chunk-00757','gpt_recovered_chunk':'chunk-00247',
        'graph_merge':'Incrementally merged two recovered native extractions into a copied379-window graph; original partial graph unchanged',
        'automatic_retries':0,'GPT_fallback':False,'qa_run':False,
        'driver_wall_seconds':time.perf_counter()-started,'published_at_utc':now()}
    save_json(run/'final_result.json',total)
    shutil.copytree(run,version,ignore=shutil.ignore_patterns('.gpt-merge.lock'))
    verify_version(version)
    publish_version(bundle,version)
    save_json(bundle/'bundle.json',{'schema':'HGR_SHARED_V3_GRAPH','profile':PROFILE,
        'source_run':str(run),'version':str(version.relative_to(bundle)),'status':'COMPLETE',
        'documents':305,'windows':381,'build_scope':'PASS','index_scope':'PASS',
        'new_process_GPU_reload':'PASS_RELOAD','mixed_extraction_models':True,
        'extraction_model_counts':{'glm-5.3-flash':380,'gpt-5.6-terra':1},
        'published_at_utc':now()})
    return total




async def finalize_existing(source,run):
    """Finish audits/publication from the already successful GPT response; no API calls."""
    source=Path(source).resolve();run=Path(run).resolve()
    if not (run/'model_exception_plan.json').is_file():
        raise ValueError('GPT exception plan is missing')
    manifest=read_json(run/'build_manifest.json')
    if (manifest.get('status')!='COMPLETE' or manifest.get('successful_chunks')!=381
        or manifest.get('missing_chunks') or manifest.get('extraction_model_counts')!={'glm-5.3-flash':380,'gpt-5.6-terra':1}):
        raise ValueError('Merged graph manifest is not a complete 380/1 mixed-model381-window V3 graph')
    gpt_receipts=[]
    for path in (run/'runtime/llm/requests').glob('*.json'):
        record=read_json(path)
        if record.get('stage')=='build_extraction' and record.get('object_id')=='chunk-00247' and record.get('request',{}).get('model')=='gpt-5.6-terra':
            gpt_receipts.append((path,record))
    if len(gpt_receipts)!=1:raise ValueError('Expected exactly one GPT exception receipt')
    gpt_path,gpt_record=gpt_receipts[0]
    if gpt_record.get('status')!='OK' or gpt_record.get('dispatch_count')!=1:
        raise ValueError('GPT exception did not succeed in exactly one dispatch')
    if sha256_text(gpt_record['raw_response'])!=gpt_record.get('response_sha256'):
        raise ValueError('GPT raw response hash mismatch')
    if not await accepted_extraction(gpt_record['content'],'chunk-00247'):
        raise ValueError('GPT output fails the pinned native parser')
    preserved=run/'runtime/llm/gpt_exception/chunk-00247.json'
    if not preserved.is_file() or sha(preserved)!=sha(gpt_path):
        raise ValueError('Copied GPT receipt does not match the sent receipt')
    source_manifest=verify_version(source)
    if read_json(source/'job_result.json').get('status')!='INCOMPLETE' or source_manifest['successful_chunks']!=379:
        raise ValueError('Original partial V3 source is not the verified379-window graph')
    ledgers=[p for p in (run/'runtime/llm/manual_recovery').glob('*/manual_recovery_ledger.json')
        if read_json(p).get('source_run')==str(source) and read_json(p).get('status')=='PARTIAL_RECOVERY']
    if len(ledgers)!=1:raise ValueError('Copied one-time Flash recovery ledger is missing/ambiguous')
    ledger_path=ledgers[0];ledger=read_json(ledger_path)
    if (ledger.get('attempts',{}).get('chunk-00757',{}).get('status')!='OK'
        or ledger.get('attempts',{}).get('chunk-00247',{}).get('status')!='PROVIDER_ERROR'):
        raise ValueError('One-time Flash recovery outcomes differ from the authorized ledger')
    original=Path(ledger['original_failure_receipts']['chunk-00247']['path']).resolve()
    if sha(original)!=ledger['original_failure_receipts']['chunk-00247']['sha256']:
        raise ValueError('Original provider refusal receipt changed')
    original_record=read_json(original)
    _,_,_,messages=replay_native_messages(original_record)
    plan=read_json(run/'model_exception_plan.json')
    gpt=gpt_config(WORKSPACE/'api.env')
    if messages!=gpt_record['request']['messages'] or digest(messages)!=plan['native_prompt_messages_sha256']:
        raise ValueError('GPT did not use the exact native HyperGraphRAG prompt')
    if wire_body(gpt,'build_extraction',messages)!=gpt_record['request']:
        raise ValueError('GPT request does not match the frozen approved wire config')
    model_exception={'status':'EXPLICIT_USER_AUTHORIZED_MIXED_EXTRACTION',
        'reason':'GLM returned HTTP400/code1301 for chunk-00247 and its one identical-prompt retry was refused',
        'chunk_id':'chunk-00247','model':'gpt-5.6-terra','endpoint':gpt_record['endpoint'],
        'native_prompt_messages_sha256':digest(messages),'prompt_changed':False,'native_parser_changed':False,
        'gpt_attempts':1,'gpt_receipt':str(gpt_path),'gpt_receipt_sha256':sha(gpt_path),
        'original_glm_refusal_receipt':str(original),'original_glm_refusal_receipt_sha256':sha(original),
        'manual_flash_retry_receipt':ledger['attempts']['chunk-00247']['receipt'],
        'automatic_retries':0}
    save_json(run/'model_exception.json',model_exception)
    export_build=verify_export(run/'build_source_windows.jsonl',run/'scope_build_receipt.json')
    export_index=verify_export(run/'index_source_windows.jsonl',run/'scope_index_receipt.json')
    if (export_build['windows'],export_build['documents'])!=(381,305) or (export_index['windows'],export_index['documents'])!=(381,305):
        raise ValueError('Final build/index window inventories do not match V3')
    states={json.loads(p.read_text())['chunk_id']:json.loads(p.read_text())
        for p in (run/'chunk_states').glob('*.json')}
    if len(states)!=381 or any(row.get('status')!='OK' for row in states.values()):
        raise ValueError('Final extraction ledger is not381/381 successful')
    if states['chunk-00247'].get('model')!='gpt-5.6-terra' or states['chunk-00757'].get('model')!='glm-5.3-flash':
        raise ValueError('Recovered extraction model attribution is missing')
    import networkx as nx
    from hypergraphrag.prompt import GRAPH_FIELD_SEP
    graph=nx.read_graphml(run/'index/graph_chunk_entity_relation.graphml');represented=set()
    for _,data in graph.nodes(data=True):
        represented.update(x for x in data.get('source_id','').split(GRAPH_FIELD_SEP) if x)
    if graph.number_of_nodes()!=manifest['entities']+manifest['hyperedges'] or not set(states)<=represented:
        raise ValueError('Merged graph does not represent all381 source windows')
    prior=run/'final_result.json'
    if prior.is_file() and read_json(prior).get('status')=='COMPLETE':
        raise ValueError('This V3 graph was already finalized')
    if prior.is_file():
        history=run/'finalization_history';history.mkdir(exist_ok=True)
        archived=history/'pre_reload_metadata_failure.json'
        if not archived.exists():shutil.copy2(prior,archived)
    manifest['completed_at_utc']=now()
    manifest['build_scope_status']='PASS';manifest['index_scope_status']='PASS'
    manifest['storage_reload']={'status':'PENDING_NEW_PROCESS_VERIFICATION'}
    save_json(run/'build_manifest.json',manifest);save_json(run/'build_status.json',manifest)
    reload=verify_in_subprocess(run,Path(__file__).resolve())
    if reload.get('status')!='PASS_RELOAD':raise ValueError('New-process GPU reload failed')
    manifest['storage_reload']={'status':'PASS_RELOAD','new_process':True,'sha256':sha(run/'storage_reload.json')}
    save_json(run/'build_manifest.json',manifest);save_json(run/'build_status.json',manifest)
    verify_version(run)
    first=read_json(source/'build_request_accounting.json')
    gpt_time=gpt_record.get('created_at','');summary=[]
    for path in (run/'runtime/llm/requests').glob('*.json'):
        record=read_json(path)
        if record.get('stage')=='build_summary' and record.get('created_at','')>=gpt_time:summary.append((path,record))
    save_json(run/'integrated_build_request_accounting.json',{
        'first_pass_build':first['new_build'],'historical_extraction_cache_reuse':first['reused_independent_extractions'],
        'manual_flash_recovery_ledger':str(ledger_path),
        'gpt_exception':{'model':gpt_record['request']['model'],'actual_sends':1,'usage':gpt_record.get('usage'),
            'cost':gpt_record.get('cost'),'latency_seconds':gpt_record.get('latency_seconds'),'receipt':str(gpt_path)},
        'incremental_flash_summaries':{'receipt_count':len(summary),
            'actual_sends':sum(row.get('dispatch_count',0) for _,row in summary),
            'statuses':dict(Counter(row['status'] for _,row in summary)),
            'receipts':[str(path) for path,_ in summary]},
        'peak_HTTP_concurrency':1,'automatic_retries':0,'QA_calls':0})
    from temporal583_runtime.v3_build import BUNDLE
    bundle=BUNDLE.resolve();version=bundle/'versions'/run.name;version.parent.mkdir(parents=True,exist_ok=True)
    if version.exists():raise ValueError('Shared V3 version path already exists')
    result={'status':'READY_TO_PUBLISH','profile':PROFILE,'source_run':str(source),
        'final_graph_directory':str(version),'shared_bundle':str(bundle),'documents':305,'windows':381,
        'successful_windows':381,'build_scope':'PASS','index_scope':'PASS','new_process_GPU_reload':'PASS_RELOAD',
        'extraction_model_counts':manifest['extraction_model_counts'],'gpt_exception_chunk':'chunk-00247',
        'flash_recovered_chunk':'chunk-00757','gpt_receipt_sha256':sha(gpt_path),'qa_run':False,
        'automatic_retries':0,'ready_at_utc':now()}
    save_json(run/'final_result.json',result)
    shutil.copytree(run,version,ignore=shutil.ignore_patterns('.gpt-merge.lock'))
    verify_version(version);publish_version(bundle,version)
    save_json(bundle/'bundle.json',{'schema':'HGR_SHARED_V3_GRAPH','profile':PROFILE,
        'source_run':str(run),'version':str(version.relative_to(bundle)),'status':'COMPLETE',
        'documents':305,'windows':381,'build_scope':'PASS','index_scope':'PASS',
        'new_process_GPU_reload':'PASS_RELOAD','mixed_extraction_models':True,
        'extraction_model_counts':manifest['extraction_model_counts'],'published_at_utc':now()})
    result.update(status='COMPLETE',published_at_utc=now())
    save_json(run/'final_result.json',result);save_json(version/'final_result.json',result)
    save_json(bundle/'final_result.json',result)
    return result


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode',choices=('merge','verify-index','finalize'),nargs='?',default='merge')
    parser.add_argument('--source-run',type=Path)
    parser.add_argument('--run-dir',type=Path)
    parser.add_argument('--index-dir',type=Path)
    parser.add_argument('--report',type=Path)
    args=parser.parse_args(argv)
    if args.mode=='verify-index':
        if not args.index_dir or not args.report:parser.error('verify-index requires --index-dir and --report')
        result=asyncio.run(verify_index(args.index_dir));save_json(args.report,result);return 0
    if args.mode=='finalize':
        if not args.source_run or not args.run_dir:parser.error('finalize requires --source-run and --run-dir')
        if not os.getenv('SLURM_JOB_ID') or os.getenv('HYPERGRAPHRAG_EMBEDDING_DEVICE')!='cuda':
            parser.error('Submit the V3 GPT merge finalizer on GPU')
        import torch
        if not torch.cuda.is_available():raise RuntimeError('CUDA is required; no CPU fallback')
        result=asyncio.run(finalize_existing(args.source_run,args.run_dir))
        print(json.dumps(result,ensure_ascii=False,indent=2),flush=True);return 0
    if not args.source_run or not args.run_dir:parser.error('merge requires --source-run and --run-dir')
    if not os.getenv('SLURM_JOB_ID') or os.getenv('HYPERGRAPHRAG_EMBEDDING_DEVICE')!='cuda':
        parser.error('Submit run_hypergraphrag_temporal583_v3_gpt_merge.sbatch on GPU')
    import torch
    if not torch.cuda.is_available():raise RuntimeError('CUDA is required; no CPU fallback')
    run_dir=args.run_dir.resolve();run_dir.mkdir(parents=True,exist_ok=True)
    if read_json(run_dir/'launcher.json')!={'profile':PROFILE,'kind':'HyperGraphRAG_V3_GPT_MERGE'}:
        raise ValueError('Unexpected V3 GPT merge run marker')
    signal.signal(signal.SIGTERM,lambda *_:sys.exit(143))
    with (run_dir/'.gpt-merge.lock').open('a+') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        try:
            with tunnel.build_tunnel(run_dir,gpt_config(WORKSPACE/'api.env')):
                result=asyncio.run(run(args.source_run,run_dir))
            print(json.dumps(result,ensure_ascii=False,indent=2),flush=True);return 0
        except BaseException as error:
            save_json(run_dir/'final_result.json',{'status':'FAILED_OR_INTERRUPTED',
                'error_type':type(error).__name__,'source_run':str(args.source_run.resolve()),
                'gpt_request_receipts_retained':True,'graph_published':False,'qa_run':False})
            raise


if __name__=='__main__':raise SystemExit(main())
