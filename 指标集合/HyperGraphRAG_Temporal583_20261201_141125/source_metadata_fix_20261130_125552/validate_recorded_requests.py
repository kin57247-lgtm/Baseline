"""Replay packaging only for recorded Answer inputs; never dispatch a request."""
import copy
import json
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import patch

REPO=Path('/data/user/hd53286/jx/HyperGraphRAG')
sys.path.insert(0,str(REPO))
from temporal583_runtime.graph_bundle import read_json,save_json,verify_version
from temporal583_runtime.build import sha
from temporal583_runtime.online import decode_sources
from temporal583_runtime.online_scoring import forbid_gold
from temporal583_runtime.source_metadata import (SCHEMA,source_metadata_rows,
    render_source_metadata,metadata_trace_matches,metadata_inventory)
from temporal583_runtime.llm import capacity_check

RUN=REPO/'output/HyperGraphRAG_Temporal583_GoldDocUnion305_V3_QA_20261129_211800_job390806'
OUT=Path(__file__).resolve().parent
with forbid_gold(),patch('socket.socket.connect',side_effect=RuntimeError('Offline packaging validation')):
    plan=read_json(RUN/'experiment_plan.json');graph=Path(plan['graph_version'])
    initial=verify_version(graph)
    chunks=read_json(graph/'index/kv_store_text_chunks.json')
    inventory=metadata_inventory(chunks)
    predictions=read_json(RUN/'generated/temporal583_answers_short.json')
    results=[];before={}
    for p in predictions:
        if not p.get('raw_response_ref'):continue
        path=Path(p['raw_response_ref']);before[str(path)]=sha(path);record=read_json(path)
        trace=p['delivery_trace'];native=trace['context']
        objects,unmatched=decode_sources(trace['source_table'],chunks,trace['combined_contents'])
        assert not unmatched and objects==p['ordered_delivered_evidence']
        rows=source_metadata_rows(objects);section=render_source_metadata(rows);context=native+section
        assert metadata_trace_matches({**trace,'native_context':native,'context':context,
            'source_metadata_schema':SCHEMA,'source_metadata':rows,'source_metadata_section':section},objects)
        body=copy.deepcopy(record['request'])
        replacements=0
        for message in body['messages']:
            if message['role']=='system' and native in message['content']:
                assert message['content'].count(native)==1
                message['content']=message['content'].replace(native,context,1);replacements+=1
        assert replacements==1
        historical=record['capacity']
        cfg=SimpleNamespace(require_role=lambda _:None,
            online_context_tokens=historical['provider_context_tokens'],
            online_max_output_tokens=historical['provider_max_output_tokens'],
            online_capacity_source=historical['provider_capacity_source'])
        cap=capacity_check(cfg,'final_answer',body,evidence=context)
        results.append({'question_id':p['question_id'],'metadata_rows':len(rows),
            'evidence_proxy_tokens':cap['evidence_proxy_tokens'],
            'request_proxy_tokens':cap['request_proxy_tokens']})
        if p['question_id']==242:
            save_json(OUT/'question242_answer_request_preview.json',{
                'status':'OFFLINE_PREVIEW_NEVER_SENT','model_API_calls':0,
                'request':body,'capacity':cap,'source_metadata':rows})
    assert all(sha(Path(path))==digest for path,digest in before.items())
    assert verify_version(graph)['index_sha256']==initial['index_sha256']
    save_json(OUT/'packaging_validation.json',{
        'status':'PASS_OFFLINE_METADATA_PACKAGING','real_model_API_calls':0,
        'original_question_positions':len(predictions),'recorded_answers_validated':len(results),
        'positions_without_Answer_request':len(predictions)-len(results),
        'public_metadata_inventory':inventory,'original_requests_unchanged':True,
        'graph_index_unchanged':True,'original_evidence_text_and_order_unchanged':True,
        'max_evidence_proxy_tokens':max(x['evidence_proxy_tokens'] for x in results),
        'max_request_proxy_tokens':max(x['request_proxy_tokens'] for x in results),
        'all_requests_fit_common_and_recorded_provider_capacity':True,'per_question':results})
print(json.dumps({'status':'PASS','validated_answers':len(results),'model_API_calls':0,
    'max_evidence_proxy_tokens':max(x['evidence_proxy_tokens'] for x in results),
    'max_request_proxy_tokens':max(x['request_proxy_tokens'] for x in results)},indent=2))
