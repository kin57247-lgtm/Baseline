"""Offline request accounting; distinguish current sends, reuse and shared history."""
from __future__ import annotations
from collections import Counter
from datetime import datetime
import hashlib
import json
import math
from pathlib import Path
import re

NA = 'NA'


def quantiles(values):
    values = sorted(float(v) for v in values if isinstance(v,(int,float)) and math.isfinite(v))
    def one(q):
        if not values:return NA
        index=(len(values)-1)*q;lo=int(index);hi=min(lo+1,len(values)-1)
        return values[lo]+(values[hi]-values[lo])*(index-lo)
    return {'P50':one(.5),'P95':one(.95),'denominator':len(values),
            'units':'seconds','method':'linear interpolation at (n-1)*q'}


def _requests(events, *, history=False):
    unique={};logical=len(events);cache_ok=0;cache_verifiable=0
    for event in events:
        key=event.get('request_hash') or event.get('reference')
        if key:
            cache_verifiable+=1
            cache_ok+=bool(event.get('cache_reuse') and event.get('status')=='OK')
        if event.get('cache_reuse') and not history:continue
        if key is None:continue
        if key not in unique or (unique[key].get('usage') is None and event.get('usage') is not None):
            unique[key]=event
    sent={key:e for key,e in unique.items() if (e.get('dispatch_count') or 0)>0}
    counts=Counter();tokens=Counter();observed=Counter();latencies=[]
    known_costs=[]
    for event in sent.values():
        attempts=event.get('dispatch_count') or 0
        counts['actual_sends']+=attempts
        status=event.get('status','UNKNOWN');counts['received_records']+=1
        if status=='OK':counts['successful_records']+=1
        elif status in {'DISPATCH_UNKNOWN','UNKNOWN'}:counts['unknown_records']+=1
        else:counts['failed_records']+=1
        if attempts>1:counts['extra_attempts_without_individual_receipts']+=attempts-1
        usage=event.get('usage')
        if isinstance(usage,dict):
            reasoning=usage.get('reasoning_tokens')
            detail=usage.get('completion_tokens_details') or usage.get('output_tokens_details') or {}
            if reasoning is None:reasoning=detail.get('reasoning_tokens')
            for name,value in [('prompt_tokens',usage.get('prompt_tokens',usage.get('input_tokens'))),
                               ('completion_tokens',usage.get('completion_tokens',usage.get('output_tokens'))),
                               ('reasoning_tokens',reasoning)]:
                if isinstance(value,(int,float)):
                    tokens[name]+=value;observed[name]+=1
        if event.get('usage') is None:counts['usage_unknown_records']+=1
        if isinstance(event.get('latency_seconds'),(int,float)):latencies.append(event['latency_seconds'])
        if isinstance(event.get('cost'),(int,float)):known_costs.append(event['cost'])
    return {
        'logical_request_positions':logical,'verifiable_logical_request_positions':cache_verifiable,
        'successful_cache_reuse_positions':cache_ok,
        'cache_hit_rate':cache_ok/cache_verifiable if cache_verifiable else NA,
        'cache_NA_positions':logical-cache_verifiable,'unique_observed_sent_request_records':len(sent),
        **{key:counts[key] for key in ('actual_sends','received_records','successful_records','failed_records','unknown_records','extra_attempts_without_individual_receipts','usage_unknown_records')},
        'request_failure_rate':(counts['failed_records']+counts['unknown_records'])/counts['actual_sends'] if counts['actual_sends'] else NA,
        'request_failure_rate_denominator':'Observed actual sends; unknown outcomes included; extra attempts without separate receipts remain explicitly unknown',
        'provider_tokens':{name:{'observed_sum':tokens[name] if observed[name] else NA,
                                 'observed_records':observed[name],'unobserved_records':len(sent)-observed[name]}
                           for name in ('prompt_tokens','completion_tokens','reasoning_tokens')},
        'token_total_policy':'reasoning is reported separately as a completion subitem; never added to completion a second time',
        'request_latency':quantiles(latencies),
        'latency_scope':'Stored HTTP elapsed seconds for unique sent requests; excludes cache reuse and semaphore queue time; includes network',
        'cost':{'value':sum(known_costs) if len(known_costs)==len(sent) and sent else NA,
                'observed_sum':sum(known_costs) if known_costs else NA,
                'unknown_records':len(sent)-len(known_costs),'reason':'No unverified price lookup or invented cost'},
    }


def _walltime(path):
    if not path.is_file():return {'status':NA,'reason':'run.out missing'}
    text=path.read_text(errors='replace');stages=[]
    def seconds(value):
        result=0
        for part in value.split(':'):result=result*60+int(part)
        return result
    for match in re.finditer(r'Completed ([A-Za-z0-9_]+) in ([0-9:]+)\.',text):
        stages.append({'stage':match[1],'wall_seconds':seconds(match[2])})
    job=re.search(r'Total elapsed=([0-9:]+)',text)
    return {'log':str(path),'stages':stages,'job_wall_seconds':seconds(job[1]) if job else NA,
            'includes_waiting':True,'status':'OBSERVED' if stages or job else NA}


def evaluate_efficiency(predictions, run_dir, *, progress=None):
    run_dir=Path(run_dir);groups={'retrieval_intermediate_llm':[],'answer':[]};records=[]
    capacity_rows=[];capacity_denominator=0;dropped_units=0;original_units=0;drop_tokens=0;affected=0;drop_reasons=Counter();unknown_drop_tokens=0
    for p in predictions:
        for event in p.get('requests') or []:
            stage=event.get('stage')
            if stage in {'topic_navigation','subtopic_navigation'}:groups['retrieval_intermediate_llm'].append(event)
            elif stage=='final_answer':groups['answer'].append(event)
        cap=p.get('capacity_accounting');objects=p.get('ordered_evidence_candidates') or p.get('ordered_delivered_evidence') or []
        native=p.get('native_candidates') or {};searches=native.get('searches') or []
        capacity_rows.append({
            'question_id':p['question_id'],
            'returned_K1_edges':len(native['edges']) if isinstance(native.get('edges'),list) and searches else NA,
            'pre_filter_faiss_candidates_across_logged_searches':sum(len(s.get('candidates',[])) for s in searches) if searches else NA,
            'active_K2_limit':native.get('K2',NA),
            'delivered_raw_fragment_count':len(p.get('ordered_delivered_evidence') or []) if p.get('delivery_verified_against_raw_request') or p.get('evidence_delivery_state')=='NOT_DISPATCHED' else NA,
            'evidence_proxy_tokens':cap.get('evidence_proxy_tokens',NA) if isinstance(cap,dict) else NA,
            'request_body_proxy_tokens':cap.get('request_proxy_tokens',NA) if isinstance(cap,dict) else NA,
            'answer_output_truncated':p.get('prediction_status')=='TRUNCATED',
        })
        if isinstance(cap,dict):
            capacity_denominator+=1;drops=cap.get('drops') or []
            original_units+=len(objects);dropped_units+=len(drops);affected+=bool(drops)
            for drop in drops:
                drop_reasons[(drop.get('stage','unknown'),drop.get('reason','unknown'))]+=1
                a=drop.get('original_proxy_tokens');b=drop.get('retained_proxy_tokens')
                if isinstance(a,(int,float)) and isinstance(b,(int,float)):drop_tokens+=max(0,a-b)
                else:unknown_drop_tokens+=1
    stages={name:_requests(events) for name,events in groups.items()}
    source_file=run_dir/'shared_graph_source.json';source=json.loads(source_file.read_text()) if source_file.is_file() else {}
    directories=[]
    source_directories=source.get('source_directories') or [source.get('source_directory'),source.get('shared_directory')]
    for value in [str(run_dir),*source_directories]:
        if value and Path(value).is_dir() and Path(value) not in directories:directories.append(Path(value))
    history=[];missing_logs=[];record_hashes={}
    build_fallback_reference=source.get('gpt_fallback',{}).get('request_reference')
    for directory in directories:
        folder=directory/'runtime/temporal583/requests'
        if not folder.is_dir():missing_logs.append(str(folder));continue
        paths=list(folder.glob('*.json'))
        # Online sends are already accounted from logical events. Build scope is historical.
        for i,path in enumerate(paths):
            try:
                data=path.read_bytes();record_hashes[str(path)]=hashlib.sha256(data).hexdigest()
                record=json.loads(data)
            except (OSError,ValueError):
                missing_logs.append(str(path));continue
            if record.get('stage')=='build' or str(path)==build_fallback_reference:
                history.append({k:record.get(k) for k in ('request_hash','stage','status','dispatch_count','usage','latency_seconds','cost')})
                history[-1]['build_fallback_role']='GPT extraction for one fixed V3 window' if str(path)==build_fallback_reference else 'native BUILD'
            if progress and i and i%500==0:progress(f'效率日志：{directory.name} {i}/{len(paths)}')
    historical=_requests(history,history=True)
    historical.update(scope='Union of available current/source/shared build records, deduplicated by request_hash; historical shared cost, not newly billed by reassessment',
                      source_directories=[str(d) for d in directories],
                      completeness='OBSERVED_LOGS_ONLY; no inferred cost for missing/unrecorded attempts',missing_logs=missing_logs)
    return {
        'current_run_online':stages,
        'shared_build_observed_history':historical,
        'build_reuse':{'current_run_reuses_shared_graph':bool(source),'source_manifest':str(source_file) if source else NA,
                      'graph_status':source.get('status',NA),'successful_chunks':source.get('successful_chunks',NA),
                      'missing_chunks':source.get('missing_chunks',{}),'scope':'Shared graph build costs counted once in historical scope; never added per question'},
        'new_requests_caused_by_reassessment':0,
        'observed_request_record_sha256':record_hashes,
        'question_retrieval_latency':quantiles([p.get('retrieval_seconds') for p in predictions]),
        'question_total_latency':quantiles([(p.get('latency') or {}).get('total_seconds') for p in predictions]),
        'question_latency_scope':'Original per-question elapsed time; includes local processing, network and waiting where recorded; failed rows retained when measured',
        'wall_times':[_walltime(d/'run.out') for d in directories],
        'runtime_concurrency':json.loads((run_dir/'api_runtime_metrics.json').read_text())
            if (run_dir/'api_runtime_metrics.json').is_file() else NA,
        'capacity':{
            'questions_with_accounting':capacity_denominator,'questions_without_accounting':len(predictions)-capacity_denominator,
            'affected_questions':affected,'affected_question_rate':affected/capacity_denominator if capacity_denominator else NA,
            'logged_candidate_units_at_capacity_stage':original_units,'dropped_units':dropped_units,
            'dropped_unit_rate':dropped_units/original_units if original_units else NA,
            'observed_dropped_proxy_tokens':drop_tokens,'drops_without_token_accounting':unknown_drop_tokens,
            'stage_reason_counts':[{'stage':stage,'reason':reason,'count':count} for (stage,reason),count in sorted(drop_reasons.items())],
            'tokenizer':'tiktoken 0.14.0 / o200k_base; JSON serialization proxy +32, from original logs',
            'proxy_is_not_provider_usage':True,'request_proxy_is_full_JSON_body_not_just_input_messages':True,
            'active_top_K_and_document_dedup_are_not_capacity_drops':True,
            'original_text_reread_trigger_rate':{'value':NA,'reason':'Native chunk expansion is not an independently logged optional reread trigger'},
            'per_question':capacity_rows,
        },
    }
