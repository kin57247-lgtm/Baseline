"""Freeze Gold-blind answers, reuse exact shared scoring formulae, then report."""
from collections import Counter
from contextlib import contextmanager
import builtins
import csv
import hashlib
import io
import json
import os
from pathlib import Path
import shutil
from unittest.mock import patch

from .build import now, sha
from .config import WORKSPACE
from .graph_bundle import read_json, save_json
from .online import decode_sources, online_code_hashes
from .online_protocol import RULES_FILE, protocol_module, question_contract
from .online_reporting import additional_accounting, markdown_report, metric_rows, native_capacity, output_contract, report_summary
from .source_metadata import metadata_trace_matches
from .source_coverage import write_coverage_audit


def jsonl(path,rows):
    path=Path(path);temp=path.with_suffix(path.suffix+'.part')
    with temp.open('w',encoding='utf-8') as stream:
        for row in rows:stream.write(json.dumps(row,ensure_ascii=False)+'\n')
    temp.replace(path)


@contextmanager
def forbid_gold():
    original_open=builtins.open;original_io=io.open
    def safe(fn):
        def wrapper(file,*args,**kwargs):
            if isinstance(file,(str,os.PathLike)):
                name=str(Path(file).resolve())
                if '/datasets/temporal583/evaluation/' in name or '/datasets/temporal583/raw/' in name:
                    raise RuntimeError('Gold/raw question bank is forbidden before answer freeze')
            return fn(file,*args,**kwargs)
        return wrapper
    with patch('builtins.open',safe(original_open)),patch('io.open',safe(original_io)):
        yield


def freeze(run_dir,predictions,queries,*,denominator=583,rules_file=RULES_FILE,
           output_name='reassessment_v1'):
    run_dir=Path(run_dir);out=run_dir/'evaluated'/output_name
    if out.exists():
        manifest=read_json(out/'freeze_manifest.json')
        for name,digest in manifest['files'].items():
            if sha(out/name)!=digest:raise ValueError('Frozen artifact changed: '+name)
        return out
    if len(queries)!=denominator or len(predictions)!=denominator:raise ValueError('Need the complete fixed question set')
    by_id={p['question_id']:p for p in predictions}
    if len(by_id)!=denominator or set(by_id)!={q['question_id'] for q in queries}:raise ValueError('Question ID mismatch')
    rules=read_json(rules_file);rules['denominator']=denominator
    parser=protocol_module('reassessment_parser')
    plan=read_json(run_dir/'experiment_plan.json')
    graph=Path(plan['graph_version'])
    metadata_required=bool(plan.get('source_metadata_policy',{}).get('schema'))
    if sha(graph/'index/kv_store_text_chunks.json')!=read_json(graph/'build_manifest.json')['index_sha256']['kv_store_text_chunks.json']:
        raise ValueError('Frozen chunk/source mapping checksum mismatch')
    chunks=read_json(graph/'index/kv_store_text_chunks.json')
    frozen=[];protocols=[];raw_refs={}
    for q in queries:
        p=by_id[q['question_id']]
        if p['query']!=q['query']:raise ValueError('Original question text mismatch')
        protocol,_=question_contract(q['query'],rules_file)
        protocol={**protocol,'question_id':q['question_id'],'protocol_id':rules['protocol_id']}
        protocols.append(protocol)
        raw=read_json(p['raw_response_ref']) if p.get('raw_response_ref') else None
        if raw and (str(raw['object_id'])!=str(q['question_id']) or raw['stage']!='final_answer'):
            raise ValueError('Answer receipt points to another question/stage')
        status=p['prediction_status'];content=raw.get('content') if raw else None
        if raw:
            if hashlib.sha256(raw['raw_response'].encode()).hexdigest()!=raw['response_sha256']:
                raise ValueError('Provider raw response checksum mismatch')
            if raw.get('response',{}).get('choices') and raw['response']['choices'][0]['message'].get('content')!=content:
                raise ValueError('Provider response content mismatch')
        parsed=parser.parse_reply(content,protocol,rules,status=status,
            finish_reason=raw.get('finish_reason') if raw else None)
        declared_pass=output_contract(content,parsed)
        # The shared TH parser considers any JSON an explicit recovery. This
        # method declares JSON as its original output contract, so account for
        # its format accordingly without changing the extracted answer.
        parsed['shared_parser_raw_format_pass']=parsed['raw_format_pass']
        parsed['shared_parser_recovered_format']=parsed['recovered_format']
        parsed['declared_output_contract_pass']=declared_pass
        parsed['raw_format_pass']=declared_pass
        parsed['recovered_format']=parsed['prediction_status']=='OK' and not declared_pass
        trace=p.get('delivery_trace') or {};verified=False
        if raw and trace.get('source_table') is not None and trace.get('context') is not None:
            objects,unmatched=decode_sources(trace['source_table'],chunks,trace.get('combined_contents'))
            verified=not unmatched and objects==p['ordered_delivered_evidence'] and any(
                trace['context'] in m.get('content','') and trace['source_table'] in trace['context']
                for m in raw['request']['messages'])
        metadata_verified=bool(verified and metadata_trace_matches(trace,objects)) if verified else False
        if raw and metadata_required and not metadata_verified:
            raise ValueError('Selected-source metadata does not match the actual Answer request')
        for event in p.get('requests',[]):
            path=Path(event['reference'])
            if not path.is_file():raise ValueError('Missing request receipt')
            raw_refs[str(path)]=sha(path)
        frozen.append({**p,**parsed,'original_prediction_status':status,
            'original_scoring_field':'provider message.content before deterministic final_answer parsing',
            'original_scoring_string':content,'original_result_field':p.get('native_returned_response'),
            'original_string_class':protocol_module('reassess_temporal583').classify_original(content),
            'final_api_status':raw.get('status') if raw else None,
            'final_error_type':raw.get('error_type') if raw else p.get('error_type'),
            'raw_sha256':sha(p['raw_response_ref']) if raw else None,
            'delivery_verified_against_raw_request':verified,
            'source_metadata_verified_against_raw_request':metadata_verified,
            'parsing_protocol':rules['protocol_id'],'question_protocol_ref':'question_protocols.jsonl'})
    out.mkdir(parents=True)
    save_json(out/'rules_frozen.json',rules);jsonl(out/'question_protocols.jsonl',protocols)
    jsonl(out/'predictions_frozen.jsonl',frozen)
    save_json(out/'results_raw.json',{'value':'NA','reason':'Fresh HyperGraphRAG run has no archived native score; raw-message fixed583 diagnostic is computed in scores_583.json','denominator':denominator})
    save_json(out/'input_audit.json',{'method':'HyperGraphRAG','online_questions':denominator,
        'original_prediction_count':len(predictions),'missing_prediction_ids':[],
        'original_result_classes':dict(Counter(p['original_string_class'] for p in frozen)),
        'source_mapping':{'path':str(graph/'index/kv_store_text_chunks.json'),
            'sha256':sha(graph/'index/kv_store_text_chunks.json'),'scope':'Same checksum-covered native chunk KV as query'},
        'answer_contract':'Unique final_answer JSON field; question-derived options; no Gold selection',
        'source_metadata_policy':plan.get('source_metadata_policy',{'enabled':False}),
        'source_metadata_verified_answers':sum(p['source_metadata_verified_against_raw_request'] for p in frozen),
        'native_document_ranking':'NA: native units are entities/hyperedges, not directly ranked documents',
        'delivery_verification':'Original native source table in actual Answer messages; lossless cell decode/render check'})
    names=['rules_frozen.json','question_protocols.jsonl','predictions_frozen.jsonl','results_raw.json','input_audit.json']
    source_hashes=online_code_hashes()
    repo=Path(__file__).resolve().parents[1]
    for name,digest in source_hashes.items():
        source=Path(name)
        if source.is_relative_to(repo):
            target=out/'scoring_code/HyperGraphRAG'/source.relative_to(repo)
            target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(source,target)
            if sha(target)!=digest:raise ValueError('Evaluation source changed while copying')
    save_json(out/'freeze_manifest.json',{'status':'FROZEN_BEFORE_GOLD','gold_opened':False,
        'created_at':now(),'protocol_id':rules['protocol_id'],'run_dir':str(run_dir.resolve()),'workspace':str(WORKSPACE),
        'deferred_native_scoring':False,'files':{name:sha(out/name) for name in names},
        'source_inputs':{'prediction_file':{'path':str(run_dir/'generated/temporal583_answers_short.json'),
            'sha256':sha(run_dir/'generated/temporal583_answers_short.json')}},
        'raw_response_record_files':raw_refs,'code_sha256':source_hashes})
    return out


def augment_efficiency(run_dir,out):
    helper=protocol_module('reassessment_efficiency')
    retrieval=read_json(out/'retrieval_delivery_metrics.json')
    predictions=[json.loads(s) for s in (out/'predictions_frozen.jsonl').read_text().splitlines()]
    events=[event for p in predictions for event in p.get('requests',[])]
    eff=retrieval['efficiency']
    eff.pop('wall_times',None)  # TH log regex does not describe this driver.
    physical=[read_json(p) for p in (run_dir/'runtime/llm/requests').glob('*.json')]
    for label,stage in (('retrieval_intermediate_llm','query_keywords'),('answer','final_answer')):
        logical=helper._requests([e for e in events if e['stage']==stage])
        sent=helper._requests([r for r in physical if r['stage']==stage],history=True)
        for key in ('logical_request_positions','verifiable_logical_request_positions',
                    'successful_cache_reuse_positions','cache_hit_rate','cache_NA_positions'):
            sent[key]=logical[key]
        sent['physical_scope']='All native receipts in this run, including sends before an interrupted position was resumed'
        eff['current_run_online'][label]=sent
    source=read_json(run_dir/'shared_graph_source.json');bundle=Path(source['shared_directory'])
    candidates=[];version=Path(source['source_directory']);visited=set()
    is_v3=read_json(run_dir/'experiment_plan.json').get('profile')=='Temporal583-GoldDocUnion305-v3'
    if is_v3:
        candidates+=list((version/'runtime/llm').rglob('*.json'))
        cache=read_json(version/'cache_audit/cache_audit.json')
        for seed in cache['seeds'].values():
            path=Path(seed['receipt'])
            if sha(path)!=seed['sha256']:raise ValueError('Historical reused Flash receipt changed')
            candidates.append(path)
    while version not in visited:
        visited.add(version);record=read_json(version/'build_manifest.json')
        candidates+=list((version/'runtime/llm/requests').glob('*.json'))
        if record.get('recovery_workspace'):
            work=(bundle/record['recovery_workspace']).resolve();work.relative_to(bundle/'repairs')
            candidates+=list((work/'requests').glob('*/attempt-*/runtime/llm/requests/*.json'))
        parent=record.get('parent_version') or record.get('base_version')
        if not parent:break
        version=(bundle/parent).resolve();version.relative_to(bundle/'versions')
    history=[];seen=set();hashes={}
    for path in candidates:
        digest=sha(path)
        if digest in seen:continue
        seen.add(digest);record=read_json(path)
        if not record.get('stage','').startswith('build_'):continue
        # Separate repeated physical sends even when identical wire bodies share
        # the native request hash; never collapse five retries into one send.
        event={k:record.get(k) for k in ('stage','status','dispatch_count','usage','latency_seconds','cost')}
        event.update(request_hash=digest,reference=str(path),cache_reuse=False)
        history.append(event);hashes[str(path)]=digest
    observed=helper._requests(history,history=True)
    observed.update(scope='Archived physical BUILD receipts in this shared graph bundle, counted once as shared history; not billed by this answer run',
        completeness='OBSERVED_LOGS_ONLY: excludes unarchived trial jobs and independent synthetic smoke calls')
    eff['shared_build_observed_history']=observed
    eff['observed_request_record_sha256'].update(hashes)
    selections=[x for p in predictions for x in p.get('native_context_selection',[])]
    eff['native_retrieval_context_selection']={
        'observed_calls':len(selections),'original_units':sum(x['original_units'] for x in selections),
        'dropped_units':sum(x['dropped_units'] for x in selections),
        'dropped_proxy_tokens':sum(x['original_proxy_tokens']-x['retained_proxy_tokens'] for x in selections),
        'unit':'Native node/edge/chunk selection operations; duplicate appearances across stages are separate operations',
        'affected_questions':sum(any(x['dropped_units'] for x in p.get('native_context_selection',[])) for p in predictions),
        'tokenizer':'Native tiktoken/o200k_base on original selection key text, before and after each native truncation'}
    selected=eff['native_retrieval_context_selection']
    selected['observed_questions']=sum(bool(p.get('native_context_selection')) for p in predictions)
    selected['dropped_unit_rate']=selected['dropped_units']/selected['original_units'] if selected['original_units'] else 'NA'
    selected['affected_question_rate']=selected['affected_questions']/selected['observed_questions'] if selected['observed_questions'] else 'NA'
    selected['denominator']=selected['observed_questions']
    selected['stage']='native retrieval context selection, before Answer packaging'
    selected['by_callsite']={}
    for item in selections:
        name=item.get('callsite','unknown')
        group=selected['by_callsite'].setdefault(name,{'operations':0,'original_units':0,'dropped_units':0,'dropped_proxy_tokens':0})
        group['operations']+=1;group['original_units']+=item['original_units'];group['dropped_units']+=item['dropped_units']
        group['dropped_proxy_tokens']+=item['original_proxy_tokens']-item['retained_proxy_tokens']
    for group in selected['by_callsite'].values():
        group['denominator']=group['original_units']
        group['dropped_unit_rate']=group['dropped_units']/group['original_units'] if group['original_units'] else 'NA'
    eff['capacity']=native_capacity(predictions,read_json(run_dir/'experiment_plan.json').get('query_parameters',{}))
    eff['historical_shared_build_walltime']={'value':'NA',
        'reason':'Archived physical BUILD receipts measure HTTP latency, not total shared construction wall time'}
    if is_v3:
        eff['shared_build_time_receipts']={
            'first_pass':read_json(version/'build_timings.json'),
            'incremental_merge_seconds':read_json(version/'build_manifest.json').get('integration_wall_seconds','NA'),
            'scope':'First-pass measured driver duration plus separately recorded incremental merge; staging/finalization duration not inferred',
            'final_model_counts':read_json(version/'build_manifest.json')['extraction_model_counts']}
        eff['current_run_observed_peak_HTTP_concurrency']=1 if any(r.get('dispatch_count') for r in physical) else 0
        eff['peak_concurrency_evidence']='Native per-question pipeline is sequential; request intervals and receipts retained'
    retrieval['Native_definition']='NA: native entity/hyperedge rankings are logged, but broad graph lineage is not invented as a ranked document list'
    retrieval['Delivered_definition']='Unique documents in actual native source-table content order, verified by lossless source-cell decode/render and Answer request match'
    retrieval['source_table_serialization']='Native hybrid combiner emits CSV-like unquoted cells; original rendering is preserved, not repaired or replaced'
    save_json(out/'retrieval_delivery_metrics.json',retrieval)
    manifest=read_json(out/'reassessment_manifest.json')
    manifest['outputs']['retrieval_delivery_metrics.json']=sha(out/'retrieval_delivery_metrics.json')
    manifest['method_adapter']='HyperGraphRAG source-table and query_keywords accounting adapter'
    save_json(out/'reassessment_manifest.json',manifest)


def report(run_dir,out,*,coverage_gold_path=None):
    run_dir=Path(run_dir);out=Path(out)
    manifest=read_json(out/'reassessment_manifest.json')
    for name,digest in manifest['outputs'].items():
        if sha(out/name)!=digest:raise ValueError('Scoring artifact changed before report: '+name)
    scores=read_json(out/'scores_583.json');retrieval=read_json(out/'retrieval_delivery_metrics.json')
    predictions=[json.loads(s) for s in (out/'predictions_frozen.jsonl').read_text().splitlines()]
    if len(predictions)!=scores['denominator'] or len({p['question_id'] for p in predictions})!=len(predictions):
        raise ValueError('Report requires the full fixed unique question set')
    plan=read_json(run_dir/'experiment_plan.json')
    timing_path=run_dir/'protocol_timings.json'
    timings=read_json(timing_path) if timing_path.is_file() else {'value':'NA','reason':'No driver timing file in this offline fixture/run'}
    retrieval['efficiency']['phase_wall_times']=timings
    save_json(out/'retrieval_delivery_metrics.json',retrieval)
    manifest['outputs']['retrieval_delivery_metrics.json']=sha(out/'retrieval_delivery_metrics.json')
    save_json(out/'reassessment_manifest.json',manifest)
    if coverage_gold_path is None and (out/'source_coverage_report.json').is_file():
        coverage_gold_path=read_json(out/'source_coverage_report.json')['reference_labels_path']
    if coverage_gold_path is not None:
        write_coverage_audit(run_dir,out,out,gold_path=coverage_gold_path)
    payload={'method':'HyperGraphRAG','created_at':now(),'denominator':scores['denominator'],
        'protocol':plan.get('scoring_protocol_file','TH-RAG/thrag_reassessment_protocol_zh.txt'),
        'report_schema':'HGR_TEMPORAL583_PROTOCOL_REPORT_V3' if plan.get('profile')=='Temporal583-GoldDocUnion305-v3' else 'HGR_TEMPORAL583_PROTOCOL_REPORT_V2',
        'profile':plan.get('profile'),
        'fixed_graph_version':plan['graph_version'],'graph_manifest_sha256':plan['graph_manifest_sha256'],
        'graph_extraction_model_counts':plan.get('extraction_model_counts'),
        'answers':scores,'retrieval_delivery_and_efficiency':retrieval,
        'additional_protocol_accounting':additional_accounting(scores,predictions,retrieval),
        'phase_wall_times':timings,
        'native_raw_scores':read_json(out/'results_raw.json'),
        'native_score_note':'No archived original native score; raw-message fixed583 diagnostic is separately reported',
        'scope':{'answer_denominator':'All583 positions; failed/unparsed contribute zero, never dropped',
            'retrieval_denominator':'Verifiable reference/delivery observations; unknown logs are NA, never inferred empty delivery',
            'conditional_metrics':'No independent semantic-chain/temporal/sentence-precision labels; explicit NA reasons retained',
            'shared_build':'Frozen graph reused. Historical observed BUILD sends/usage counted separately, not added per question',
            'timings':'Measured driver stages across attempts; excludes inter-job downtime and final report refresh',
            'CSV':'Aggregate scalar metrics; indexed arrays are expanded. Full per-question records remain in JSON/CSV artifacts'},
        'evaluation_model_api_calls':0}
    if (out/'source_coverage_report.json').is_file():
        coverage=read_json(out/'source_coverage_report.json')
        payload['source_document_coverage_diagnostic']={
            'groups':coverage['groups'],'per_question_file':'source_coverage_per_question.csv',
            'selection_feedback':False,'model_api_calls':0}
    save_json(out/'protocol_report.json',payload)
    rows=list(metric_rows(report_summary(payload)))
    with (out/'protocol_metrics.csv').open('w',encoding='utf-8-sig',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=['metric','value','denominator','reason']);writer.writeheader();writer.writerows(rows)
    (out/'protocol_report.md').write_text(markdown_report(payload),encoding='utf-8')
    artifacts=['protocol_report.json','protocol_report.md','protocol_metrics.csv','reassessment_manifest.json']
    artifacts += [name for name in ('source_coverage_report.json','source_coverage_per_question.csv',
        'source_coverage_report.md','source_coverage_manifest.json') if (out/name).is_file()]
    save_json(out/'protocol_report_manifest.json',{'status':'COMPLETE_OFFLINE_REPORT',
        'files':{name:sha(out/name) for name in artifacts},
        'timing_source':{'path':str(timing_path),'sha256':sha(timing_path)} if timing_path.is_file() else {'value':'NA','reason':'Timing file absent'},
        'model_api_calls':0,'method':'HyperGraphRAG'})


def score_and_report(run_dir,out,*,gold_path=None,official_questions=None,documents_path=None,
                     protocol_text_path=None):
    with patch('socket.socket.connect',side_effect=RuntimeError('Offline scoring forbids network')), \
         patch('socket.create_connection',side_effect=RuntimeError('Offline scoring forbids network')):
        # This is the first permitted Gold read, after frozen answer/code hashes.
        protocol_module('reassess_temporal583').score(out,gold_path=gold_path,official_questions=official_questions,
            documents_path=documents_path,protocol_text_path=protocol_text_path)
        augment_efficiency(Path(run_dir),Path(out))
        report(Path(run_dir),Path(out),coverage_gold_path=gold_path or WORKSPACE/'datasets/temporal583/evaluation/gold.jsonl')
    return read_json(Path(out)/'protocol_report.json')
