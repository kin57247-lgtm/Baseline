#!/usr/bin/env python3
"""Independent, network-disabled freeze -> score reassessment of an existing run."""
from __future__ import annotations
import argparse
from collections import Counter
import csv
from datetime import datetime
import hashlib
import json
from pathlib import Path
import shutil
import socket
import subprocess
import sys
from unittest.mock import patch

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:sys.path.insert(0,str(REPO))
from evaluate.reassessment_parser import question_protocol, parse_reply
from evaluate.reassessment_answers import score_frozen
from evaluate.reassessment_retrieval import evaluate_retrieval
from evaluate.reassessment_efficiency import evaluate_efficiency


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda:stream.read(8*1024*1024),b''):h.update(block)
    return h.hexdigest()


def write_json(path,value):
    path=Path(path);temp=path.with_name(path.name+'.part')
    temp.write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n',encoding='utf-8');temp.replace(path)


def read_jsonl(path):
    return [json.loads(line) for line in Path(path).read_text(encoding='utf-8').splitlines() if line.strip()]


def write_jsonl(path,rows):
    with Path(path).open('w',encoding='utf-8') as stream:
        for row in rows:stream.write(json.dumps(row,ensure_ascii=False)+'\n')


def scrub(value):
    secrets={'api_key','build_api_key','online_api_key','authorization','access_token','x-api-key'}
    if isinstance(value,dict):return {k:('[REDACTED]' if k.casefold() in secrets else scrub(v)) for k,v in value.items()}
    if isinstance(value,list):return [scrub(v) for v in value]
    return value


def source_files():
    folder=Path(__file__).parent
    return sorted(folder.glob('reassessment_*.py')) + [Path(__file__),folder/'reassessment_rules_v1.json',
        folder/'reassessment_rules_temporal583_v3.json',folder/'judge_F1.py',REPO/'tests/test_reassessment.py',
        REPO/'scrpits/run_th_rag_temporal583_protocol.py',REPO/'scrpits/run_th_rag_temporal583_protocol.sbatch',
        REPO/'scrpits/run_th_rag_temporal583_305_v3_qa.py',
        REPO/'scrpits/run_th_rag_temporal583_305_v3_qa.sbatch',
        REPO/'scrpits/build_th_rag_temporal583_305_v3.py',
        REPO/'scrpits/build_th_rag_temporal583_305_v3_gpt_00247_v2.py',
        REPO.parent/'最新要求/baseline_config.json',REPO.parent/'最新要求/scope_manifest.json',
        REPO.parent/'最新要求/scope_guard.py',REPO.parent/'最新要求/scoring_rules_zh.txt',
        REPO/'scrpits/run_th_rag.sh',REPO/'scrpits/run_th_rag_gpu.sbatch']


def classify_original(value):
    if not isinstance(value,str) or not value.strip():return 'empty_or_nontext'
    text=value.strip()
    if text.startswith('[Error]'):return 'error_placeholder'
    if text.startswith('{'):return 'json_block'
    if len(text.split())==1:return 'one_word'
    if __import__('re').match(r'^(?:[*_\x60]*)(?:yes|no|consistent|inconsistent)\b',text,__import__('re').I):return 'answer_with_explanation_or_multiple_words'
    return 'short_phrase_or_explanation'


def _load_raw(record, run_dir):
    events=[e for e in record.get('requests') or [] if e.get('stage')=='final_answer']
    if not events:return None,None,'no_final_answer_request_event'
    event=events[-1];reference=event.get('reference')
    if not reference:return None,None,'missing_final_answer_request_reference'
    path=Path(reference)
    if not path.is_absolute():path=run_dir/path
    if not path.is_file():return None,path,'missing_raw_response_record'
    try:raw=json.loads(path.read_text())
    except (ValueError,OSError):return None,path,'unreadable_raw_response_record'
    if str(raw.get('object_id'))!=str(record['question_id']):return None,path,'raw_response_question_id_conflict'
    if event.get('request_hash') and event['request_hash']!=raw.get('request_hash'):return None,path,'raw_request_hash_conflict'
    return raw,path,None


def freeze(run_dir,out,workspace,rules_path,*,protocols_path=None,online_questions_path=None,
           protocol_text_path=None,old_scoring_field='final_answer',defer_native_score=False,progress=print):
    run_dir=Path(run_dir).resolve();out=Path(out).resolve();workspace=Path(workspace).resolve()
    if out.exists():raise FileExistsError(f'Choose a new reassessment directory; refusing to overwrite {out}')
    rules=json.loads(Path(rules_path).read_text());n=rules['denominator']
    native=run_dir/'evaluated/temporal583_eval_f1.json'
    if defer_native_score and native.exists():
        raise ValueError('Deferred native scoring requires a fresh run with no native score yet')
    query_path=Path(online_questions_path) if online_questions_path else workspace/'datasets/temporal583/online/queries.jsonl'
    pred_path=run_dir/'generated/temporal583_answers_short.json'
    queries=read_jsonl(query_path);predictions=json.loads(pred_path.read_text())
    if len(queries)!=n or len({q['question_id'] for q in queries})!=n:raise ValueError('Invalid online question IDs/count')
    if any(set(q)!={'question_id','query'} for q in queries):raise ValueError('Online protocol derivation must not receive Gold fields')
    by_id={p['question_id']:p for p in predictions};query_ids={q['question_id'] for q in queries}
    if len(by_id)!=len(predictions) or set(by_id)-query_ids:raise ValueError('Duplicate or unknown prediction IDs')
    manual={}
    if protocols_path:
        entries=read_jsonl(protocols_path);manual={p['question_id']:p for p in entries}
        if len(manual)!=len(entries) or set(manual)!=query_ids:raise ValueError('Question protocol override IDs must exactly match online inputs')
    out.mkdir(parents=True);protocols=[];frozen=[];raw_refs={};warnings=[]
    for index,q in enumerate(queries):
        qid=q['question_id'];query=q['query'];p=by_id.get(qid)
        protocol=manual.get(qid) or question_protocol(query,rules)
        if protocol['query']!=query:raise ValueError(f'Question protocol query mismatch: {qid}')
        if any(k in protocol for k in ('gold','answer','evidence_list')):raise ValueError('Gold fields forbidden in question protocols')
        protocol={**protocol,'question_id':qid,'protocol_id':rules['protocol_id']}
        protocols.append(protocol)
        if p is None:p={'question_id':qid,'query':query,'prediction_status':'MISSING'}
        if p['query']!=query:raise ValueError(f'Original prediction query mismatch: {qid}')
        old_status=p.get('prediction_status','MISSING');raw,path,error=_load_raw(p,run_dir)
        raw_status=raw.get('status') if raw else None
        raw_answer=raw.get('content') if raw else None
        finish=raw.get('finish_reason') if raw else None
        parse_status=old_status
        if old_status=='OK':
            parse_status=('MISSING_RECORD' if error else raw_status or 'MISSING_RECORD')
        if raw and old_status=='OK':
            response=raw.get('response')
            try:transport_content=response['choices'][0]['message'].get('content')
            except (TypeError,KeyError,IndexError):transport_content=None
            if transport_content is not None and transport_content!=raw_answer:
                parse_status='UNPARSED';error='raw_response_content_conflict'
        parsed=parse_reply(raw_answer,protocol,rules,status=parse_status,finish_reason=finish)
        if error and old_status=='OK':parsed['parse_reason']=error
        if path and path.is_file():raw_refs[str(path)]=sha(path)
        objects=p.get('ordered_delivered_evidence') or []
        context='\n\n'.join(obj.get('text','') for obj in objects)
        messages=(raw.get('request') or {}).get('messages',[]) if raw else []
        verified=bool(raw and isinstance(objects,list) and context and any(context in m.get('content','') for m in messages if isinstance(m.get('content'),str)))
        original_string=p.get(old_scoring_field)
        frozen.append(scrub({
            **{k:p.get(k) for k in ('method','run_id','corpus_profile','query','native_candidates','delivered_sources',
                'ordered_delivered_evidence','ordered_evidence_candidates','capacity_accounting','usage','latency',
                'retrieval_seconds','requests','request_reference','response_reference','evidence_delivery_state','evidence_sha256')},
            **parsed,'question_id':qid,'original_prediction_status':old_status,
            'original_scoring_field':old_scoring_field,'original_scoring_string':original_string,
            'original_result_field':p.get('result'),'original_string_class':classify_original(p.get('result')),
            'raw_response_ref':str(path) if path else None,'raw_sha256':sha(path) if path and path.is_file() else None,
            'raw_sha256_unit':'Complete original request/response record file bytes',
            'raw_content_sha256':hashlib.sha256(raw_answer.encode()).hexdigest() if isinstance(raw_answer,str) else None,
            'final_api_status':raw_status,'final_error_type':raw.get('error_type') if raw else None,
            'delivery_verified_against_raw_request':verified,
            'answer_location':{'source':'Original provider response message.content','selection_rule':parsed.get('parse_rule')},
            'question_protocol_ref':'question_protocols.jsonl','parsing_protocol':rules['protocol_id'],
        }))
        if progress and (index+1)%100==0:progress(f'冻结解析：{index+1}/{n}')
    write_json(out/'rules_frozen.json',rules);write_jsonl(out/'question_protocols.jsonl',protocols)
    write_jsonl(out/'predictions_frozen.jsonl',frozen)
    if defer_native_score:
        write_json(out/'results_raw.json',{'value':'PENDING_AFTER_FREEZE','reason':'Native evaluation must run after answer freeze'})
    elif native.is_file():shutil.copyfile(native,out/'results_raw.json')
    else:write_json(out/'results_raw.json',{'value':'NA','reason':'Original evaluation JSON missing'})
    before={'prediction_file':{'path':str(pred_path),'sha256':sha(pred_path)},
            'online_questions':{'path':str(query_path),'sha256':sha(query_path)},
            'original_score_file':{'path':str(native),'sha256':sha(native) if native.is_file() else None}}
    audit={'original_prediction_count':len(predictions),'online_question_count':n,
           'missing_prediction_ids':sorted(query_ids-set(by_id)),
           'duplicate_query_count_online':len(queries)-len({q['query'] for q in queries}),
           'original_result_classes':dict(Counter(x['original_string_class'] for x in frozen)),
           'original_scoring_field':old_scoring_field,
           'original_scoring_command':{'value':'NA','reason':'Exact executed shell command not captured; run.out records pipeline evaluation_f1 step'},
           'original_log':str(run_dir/'run.out'),'source_inputs':before}
    write_json(out/'input_audit.json',audit)
    artifacts=['rules_frozen.json','question_protocols.jsonl','predictions_frozen.jsonl','results_raw.json','input_audit.json']
    if defer_native_score:artifacts.remove('results_raw.json')
    freeze_manifest={'status':'FROZEN_BEFORE_GOLD','protocol_id':rules['protocol_id'],
                     'created_at':datetime.now().astimezone().isoformat(timespec='seconds'),
                     'run_dir':str(run_dir),'workspace':str(workspace),'gold_opened':False,
                     'deferred_native_scoring':defer_native_score,
                     'files':{name:sha(out/name) for name in artifacts},'source_inputs':before,
                     'raw_response_record_files':raw_refs,
                     'code_sha256':{str(path):sha(path) for path in source_files() if path.is_file()},
                     'question_protocol_override':str(protocols_path) if protocols_path else None,
                     'question_protocol_override_sha256':sha(protocols_path) if protocols_path else None}
    write_json(out/'freeze_manifest.json',freeze_manifest)
    return freeze_manifest


def _csv(path,rows,fieldnames=None):
    fields=list(fieldnames or dict.fromkeys(key for row in rows for key in row))
    with Path(path).open('w',encoding='utf-8-sig',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=fields);writer.writeheader()
        for row in rows:writer.writerow({k:json.dumps(v,ensure_ascii=False) if isinstance(v,(dict,list)) else v for k,v in row.items()})


def load_scoring_documents(path, run_dir, workspace, protocol_id):
    documents = read_jsonl(path)
    if protocol_id != 'thrag_temporal583_golddocunion305_v3':
        for doc in documents:
            if hashlib.sha256(doc['body'].encode()).hexdigest() != doc['body_sha256']:
                raise ValueError('Original corpus body hash changed')
        return documents

    plan = json.loads((run_dir / 'experiment_plan.json').read_text())
    profile = 'Temporal583-GoldDocUnion305-v3'
    scope_path = workspace / '最新要求/scope_manifest.json'
    receipt = plan['prepared_input_receipt']
    if (plan['profile'] != profile or receipt['profile'] != profile
            or sha(scope_path) != plan['scope_manifest_sha256']
            or sha(path) != receipt['sha256']['corpus_305.jsonl']):
        raise ValueError('Scoring scope or corpus differs from the verified V3 inputs')

    scope = json.loads(scope_path.read_text())
    expected = scope['documents']
    if scope['profile'] != profile or len(expected) != 305 or len(documents) != len(expected):
        raise ValueError('V3 scoring requires 305 documents in the frozen scope')
    for doc, ref in zip(documents, expected):
        if (doc['corpus_index'] != ref['corpus_index'] or doc['document_id'] != ref['document_id']
                or hashlib.sha256(doc['body'].encode()).hexdigest() != ref['body_sha256']
                or hashlib.sha256(doc['url'].encode()).hexdigest() != ref['url_sha256']):
            raise ValueError(f"Scoring document differs from the frozen V3 scope: {ref['corpus_index']}")
    return documents


def score(out, *, gold_path=None,official_questions=None,documents_path=None,
          protocol_text_path=None,progress=print):
    out=Path(out).resolve();manifest=json.loads((out/'freeze_manifest.json').read_text())
    if manifest['status']!='FROZEN_BEFORE_GOLD' or manifest['gold_opened'] is not False:raise ValueError('Missing Gold-blind freeze boundary')
    for name,digest in manifest['files'].items():
        if sha(out/name)!=digest:raise ValueError('Frozen artifact changed: '+name)
    for name,digest in manifest['code_sha256'].items():
        if sha(name)!=digest:raise ValueError('Frozen evaluation code changed: '+name)
    for name,digest in manifest['raw_response_record_files'].items():
        if sha(name)!=digest:raise ValueError('Original response changed: '+name)
    workspace=Path(manifest['workspace']);run_dir=Path(manifest['run_dir'])
    native_source=run_dir/'evaluated/temporal583_eval_f1.json'
    deferred_native=None
    if manifest.get('deferred_native_scoring'):
        if not native_source.is_file():raise ValueError('Run native evaluation after freeze and before score')
        deferred_native={'path':str(native_source),'sha256':sha(native_source),
                         'created_after_answer_freeze':True}
        shutil.copyfile(native_source,out/'results_raw.json')
    rules=json.loads((out/'rules_frozen.json').read_text());n=rules['denominator']
    frozen=read_jsonl(out/'predictions_frozen.jsonl');protocols={p['question_id']:p for p in read_jsonl(out/'question_protocols.jsonl')}
    documents_path=Path(documents_path) if documents_path else workspace/'datasets/temporal583/build/documents.jsonl'
    documents=load_scoring_documents(documents_path,run_dir,workspace,rules['protocol_id'])
    # The first and only Gold entry point, after frozen files/code/response hashes pass.
    gold_path=Path(gold_path) if gold_path else workspace/'datasets/temporal583/evaluation/gold.jsonl'
    gold=read_jsonl(gold_path)
    official_path=Path(official_questions) if official_questions else workspace/'datasets/temporal583/raw/MultiHopRAG.json'
    official=json.loads(official_path.read_text())
    selected={i:r for i,r in enumerate(official) if r.get('question_type')=='temporal_query'}
    if len(selected)!=n or {g['question_id'] for g in gold}!=set(selected):raise ValueError('Gold IDs do not match official original temporal row indices')
    for item in gold:
        original=selected[item['question_id']]
        if any(item.get(k)!=original.get(k) for k in ('query','answer','question_type','evidence_list')):raise ValueError('Prepared Gold differs from pinned official data')
    if progress:progress(f'冻结检查通过，开始离线评分：{n}题')
    scores,rows=score_frozen(frozen,gold,protocols,Path(__file__).parent/'judge_F1.py',n)
    native=json.loads((out/'results_raw.json').read_text())
    mapping={'exact_match':'exact_match','token_precision':'precision','token_recall':'recall','token_f1':'f1_score','contains_gold_accuracy':'accuracy'}
    scores['raw_fixed_583_comparison_to_archived']={key:{'recalculated':value,'archived':native.get(mapping[key],'NA'),
        'matches':abs(value-native[mapping[key]])<1e-12 if isinstance(native.get(mapping[key]),(int,float)) else 'NA'} for key,value in scores['raw_scoring_string_fixed_583'].items()}
    retrieval=evaluate_retrieval(frozen,gold,documents,rules['retrieval_k'])
    retrieval['efficiency']=evaluate_efficiency(frozen,run_dir,progress=progress)
    scores.update(protocol_id=rules['protocol_id'],freeze_manifest_sha256=sha(out/'freeze_manifest.json'),
                  raw_scores_file='results_raw.json',real_model_api_calls=0)
    write_json(out/'scores_583.json',scores);_csv(out/'per_question_scores.csv',rows)
    write_json(out/'retrieval_delivery_metrics.json',retrieval)
    reviews=[]
    score_rows={r['question_id']:r for r in rows}
    review_fields=('question_id','query','original_prediction_status','prediction_status','original_scoring_string','final_answer','parse_rule','parse_reason','recovered_format')
    for p in frozen:
        r=score_rows[p['question_id']]
        if p['prediction_status']!='OK' or p.get('recovered_format') or protocols[p['question_id']].get('requires_manual_review') or protocols[p['question_id']]['composite']:
            reviews.append({k:r.get(k) for k in review_fields})
    for qid in scores['macro_class_f1_diagnostic']['gold_outside_declared_options_question_ids']:
        reviews.append({'question_id':qid,'parse_reason':'gold_label_outside_question_declared_options_review_only'})
    _csv(out/'review_cases.csv',reviews,review_fields)
    snapshot=out/'scoring_code';snapshot.mkdir(exist_ok=True)
    for path in source_files():
        if path.is_file():
            try:relative=path.relative_to(REPO)
            except ValueError:relative=Path('_workspace')/path.name
            dest=snapshot/relative;dest.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(path,dest)
    protocol_file=Path(protocol_text_path) if protocol_text_path else REPO/'thrag_reassessment_protocol_zh.txt'
    if protocol_file.is_file():shutil.copyfile(protocol_file,snapshot/protocol_file.name)
    try:commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=REPO,text=True).strip()
    except (OSError,subprocess.CalledProcessError):commit='NA'
    for item in manifest['source_inputs'].values():
        if item['sha256'] is not None and sha(item['path'])!=item['sha256']:raise ValueError('Original input artifact changed during reassessment')
    outputs=['results_raw.json','predictions_frozen.jsonl','question_protocols.jsonl','scores_583.json','per_question_scores.csv',
             'retrieval_delivery_metrics.json','review_cases.csv','rules_frozen.json','freeze_manifest.json','input_audit.json']
    complete={'status':'COMPLETE_OFFLINE_REASSESSMENT','protocol_id':rules['protocol_id'],
              'protocol_text':str(protocol_file),'source_run':str(run_dir),
              'created_at':datetime.now().astimezone().isoformat(timespec='seconds'),'question_count':n,
              'original_artifacts_unchanged':True,'gold_accessed_after_freeze_only':True,'model_api_calls':0,
              'deferred_native_score':deferred_native,
              'git_base_commit':commit,'protocol_text_sha256':sha(protocol_file) if protocol_file.is_file() else None,
              'gold':{'path':str(gold_path),'sha256':sha(gold_path)},
              'official_questions':{'path':str(official_path),'sha256':sha(official_path)},
              'corpus':{'path':str(documents_path),'sha256':sha(documents_path)},
              'outputs':{name:sha(out/name) for name in outputs},'code_sha256':manifest['code_sha256'],
              'command':sys.argv,'notes':['Historical results are immutable; this is a separately versioned reassessment.',
                 'Rule/option derivation and answer extraction were frozen before scoring.',
                 'Semantic chain/TCA and unobservable costs are NA, not fabricated.']}
    write_json(out/'reassessment_manifest.json',complete)
    return complete,scores


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir',type=Path,required=True)
    parser.add_argument('--output-dir',type=Path)
    parser.add_argument('--workspace',type=Path,default=REPO.parent)
    parser.add_argument('--rules',type=Path,default=Path(__file__).parent/'reassessment_rules_v1.json')
    parser.add_argument('--question-protocols',type=Path,help='Optional query-only protocol review file, frozen before Gold')
    parser.add_argument('--original-scoring-field',choices=['final_answer','result'],default='final_answer')
    parser.add_argument('--defer-native-score',action='store_true',
                        help='Freeze fresh answers before native evaluation; run evaluation_f1 before phase score')
    parser.add_argument('--phase',choices=['freeze','score','all'],default='all')
    args=parser.parse_args(argv);out=args.output_dir or args.run_dir/'evaluated/reassessment_v1'
    if args.defer_native_score and args.phase!='freeze':parser.error('--defer-native-score requires --phase freeze')
    with patch('socket.socket.connect',side_effect=RuntimeError('Network disabled during offline reassessment')), \
         patch('socket.create_connection',side_effect=RuntimeError('Network disabled during offline reassessment')):
        if args.phase in {'freeze','all'}:freeze(args.run_dir,out,args.workspace,args.rules,protocols_path=args.question_protocols,old_scoring_field=args.original_scoring_field,defer_native_score=args.defer_native_score)
        if args.phase in {'score','all'}:
            manifest,scores=score(out)
            print(json.dumps({'output_directory':str(out),'status':manifest['status'],'scores':scores['main'],
                              'counts':scores['counts'],'model_api_calls':0},ensure_ascii=False,indent=2))
        else:print(f'Parsed predictions frozen without opening Gold: {out}')


if __name__=='__main__':main()
