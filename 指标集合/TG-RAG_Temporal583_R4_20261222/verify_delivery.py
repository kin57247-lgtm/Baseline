"""Offline audit of the TG-RAG Temporal583 delivery. Python 3.10+."""
from pathlib import Path
import argparse, csv, hashlib, json, runpy, sys
from collections import Counter

sys.dont_write_bytecode = True
root = Path(__file__).resolve().parent

def check(ok, msg):
    if not ok:
        raise ValueError(str(msg))

def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def obj(p):
    return json.loads(p.read_text(encoding='utf-8-sig'))

def lines(p):
    with p.open(encoding='utf-8-sig') as stream:
        for line in stream:
            yield json.loads(line)

def keyed(p, key='query_id', count=583):
    rows=list(lines(p))
    data={str(x[key]):x for x in rows}
    check(len(data)==len(rows)==count,p)
    return data

def csvrows(p):
    with p.open(encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream))

def validate():
    parser=argparse.ArgumentParser()
    parser.add_argument('--handoff',type=Path,help='Optional original handoff root for rescoring after both freezes pass')
    args=parser.parse_args()
    files=obj(root/'SHA256.json')
    for name,digest in files.items():
        p=(root/name).resolve()
        check(p.is_relative_to(root) and sha(p)==digest,name)
    print('SHA256 OK',len(files))
    a=root/'audit'
    ref=root/'protocol'
    template=obj(ref/'return_template.json')
    info=obj(root/'delivery.json')
    v1,v2=[root/info[k] for k in ('original','candidate')]
    cfg=obj(v2/'resolved_config.json')
    lock=obj(a/'build_freeze.json')
    for name,digest in lock['hashes'].items():
        if not name.startswith('evaluation/'):
            check(sha(ref/name)==digest,name)
    data=ref/'data/temporal305'
    questions=keyed(data/'queries.jsonl')
    docs=keyed(data/'documents.jsonl','document_id',305)
    windows=keyed(data/'windows.jsonl','chunk_id',381)
    spans={k:[] for k in docs}
    for w in windows.values():
        did=w['document_id']
        check(docs[did]['text'][w['start']:w['end']]==w['text'],w['chunk_id'])
        spans[did].append((w['start'],w['end']))
    for did,parts in spans.items():
        end=0
        for lo,hi in sorted(parts):
            check(lo<=end and hi>lo,did)
            end=max(end,hi)
        check(end==len(docs[did]['text']),did)
    print('Source documents and fixed windows OK',len(docs),len(windows))
    for run,src in [(v1,a/'parser_v1.py'),(v2,v2/'r4_replay/parser_v2.py')]:
        manifest=obj(run/'run_manifest.json')
        freeze=obj(run/'predictions_frozen.json')
        check(freeze['labels_read'] is False and freeze['status']=='PREDICTIONS_FROZEN',run.name)
        for name in template['required_per_run']:
            check((run/name).is_file() and (run/name).stat().st_size>0,name)
        for group in [freeze['sha256'],manifest['sha256'],manifest.get('scores_sha256',{})]:
            for k,h in group.items():
                check(sha(run/k)==h,k)
        check(sha(src)==freeze['parser_sha256'],src)
        parse=runpy.run_path(str(src))['parse']
        raw=keyed(run/'raw_predictions.jsonl')
        final=keyed(run/'final_answers_with_spans.jsonl')
        check(raw.keys()==final.keys()==questions.keys(),run)
        for i,x in raw.items():
            y=final[i]
            check(set(template['final_answer_fields'])<=y.keys(),i)
            check(x['raw_response_id']==y['raw_response_id'] and x['raw_response']==y['raw_response'] and x['question']==questions[i]['question'],i)
            prediction=parse(x['question'],x['raw_response'])
            check(all(y[k]==val for k,val in prediction.items()),'Parser drift '+i)
            for key,left,right in [('final_answer','start','end'),('abstention_text','abstention_start','abstention_end')]:
                if y.get(key):
                    check(0<=y[left]<y[right]<=len(x['raw_response']) and x['raw_response'][y[left]:y[right]]==y[key],i)
        sc=obj(run/'scores.json')
        rows=csvrows(run/'per_question_scores.csv')
        check(len(rows)==sc['denominator']==len(sc['per_question'])==583 and {str(r['query_id']) for r in rows}==questions.keys(),run)
        check(Counter(x['status'] for x in final.values())==sc['statuses'],run)
        for k,value in sc['Common_percent'].items():
            check(abs(sum(float(r[k]) for r in rows)*100/583-value)<1e-8,k)
        check(sum(int(r['Accuracy_contains_gold']) for r in rows)==sc['Common_correct_contains_gold'],run)
        print(run.name,'16 files, parser, spans and scores OK',sc['Common_correct_contains_gold'],'/ 583')
    for name in cfg['offline_replay']['unchanged_files']:
        check(sha(v1/name)==sha(v2/name),name)
    check(sha(v1/'predictions_frozen.json')==obj(v2/'parser_freeze.json')['parent_freeze_sha256'],'parent')
    params=keyed(a/'query_runtime.jsonl')
    native=keyed(v2/'native_ranking.jsonl')
    delivered=keyed(v2/'delivered_evidence.jsonl')
    capacity=keyed(v2/'capacity_drops.jsonl')
    def trace(part):
        win=windows[part['window_id']]
        check(all(win[k]==part[k] for k in ('document_id','start','end')),part['window_id'])
        return win['text']
    for i in questions:
        check(params[i]['query_param']==cfg['query_param'],i)
        for x,field in ((native[i],'native_source_ranking'),(delivered[i],'evidence')):
            check(list(dict.fromkeys(item['document_id'] for item in x[field]))==x['document_ids'],i)
            for item in x[field]:
                text=trace(item)
                if field=='evidence':
                    check(x['context'][item['context_start']:item['context_end']]==item['text']==text,i)
        check(capacity[i]['request_proxy_tokens']<=81920 and capacity[i]['evidence_proxy_tokens']<=65536,i)
    prompts=obj(v2/'prompt_manifest.json')
    check(all(set(template['prompt_manifest_fields'])<=x.keys() for x in prompts),'prompt fields')
    templates={x['role']:x['template_sha256'] for x in prompts}
    stages=Counter()
    successful=Counter()
    seen=set()
    for row in lines(v2/'request_ledger.jsonl'):
        stage=row['stage']
        stages[stage]+=1
        body=row['body']
        spec=cfg['common']['model_roles'][stage]
        attempt=row.get('attempt_id',row['id'])
        check(row['receipt'] and attempt not in seen and templates[row['template']]==row['template_sha256'],row['id'])
        seen.add(attempt)
        check(row['url']==spec['chat_completions_url'] and all(body[k]==spec[k] for k in ('n','stream','model','reasoning_effort')),row['id'])
        if stage=='build':
            check(body['max_tokens']==65536 and body['thinking']=={'type':'enabled'},row['id'])
        else:
            answer=row['template']=='local_rag_response'
            check(body['max_completion_tokens']==(65536 if answer else 32768) and not set(body).intersection({'temperature','top_p','thinking','max_tokens'}),row['id'])
            i=str(row['query_id'])
            check(row['id'] in raw[i]['request_ids'],i)
            if row['state']=='SUCCESS':
                successful[i,row['template']]+=1
                if answer:
                    check(row['content']==raw[i]['raw_response'] and any(delivered[i]['context'] in m['content'] for m in body['messages']),i)
    check(stages=={'build':880,'online':1760} and len(successful)==1749 and all(x==1 for x in successful.values()),stages)
    print('Query parameters, evidence, request bodies and receipts OK',dict(stages))
    if args.handoff:
        package=args.handoff.resolve()
        label='evaluation/temporal583_labels.jsonl'
        check(sha(package/'manifest.json')==lock['manifest_sha256'],'handoff manifest')
        check(sha(package/label)==lock['hashes'][label],'label hash')
        check(sha(ref/'score_answers.py')==obj(package/'manifest.json')['files']['score_answers.py']['sha256'],'scorer')
        scorer=runpy.run_path(str(ref/'score_answers.py'))['score']
        for run in [v1,v2]:
            scores=obj(run/'scores.json')
            expected=scorer(package,'Temporal583',run/'final_answers_with_spans.jsonl')
            check(all(scores[k]==v for k,v in expected.items()),run.name)
        print('Official offline rescoring OK for both runs')
    else:
        print('No labels accessed. Add --handoff PATH for official rescoring.')
    print('PASS | Integrity only. Protocol exceptions remain documented in delivery.json.')

if __name__=='__main__':
    validate()
