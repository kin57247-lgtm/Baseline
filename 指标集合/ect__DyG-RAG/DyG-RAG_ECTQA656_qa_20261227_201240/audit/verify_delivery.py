"""Offline ECT-QA handoff audit. Standard library only, Python 3.10+."""
from pathlib import Path
from collections import Counter
import json
import hashlib
import sys

root = Path(__file__).resolve().parents[1]
def read(p):
    with p.open(encoding='utf-8-sig') as f: return json.load(f)
def rows(p):
    with p.open(encoding='utf-8-sig') as f:
        for line in f: yield json.loads(line)
def sha(p):
    h = hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda: f.read(1024*1024), b''): h.update(b)
    return h.hexdigest()
def digest(s): return hashlib.sha256(s.encode('utf8')).hexdigest()
def check(ok,msg):
    if not ok: raise ValueError(msg)
def manifest(path,original=False):
    seen=set()
    for line in path.read_text(encoding='utf8').splitlines():
        h,rel=line.split('  ',1)
        p=(root if original else path.parent)/rel
        if original and rel=='run.json': p=root/'audit/original_run.json'
        check(p.resolve().is_relative_to(root.resolve()) and rel not in seen and sha(p)==h,rel)
        seen.add(rel)
    return len(seen)

def audit():
    run=read(root/'run.json')
    task=run['task_id']
    prov=root/'provenance'
    inputs=prov/'input'
    build=prov/'build'
    bm=read(build/'run.json')
    rel=run['release']
    check(sha(root/'results.jsonl')==run['results_sha256'],'results')
    check(sha(inputs/'manifest.json')==rel['manifest_sha256'],'input manifest')
    for f,h in rel['input_sha256'].items(): check(sha(inputs/f)==h,f)
    for f,h in run['index_sha256'].items(): check(sha(build/'index'/f)==h,f)
    check(sha(root/'code/code_sha256.json')==rel['code_sha256'],'code manifest')
    for f,h in read(root/'code/code_sha256.json').items(): check(sha(root/'code/code'/f)==h,f)
    check(sha(root/'code/graphrag.diff')==rel['patch_sha256'],'patch')
    check(sha(root/'ledger/build.jsonl')==bm['ledger_sha256'],'build ledger')
    data=inputs/'data/ect384'
    docs={x['document_id']:x['text'] for x in rows(data/'documents.jsonl')}
    windows={x['chunk_id']:x for x in rows(data/'windows.jsonl')}
    queries=list(rows(data/'queries.jsonl'))
    check((len(docs),len(windows),len(queries))==(384,697,656),'inputs')
    wh={}
    for k,w in windows.items():
        check(docs[w['document_id']][w['start']:w['end']]==w['text'],k)
        wh[k]=dict(document_id=w['document_id'],chunk_id=k,start=w['start'],end=w['end'],source_sha256=digest(w['text']))
    ids=set()
    tokens=Counter()
    missing=Counter()
    counts=Counter()
    def attempt(r,stage):
        ident=r['client_request_id']
        check(ident and ident not in ids,ident)
        ids.add(ident)
        request=r['request']
        check(set(request)=={'body','url'} and request['url'].startswith('https://') and
              '?' not in request['url'] and '@' not in request['url'],ident)
        check(digest(json.dumps(request,ensure_ascii=False,sort_keys=True))==r['request_sha256'],ident)
        counts[stage]+=1
        if r.get('usage') is None: missing[stage]+=1
        else: tokens[stage]+=r['usage']['total_tokens']
    initial={}
    extra=set()
    for r in rows(root/'ledger/build.jsonl'):
        k=r['window']
        if r['request']['body']['model']==bm['base_model']:
            attempt(r,'GLM')
            check(k not in initial and k in windows,k)
            initial[k]=r
        else:
            attempt(r,'Terra_build')
            old=initial[k]
            check(old['status']=='refusal' and old['client_request_id']==r['glm_request_id'] and
                  old['request']['body']['messages']==r['request']['body']['messages'] and
                  r['status']=='success' and k not in extra,k)
            extra.add(k)
    check(len(initial)==697 and len(extra)==13 and extra=={k for k,r in initial.items() if r['status']=='refusal'},'mixed build')
    retries=[]
    reasons=Counter()
    statuses=Counter()
    units=Counter()
    maxes=Counter()
    sample={}
    observed=set()
    delivered_docs=set()
    for i,(q,r) in enumerate(zip(queries,rows(root/'results.jsonl'),strict=True),1):
        key=q['query_id']
        check(r['task_id']==task and r['query_id']==key and r['question']==q['question'] and key not in observed,key)
        observed.add(key)
        statuses[r['status']]+=1
        trace=read(prov/f'{i:04d}.json')
        check(trace['query']==q['question'],key)
        refs=r['ledger_refs']
        check(refs[-1]==r['ledger_ref'] and len(refs)==len(trace['request_ids']),key)
        rec=read(root/'records'/f"{run['run_id']}_record_{i:04d}.json")
        check(rec['result']==r and rec['trace_sha256']==sha(prov/f'{i:04d}.json'),key)
        num=Counter()
        last={}
        for ref,rid,h in zip(refs,trace['request_ids'],rec['receipt_sha256'],strict=True):
            check(ref.startswith('ledger/') and (root/ref).resolve().parent==root/'ledger' and sha(root/ref)==h,key)
            a=read(root/ref)
            role=a['role']
            attempt(a,role)
            num[role]+=1
            check(a['query_id']==key and rid==a['client_request_id'] and a['attempt']==num[role],key)
            if role in last:
                old=last[role]
                check(old['status'] in ('NO_RECEIPT','FAILED') and old['request_sha256']==a['request_sha256'],key)
                retries.append(dict(query_id=key,role=role,prior_error=old['error'],attempt=a['attempt'],ledger_ref=ref))
            last[role]=a
            check({k:v for k,v in a['request']['body'].items() if k!='messages'}==run['request_params'][role],key)
        check(list(last)==['query_keywords','final_answer_or_global_reduce'] and all(v['status']=='OK' for v in last.values()),key)
        raw=json.loads(a['provider_response'])['choices'][0]['message']['content']
        check(raw==a['visible_content']==r['raw_response']==r['answer'] and a['usage']==r['usage'],key)
        context=r['answer_context']
        prompt=a['request']['body']['messages'][r['context_message_index']]['content']
        check(digest(context)==r['context_sha256'] and prompt[r['message_start']:r['message_end']]==context,key)
        for k in ('evidence_tokens','answer_request_tokens'):
            maxes[k]=max(maxes[k],trace[k])
        check(trace['evidence_tokens']<=65536 and trace['answer_request_tokens']==a['input_proxy_tokens']<=81920,key)
        events={e['id']:e for e in trace['final_events']}
        check([u['unit_id'] for u in r['ranked']]==[e['window_id'] for e in trace['native_source_ranking']],key)
        for field in ('ranked','delivered'):
            end=0
            for j,u in enumerate(r[field],1):
                check(u['rank']==j and u['sources'] and all(s==wh[s['chunk_id']] for s in u['sources']),key)
                if field=='ranked':
                    check(u['score']==trace['native_source_ranking'][j-1]['event_frequency'],key)
                    continue
                check(end<=u['context_start']<u['context_end']<=len(context) and
                      context[u['context_start']:u['context_end']]==u['text'],key)
                end=u['context_end']
                units[u['kind']]+=1
                delivered_docs.update(s['document_id'] for s in u['sources'])
                if len(u['sources'])>1: sample.setdefault('multiple_sources',key)
                if u['kind']=='event':
                    e=events[u['unit_id']]
                    check(u['text'].endswith(e['sentence']) and
                          set(e['source_id'].split('<SEP>'))=={s['chunk_id'] for s in u['sources']},key)
                else:
                    check(u['kind']=='chunk' and u['text'].endswith(windows[u['unit_id']]['text'].strip()),key)
        if not r['delivered']: sample.setdefault('empty',key)
        if any(v in (None,'static') for v in trace['time_constraints'].values()): sample.setdefault('open_time',key)
        for item in trace['capacity_drops']:
            reasons[item['reason']]+=1
            sample.setdefault(item['reason'],key)
    check(len(ids)==710+run['online_attempts'] and len(observed)==656,'totals')
    check(sum(counts.values())==len(ids) and counts['query_keywords']+counts['final_answer_or_global_reduce']
          ==len(list((root/'ledger').glob('*.json'))),'online ledger')
    return dict(task_id=task, run_id=run['run_id'], statuses=dict(statuses), attempts=dict(counts),
                known_tokens=dict(tokens), missing_usage=dict(missing), total_known_tokens=sum(tokens.values()),
                total_attempts=len(ids), retries=retries, max_proxy_tokens=dict(maxes),
                delivered_units=dict(units), unique_delivered_documents=len(delivered_docs),
                capacity_drops=dict(reasons), examples=sample)

if __name__=='__main__':
    if sys.flags.optimize: raise SystemExit('Use python -B audit/verify_delivery.py')
    print('Package hashes', manifest(root/'checksums.sha256'))
    print('Original QA hashes', manifest(root/'audit/original_checksums.sha256',True))
    print('Mixed graph hashes', manifest(root/'provenance/build/SHA256SUMS.txt'))
    report=audit()
    check(report==read(root/'audit/report.json'),'Audit report mismatch')
    print('PASS',report['statuses'],report['attempts'])
