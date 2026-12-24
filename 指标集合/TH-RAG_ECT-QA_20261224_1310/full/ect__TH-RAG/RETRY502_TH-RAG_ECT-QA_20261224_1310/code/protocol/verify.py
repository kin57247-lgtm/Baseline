"""Run Python 3.10+ verify.py [task_id path/to/results.jsonl]. No third-party dependencies."""
from pathlib import Path
import json,hashlib,sys,collections,csv
here=Path(__file__).resolve().parent
def check(ok,why):
    if not ok:raise ValueError(why)
def sha(b):return hashlib.sha256(b).hexdigest()
def load(p):return json.loads(p.read_bytes())
def rows(p):
    with p.open(encoding='utf-8-sig') as f:
        for line in f:
            if line.strip():yield json.loads(line)
def keyed(p,key):
    out={}
    for x in rows(p):
        k=x[key]
        check(isinstance(k,str) and k and k not in out,('id',k))
        out[k]=x
    return out
def verify():
    for file,h in load(here/'manifest.json').items():
        check(sha((here/file).read_bytes())==h,('hash',file))
    c=load(here/'config.json')
    tasks={t['task_id']:t for t in c['tasks']}
    check(len(tasks)==len(c['tasks'])==10 and sum(t['questions'] for t in tasks.values())==5760,'task scope')
    with (here/'tasks.csv').open(encoding='utf-8-sig',newline='') as f:
        check(list(csv.DictReader(f))==[{k:str(v) for k,v in t.items()} for t in c['tasks']],'task CSV')
    data={}
    for name,spec in c['datasets'].items():
        d=here/'data'/name
        docs=keyed(d/'documents.jsonl','document_id')
        wins=keyed(d/'windows.jsonl','chunk_id')
        qs=keyed(d/'queries.jsonl','query_id')
        check(spec==dict(documents=len(docs),windows=len(wins),queries=len(qs)),name)
        check(all(set(q)<={'question_id','query_id','question'} and q['question'].strip() for q in qs.values()),'query schema')
        end=collections.defaultdict(int)
        for w in sorted(wins.values(),key=lambda w:w['start']):
            k=w['document_id'];a=w['start'];b=w['end']
            check(0<=a<=end[k] and a<b<=len(docs[k]['text']) and docs[k]['text'][a:b]==w['text'],w['chunk_id'])
            end[k]=max(end[k],b)
        for k,x in docs.items():
            check(sha(x['text'].encode())==x['text_sha256'] and end[k]==len(x['text']),k)
        print(name,len(docs),len(wins),len(qs))
        data[name]=(docs,wins,qs)
    for task in tasks.values():
        check(task['method'] in c['methods'] and len(data[task['dataset']][2])==task['questions'],'config')
    return tasks,data
def validate(task,data,path):
    docs,wins,qs=data
    seen=set()
    counts=collections.Counter()
    for row in rows(path):
        key=row['query_id']
        check(key in qs and key not in seen and row['task_id']==task['task_id'],('row',key))
        seen.add(key)
        status=row['status']
        check(status in ('OK','ABSTAIN','FAILED','NO_RECEIPT'),key)
        counts[status]+=1
        check(isinstance(row['raw_response'],str) and isinstance(row['answer'],str),key)
        if status in ('OK','ABSTAIN'):check(row['raw_response'].strip() and row['answer'].strip(),('empty',key))
        else:check(row.get('error') and not row['answer'],('failure',key))
        check(row['question']==qs[key]['question'] and row['ledger_ref'],key)
        check(isinstance(row['answer_context'],str) and sha(row['answer_context'].encode())==row['context_sha256'],('context',key))
        for field in ('ranked','delivered'):
            check(isinstance(row[field],list),field)
            for i,item in enumerate(row[field],1):
                check(item['rank']==i and item['unit_id'] and item['kind'],(field,key,i))
                check(isinstance(item['sources'],list) and (item['sources'] or item.get('unmapped_reason')),('source',key))
                for src in item['sources']:
                    k=src['document_id'];w=wins[src['chunk_id']]
                    a=src['start'];b=src['end']
                    check(w['document_id']==k and w['start']<=a<b<=w['end'],('offset',key))
                    check(sha(docs[k]['text'][a:b].encode())==src['source_sha256'],('slice',key))
                if field=='delivered':
                    a=item['context_start'];b=item['context_end']
                    check(0<=a<b<=len(row['answer_context']) and row['answer_context'][a:b]==item['text'],('delivery',key))
        if not row['delivered']:check(row.get('no_delivery_reason'),('explain empty evidence',key))
        check(isinstance(row['answer_items'],list) or row['answer_items'] is None,key)
    check(seen==set(qs),('missing rows',len(set(qs)-seen)))
    print('ROW CHECK',task['task_id'],dict(counts))
if __name__=='__main__':
    tasks,data=verify()
    print('INPUT OK',len(tasks),'tasks')
    if len(sys.argv)==3:
        task=tasks[sys.argv[1]]
        validate(task,data[task['dataset']],Path(sys.argv[2]))
    elif len(sys.argv)!=1:raise SystemExit(__doc__)
