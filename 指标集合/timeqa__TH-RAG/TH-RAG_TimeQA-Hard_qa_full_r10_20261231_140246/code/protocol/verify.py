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
    check(len(tasks)==len(c['tasks'])==8 and sum(t['questions'] for t in tasks.values())==20904,'task scope')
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
        check(name=='timeqa3159' and (len(docs),len(wins),len(qs))==(3159,3324,2613),'scope')
        check(list(docs)==['timeqa:'+str(i) for i in range(3159)],'document order')
        check(all(set(d)=={'text','document_id','text_sha256','title'} for d in docs.values()),'document fields')
        check(all(set(w)=={'text','chunk_id','document_id','start','end'} for w in wins.values()),'window fields')
        check(all(set(q)=={'query_id','question'} and q['query_id'].startswith('timeqa:dyg:query:') for q in qs.values()),'only ID and text')
        original=[int(k.split(':')[-1]) for k in qs]
        check(original==sorted(set(original)) and original[0]==0 and original[-1]==3077,'original IDs')
        projected=[q['question'] for q in qs.values()]
        check(len(set(projected))==2611 and sha(json.dumps(projected,ensure_ascii=False,separators=(',',':')).encode())==c['source']['public_questions_projection_sha256'],'question projection')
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
    order=list(qs)
    seen=set()
    counts=collections.Counter()
    for expected,row in enumerate(rows(path)):
        check(expected<len(qs) and row['query_id']==order[expected],'query position '+str(expected))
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
        if not row['ranked']:check(row.get('no_ranking_reason'),('explain empty ranking',key))
        if not row['delivered']:check(row.get('no_delivery_reason'),('explain empty evidence',key))
        check((isinstance(row['answer_items'],list) and all(isinstance(x,str)for x in row['answer_items'])) or row['answer_items'] is None,key)
    check(seen==set(qs),('missing rows',len(set(qs)-seen)))
    print('ROW CHECK',task['task_id'],dict(counts))
    if counts['FAILED'] or counts['NO_RECEIPT']:raise SystemExit('INCOMPLETE: keep ledger and resolve under authorization')
if __name__=='__main__':
    tasks,data=verify()
    print('INPUT OK',len(tasks),'tasks')
    if len(sys.argv)==3:
        task=tasks[sys.argv[1]]
        validate(task,data[task['dataset']],Path(sys.argv[2]))
    elif len(sys.argv)!=1:raise SystemExit(__doc__)
