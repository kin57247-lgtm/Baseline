"""Run from anywhere with Python 3.10+ after extracting the submission."""
import hashlib
import json
from pathlib import Path
from collections import Counter

root = Path(__file__).resolve().parent

def check(condition, label):
    if not condition:
        raise ValueError(label)

def sha(data):
    return hashlib.sha256(data).hexdigest()

def read(path):
    return json.loads((root/path).read_bytes())

def records(path):
    with (root/path).open(encoding='utf8') as f:
        for line in f:
            yield json.loads(line)

def main():
    sums = (root/'checksums.sha256').read_text(encoding='utf8').splitlines()
    for entry in sums:
        expected, name = entry.split('  ',1)
        digest = hashlib.sha256()
        with (root/name).open('rb') as f:
            for chunk in iter(lambda:f.read(1048576),b''):
                digest.update(chunk)
        check(digest.hexdigest()==expected,name)
    print('File checksums OK',len(sums))
    run = read('run.json')
    questions = list(records('provenance/queries.jsonl'))
    docs = read('provenance/graph/kv_store_full_docs.json')
    chunks = read('provenance/graph/kv_store_text_chunks.json')
    check((len(docs),len(chunks),len(questions))==(384,697,656),'size')
    for cid,w in chunks.items():
        text = docs[w['document_id']]['content'][w['start']:w['end']]
        check(text==w['content'] and w['source_sha256']==sha(text.encode()),cid)
    attempts = {a['ref']:a for a in records('ledger/attempts.jsonl')}
    check(len(attempts)==read('costs.json')['groups']['total']['records'],'attempts')
    for a in records('provenance/summary_sources.jsonl'):
        check(a['ledger_ref'] in attempts and set(a['source_ids'])<=chunks.keys(),a['item'])
    counts = Counter()
    for q,row in zip(questions,records('results.jsonl'),strict=True):
        qid=q['query_id']
        check(row['task_id']==run['task_id'] and row['query_id']==qid and row['question']==q['question'],qid)
        trace=read(row['ledger_ref'])
        check(trace['query_id']==qid and all(a['ref'] in attempts for a in trace['calls']),qid)
        reply=read(trace['calls'][-1]['ref'])
        ctx=row['answer_context']
        check(reply['sample']==qid and reply['content']==row['raw_response'] and
              ctx in reply['body']['messages'][0]['content'] and sha(ctx.encode())==row['context_sha256'],qid)
        for i,u in enumerate(row['delivered'],1):
            check(i==u['rank'] and 0<=u['context_start']<u['context_end']<=len(ctx)
                  and ctx[u['context_start']:u['context_end']]==u['text'],qid)
            for src in u['sources']:
                w=chunks[src['chunk_id']]
                check(all(src[k]==w[k] for k in ('start','end','source_sha256','document_id')),qid)
        counts[row['status']]+=1
    check(counts==run['counts'],'counts')
    print('ECT coverage, evidence and responses OK',dict(counts))

if __name__=='__main__':
    main()
