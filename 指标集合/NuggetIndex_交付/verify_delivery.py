from pathlib import Path
from hashlib import sha256
import json,sqlite3,sys,runpy
from contextlib import closing
root=Path(__file__).resolve().parent
if len(sys.argv)>1:
    v=runpy.run_path(str(Path(sys.argv[1])/'verify.py'))
    tasks,data=v['verify']()
for task in sorted(root.glob('*__NuggetIndex')):
    for line in (task/'checksums.sha256').read_text('utf8').splitlines():
        h,n=line.split('  ',1)
        if sha256((task/n).read_bytes()).hexdigest()!=h: raise ValueError(n)
    qa,=task.glob('*_qa_full_*')
    report=json.loads((qa/'run.json').read_bytes())
    build=task/report['build_run']
    db,=build.glob('*_index.sqlite')
    if sha256(db.read_bytes()).hexdigest()!=report['index_sha256']: raise ValueError(db)
    with closing(sqlite3.connect(db.resolve().as_uri()+'?mode=ro&immutable=1',uri=True)) as conn:
        if conn.execute('pragma quick_check').fetchone()!=('ok',): raise ValueError(db)
    rows=qa/'results.jsonl'
    seen=set()
    with rows.open(encoding='utf8') as f:
        for line in f:
            row=json.loads(line)
            qid=row['query_id']
            a=json.loads((qa/row['ledger_ref']).read_bytes())
            trace=json.loads((qa/row['trace_ref']).read_bytes())
            if not (qid not in seen and qid==trace['query_id']==a['query_id'] and
                    a['raw_response']==row['raw_response'] and a['request_hash']==row['request_hash']
                    and all((task/ref).is_file() for ref in row['attempt_refs'])): raise ValueError(qid)
            seen.add(qid)
    if len(seen)!=sum(report['counts'].values()): raise ValueError(task)
    if len(sys.argv)>1:
        spec=tasks[task.name]
        v['validate'](spec,data[spec['dataset']],rows)
    print(task.name,len(seen),'OK',flush=True)
