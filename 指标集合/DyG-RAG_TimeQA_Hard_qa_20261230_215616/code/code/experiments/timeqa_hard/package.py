"""Verify one frozen run and create two archives with a common extraction root."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import subprocess
import sys
from zipfile import ZipFile, ZIP_DEFLATED

from .inputs import C, HAND, REPO, manifest, require, sha, read
from .run_qa_timeqa_hard import ROOT, PREFIX, output
from .usage import all_rows


def verify(run):
    require(run.parent==ROOT.resolve() and run.name.startswith(PREFIX),'Wrong run')
    meta=read(run/'run.json')
    require(meta['run_id']==run.name and meta['task_id']==C['task_id'] and
            meta['protocol']==C['protocol'] and meta['status'] in ('completed','completed_with_failures')
            and meta['structure_verified'] and meta['results_sha256']==sha(run/'results.jsonl'),'Not frozen')
    hashes={}
    for line in (run/'checksums.sha256').read_text(encoding='utf8').splitlines():
        h,name=line.split('  ',1)
        p=run/name
        require(p.resolve().is_relative_to(run) and not p.is_symlink() and sha(p)==h,name)
        hashes[name]=h
    require(sha(HAND/'verify.py')==manifest()['verify.py'],'Verifier changed')
    result=subprocess.run([sys.executable,'-B','-X','utf8',str(HAND/'verify.py'),C['task_id'],
                           str(run/'results.jsonl')],capture_output=True)
    text=(result.stdout+result.stderr).decode('utf8')
    require('ROW CHECK' in text and ((result.returncode==0 and meta['verified']) or
            ('INCOMPLETE: keep ledger' in text and not meta['verified'])),text)
    print(text)
    with (run/'usage.csv').open(encoding='utf8',newline='') as f:
        usage=list(csv.DictReader(f))
    unique=set()
    for r,u in zip(all_rows(run),usage,strict=True):
        req=r['request']
        body=req['body']
        require(set(req)=={'url','body'} and req['url'] in
                [C['common']['model_roles'][k]['chat_completions_url'] for k in ('build','online')]
                and set(body)<=set('model messages reasoning_effort n stream max_completion_tokens response_format temperature max_tokens thinking'.split()),'Unexpected transport fields')
        h=hashlib.sha256(json.dumps(req,ensure_ascii=False,sort_keys=True).encode()).hexdigest()
        require(r['client_request_id']==u['request_id'] and u['request_id'] not in unique
                and r['request_sha256']==h==u['request_sha256'],'Ledger mismatch')
        unique.add(u['request_id'])
    return hashes


def package(run):
    hashes=verify(run)
    prefix=Path(C['task_id'])/run.name
    parent=REPO/'delivery'/C['task_id']/run.name
    parent.mkdir(parents=True,exist_ok=False)
    first=['run.json','results.jsonl','costs.json','usage.csv','verification.txt',
           output(run,'failures.json').name,output(run,'metrics.json').name]
    second=[]
    skipped={'provenance/build/index/kv_store_full_docs.json','provenance/build/index/kv_store_text_chunks.json'}
    for name in hashes:
        if name in skipped or not name.startswith(('ledger/','code/','provenance/')):
            continue
        p=Path(name)
        require(not any(part.startswith('.') for part in p.parts)
                and p.suffix in ('.py','.ps1','.md','.txt','.diff','.json','.jsonl','.sha256','.graphml'),name)
        second.append(name)
    require(all(n in hashes for n in [*first,*skipped]) and 'ledger/build.jsonl' in second,'Missing files')
    checks=''.join(hashes[n]+'  '+n+'\n' for n in sorted(first+second))
    restore=('Extract both ZIP files to the same empty directory. Run folder: '+prefix.as_posix()+'\n'
             'Verify checksums.sha256 from inside that folder. See code/reproduce.md.\n'
             'Fixed corpus stores omitted. Restore from the original handoff using the fixed-window adapter.\n'
             'SHA-256 of the omitted stores:\n'+''.join(hashes[n]+'  '+n+'\n' for n in sorted(skipped)))
    for filename,files in [('01_results.zip',first),('02_evidence.zip',second)]:
        archive=parent/filename
        with ZipFile(archive,'x',ZIP_DEFLATED,compresslevel=5) as z:
            for name in sorted(files):
                z.write(run/name,(prefix/name).as_posix())
            if files is first:
                z.writestr((prefix/'checksums.sha256').as_posix(),checks)
                z.writestr((prefix/'RESTORE.txt').as_posix(),restore)
        with ZipFile(archive) as z:
            require(z.testzip() is None,'ZIP verification failed')
            for name in files:
                with z.open((prefix/name).as_posix()) as f:
                    require(hashlib.file_digest(f,'sha256').hexdigest()==hashes[name],name)
    (parent/'SHA256SUMS.txt').write_text(''.join(sha(p)+'  '+p.name+'\n'
        for p in sorted(parent.glob('*.zip'))),encoding='utf8')
    print('Output:',parent)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir',type=Path)
    args=parser.parse_args()
    run=args.run_dir
    if not run:
        choices=[p for p in ROOT.glob(PREFIX+'*') if (p/'checksums.sha256').exists()]
        require(len(choices)==1,'Select a completed run with -RunDir')
        run=choices[0]
    package(run.resolve())


if __name__=='__main__':
    main()
