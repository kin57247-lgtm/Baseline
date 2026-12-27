"""Preview by default. --run retries the 13 pinned ECT questions once and merges valid answers."""
import argparse
import asyncio
import json
import os
import runpy
import shutil
import sys
import time
from collections import Counter
from pathlib import Path
from tempfile import NamedTemporaryFile

from filelock import FileLock

from ect_api import Failure, Ledger, digest, now, payload
from ect_data import (FILES, PACK, RESULTS, ROLES, TASK, check, encode, file_hash,
                      questions, read, rows, save, sha, verified)
from ect_query import answer
from ect_run import Job, inventory, native, specification

BASE = RESULTS / 'HyperGraphRAG_ECTQA656_query_full_20261227_135114'
GRAPH = BASE / 'provenance' / 'graph'
ORIGINAL_SHA = '93dd6723520ee2cd25d3032241c6d74083163f9a7a95e1ebe51422e5640c900b'
CONFIG_SHA = '02b581b132473bdd9198f41494322371e31e186bbaddad347c6cb2de5d295575'
TARGETS = (500, *range(576, 588))
SCRIPT = Path(__file__).resolve()
MARKER = BASE / 'retry13_merge.json'
SUCCESS = ('OK', 'ABSTAIN')


def record_name(i):
    return f'records/{BASE.name}_record_{i:04}.json'


def original_calls(row):
    trace = read(BASE / row['ledger_ref'])
    check(trace['query_id'] == row['query_id'], 'Wrong original ledger')
    calls = []
    for entry in trace['calls']:
        rec = read(BASE / entry['ref'])
        check(rec['sample'] == row['query_id'] and rec['stage'] == entry['stage']
              and rec['endpoint'] == ROLES['online']['chat_completions_url']
              and rec['status'] == entry['status']
              and rec['request_sha256'] == digest(rec['body']) == entry['request_sha256'],
              'Original GPT receipt mismatch')
        calls.append(rec)
    return calls


def audit():
    config = read(BASE / 'run.json')
    spec = config['config']
    check(config['run_id'] == BASE.name and config['task_id'] == TASK
          and config['fingerprint'] == digest(spec) == CONFIG_SHA, 'Wrong original run')
    check(all(spec[k] == v for k,v in specification(False).items()), 'Code or input changed')
    check(inventory(GRAPH) == spec['graph'], 'Original shared graph mismatch')
    check(file_hash(BASE / 'results.jsonl') == ORIGINAL_SHA, 'Original results changed')
    check(file_hash(PACK / 'verify.py') == FILES['verify.py'], 'Verifier changed')
    qs = questions()
    targets = {}
    with (BASE / 'results.jsonl').open('rb') as stream:
        for i,q in enumerate(qs):
            line = stream.readline()
            check(line and line == (BASE / record_name(i)).read_bytes(), f'Inconsistent record {i}')
            row = json.loads(line)
            check(row['task_id'] == TASK and all(row[k] == v for k,v in q.items()), f'Wrong ID {i}')
            if i not in TARGETS:
                check(row['status'] == 'OK', f'Unexpected failure {i}')
                continue
            check(not row['answer'] and row['status'] == ('FAILED' if i == 500 else 'NO_RECEIPT'),
                  f'Unexpected target {i}')
            calls = original_calls(row)
            check(calls[0]['stage'] == 'keywords', 'Missing keyword request')
            if i == 576:
                check(len(calls) == 2 and calls[0]['status'] == 'OK' and calls[1]['stage'] == 'answer'
                      and calls[1]['status'] == 'NO_RECEIPT' and row['retrieval_success']
                      and row['delivered'] and sha(row['answer_context'].encode()) == row['context_sha256']
                      and row['answer_context'] in calls[1]['body']['messages'][0]['content']
                      and calls[1]['body'] == payload('answer',q['question'],calls[1]['body']['messages'][0]['content']),
                      'Cannot reuse 576 evidence')
            elif i == 500:
                check(len(calls) == 1 and calls[0]['status'] == 'OK'
                      and calls[0]['content'].strip() == '<|COMPLETE|>', 'Unexpected keyword output')
            else:
                check(len(calls) == 1 and calls[0]['status'] == 'NO_RECEIPT', 'Wrong failure stage')
            targets[i] = row
        check(not stream.readline(), 'Unexpected extra records')
    check(tuple(targets) == TARGETS, 'Unexpected target set')
    return targets


class RetryLedger(Ledger):
    """Use a separate cache. Never re-send a stage after a crash, even if a prompt changed."""
    def __init__(self, folder, targets, transport=None):
        super().__init__(folder, False, transport)
        self.allowed = {r['query_id']: (i,original_calls(r)[-1]['request_sha256'])
                        for i,r in targets.items()}
        self.seen = {}
        for stage in ('keywords','answer'):
            for path in (folder/'ledger'/stage).rglob('*.json'):
                rec = read(path)
                key = (rec['sample'],stage)
                check(key not in self.seen and rec['request_sha256'] == digest(rec['body']),
                      'Repeated or changed repair receipt')
                self.seen[key] = rec['request_sha256']

    async def complete(self, prompt, system_prompt=None, **kwargs):
        stage = 'answer' if system_prompt else 'keywords'
        i,original_hash = self.allowed[self.sample]
        h = digest(payload(stage,prompt,system_prompt))
        if i == 576 or stage == 'keywords':
            check(h == original_hash and (i != 576 or stage == 'answer'), 'Original request changed')
        else:
            check(self.last.get('keywords',{}).get('status') == 'OK', 'No successful keyword receipt')
        check(self.seen.setdefault((self.sample,stage),h) == h, 'Request changed on resume')
        return await super().complete(prompt,system_prompt,**kwargs)


async def answer_only(ledger, old):
    """Preserve the exact answer prompt, evidence offsets and native result handling for 576."""
    start = time.monotonic()
    trace = read(BASE / old['ledger_ref'])
    kw, missed = trace['calls']
    system = read(BASE / missed['ref'])['body']['messages'][0]['content']
    ledger.begin(old['query_id'],1)
    ledger.context = old['answer_context']
    result, error, status = '', None, 'OK'
    try:
        result = await ledger.complete(old['question'], system_prompt=system)
        if len(result) > len(system):
            for part in (system,'user','model',old['question'],'<system>','</system>'):
                result = result.replace(part,'')
            result = result.strip()
        if not result:
            raise Failure('Empty native answer')
    except (Failure, ValueError) as exc:
        error = ledger.blocked or str(exc)
        status = 'NO_RECEIPT' if error == 'NO_RECEIPT' else 'FAILED'
    last = ledger.last.get('answer',{})
    raw = last.get('content','')
    if raw.strip() and last.get('status') in ('UNKNOWN','REFUSED'):
        result, status, error = raw, 'ABSTAIN', None
    trace.update(calls=[dict(kw,cached=True,original=True), *ledger.calls],error=error)
    save(ledger.root / old['ledger_ref'],trace)
    return dict(old,status=status,error=error,answer=result if not error else '',raw_response=raw,
                usage=last.get('usage'),latency_ms=last.get('latency_ms'),answer_success=not error,
                seconds=time.monotonic()-start)


def valid(row):
    return (row['status'] in SUCCESS and row['answer_success'] and row['retrieval_success']
            and not row['error'] and row['answer'].strip() and row['raw_response'].strip()
            and sha(row['answer_context'].encode()) == row['context_sha256'])


def validate_results(path):
    # Use the handoff validator with ECT only.
    data = []
    for name,key in [('documents','document_id'),('windows','chunk_id'),('queries','query_id')]:
        data.append({r[key]:r for r in rows(verified(f'data/ect384/{name}.jsonl'))})
    runpy.run_path(str(PACK/'verify.py'))['validate']({'task_id':TASK}, data, path)


def prepare_merge(folder, replacements):
    """Build the complete validated replacement and backups before touching the original."""
    check(set(replacements) <= set(TARGETS), 'Unexpected replacement')
    check(file_hash(BASE/'results.jsonl') == ORIGINAL_SHA, 'Original changed while running')
    stage = folder/'merged'
    backup = folder/'backup'
    stage.mkdir(exist_ok=True)
    failures, counts = [], Counter()
    with (BASE/'results.jsonl').open('rb') as src, (stage/'results.jsonl').open('wb') as out:
        for i,line in enumerate(src):
            old = json.loads(line)
            row = old
            if i in replacements:
                row = replacements[i].copy()
                check(valid(row) and all(row[k] == old[k] for k in ('question','task_id','query_id')),
                      'Invalid replacement')
                trace = read(folder/row['ledger_ref'])
                check(trace['query_id'] == row['query_id'] and not trace['trace'].get('mapping_error'),
                      'Evidence trace mismatch')
                trace['original_ledger_ref'] = old['ledger_ref']
                for call in trace['calls']:
                    if call.get('original'):
                        continue
                    source = folder/call['ref']
                    rec = read(source)
                    check(rec['sample'] == row['query_id'] and rec['request_sha256']==call['request_sha256']
                          and digest(rec['body'])==rec['request_sha256'], 'Wrong retry receipt')
                    call['ref'] = call['ref'].replace('ledger/','ledger/retry13/',1)
                    dest = stage/call['ref']
                    dest.parent.mkdir(parents=True,exist_ok=True)
                    shutil.copy2(source,dest)
                row['ledger_ref'] = row['ledger_ref'].replace('ledger/','ledger/retry13/',1)
                save(stage/row['ledger_ref'],trace)
                save(stage/record_name(i),row)
                line = (encode(row)+'\n').encode()
            counts[row['status']] += 1
            if row['status'] not in SUCCESS:
                failures.append(dict(number=i,id=row['query_id'],status=row['status'],error=row['error']))
            out.write(line)
    check(sum(counts.values()) == 656 and len(failures) == 13-len(replacements),'Wrong merged totals')
    validate_results(stage/'results.jsonl')
    summary = dict(retry_run=folder.name,merged_at=now(),replaced=sorted(replacements),
                   original_sha256=ORIGINAL_SHA,merged_sha256=file_hash(stage/'results.jsonl'))
    status = 'COMPLETE_WITH_FAILURES' if failures else 'COMPLETE'
    save(stage/f'{BASE.name}_failures.json',failures)
    for name in ('run.json',f'{BASE.name}_metrics.json'):
        meta = read(BASE/name)
        meta.update(counts=dict(counts),status=status,retry13=summary)
        save(stage/name,meta)
    files = {}
    for path in sorted(stage.rglob('*')):
        if not path.is_file():
            continue
        key = path.relative_to(stage).as_posix()
        orig = BASE/key
        if orig.exists():
            check(not key.startswith('ledger/'), 'Retry ledger already exists')
            (backup/key).parent.mkdir(parents=True,exist_ok=True)
            shutil.copy2(orig,backup/key)
        files[key] = dict(before=file_hash(backup/key) if orig.exists() else None,after=file_hash(path))
    plan = dict(summary,files=files,counts=dict(counts),state='PREPARED')
    save(folder/'merge_manifest.json',plan)
    save(MARKER,plan)
    return plan


def publish(plan):
    """Restartable publication: receipts first, then records, aggregate and metadata."""
    folder = RESULTS/plan['retry_run']
    check(folder.parent == RESULTS and folder.name.startswith('HyperGraphRAG_ECTQA656_retry13_full_'),
          'Invalid retry folder')
    files = plan['files']
    for name in sorted(files,key=lambda n: (0 if n.startswith('ledger/') else 1 if n.startswith('records/')
                                             else 2 if n=='results.jsonl' else 4 if n=='run.json' else 3)):
        target = BASE/name
        check(target.resolve().is_relative_to(BASE.resolve()), 'Invalid destination')
        h = file_hash(target) if target.is_file() else None
        if h == files[name]['after']:
            continue
        check(plan['state']=='PREPARED' and h==files[name]['before'], f'Changed file {name}')
        target.parent.mkdir(parents=True,exist_ok=True)
        with NamedTemporaryFile(dir=target.parent,delete=False) as tmp:
            with (folder/'merged'/name).open('rb') as src:
                shutil.copyfileobj(src,tmp)
            tmp.flush()
            os.fsync(tmp.fileno())
        check(file_hash(Path(tmp.name)) == files[name]['after'], 'Staging checksum mismatch')
        os.replace(tmp.name,target)
    check(file_hash(BASE/'results.jsonl') == plan['merged_sha256'],'Publication failed')
    plan['state'] = 'COMMITTED'
    save(folder/'merge_manifest.json',plan)
    save(MARKER,plan)
    print('合并完成',plan['counts'],'| 原结果',BASE/'results.jsonl','| 备份',folder/'backup')


async def retry(job, targets, prior):
    from complextr_embedding import local_embedding
    ledger = RetryLedger(job.root,targets)
    chunks = read(GRAPH/'kv_store_text_chunks.json')
    rag = None
    replacements = {}
    for i,old in targets.items():
        prev = prior and prior/'records'/f'{prior.name}_record_{i:04}.json'
        reuse = bool(prev and prev.exists())
        if reuse:
            row = read(prev)
        elif i == 576:
            job.log('576 | 复用原关键词和证据，只补最终回答')
            row = await answer_only(ledger,old)
        else:
            if rag is None:
                job.log('加载原图和本地 BGE-M3')
                model = local_embedding(ROLES['embedding'],batch_size=4)
                rag = native(GRAPH,model,ledger)
            job.log(f'{i} | GPT 关键词、Hybrid 检索和回答')
            row = await answer(rag,ledger,dict(query_id=old['query_id'],question=old['question']),chunks,i)
        check(row['query_id']==old['query_id'], 'Unexpected retry question')
        if row['status'] in SUCCESS:
            trace = read(job.root/row['ledger_ref'])['trace']
            if valid(row) and not trace.get('mapping_error'):
                replacements[i] = row
            else:
                # Keep the response for inspection without publishing broken evidence.
                row = dict(row,status='FAILED',error='Invalid answer or evidence mapping',
                           answer='',answer_success=False)
        job.finish_item(i,row,reuse)
    job.log('校验 656 条结果并备份原文件')
    if replacements:
        publish(prepare_merge(job.root,replacements))
    else:
        job.log('没有可合并的新答案，原结果未修改')


def main():
    parser = argparse.ArgumentParser(description='ECT-QA 13 题 GPT 单次补跑与合并，默认仅离线检查')
    action = parser.add_mutually_exclusive_group()
    action.add_argument('--run',action='store_true',help='启动真实 GPT 补跑并合并，有 API 费用')
    action.add_argument('--export',action='store_true',help='仅导出本地 13 题清单，不请求模型')
    args = parser.parse_args()
    if MARKER.exists():
        plan = read(MARKER)
        print('合并状态',plan['state'],plan['counts'])
        if args.run:
            with FileLock(RESULTS/'job.lock',timeout=0):
                publish(read(MARKER))
        return
    targets = audit()
    print('原结果校验通过，保留 643 题，仅补跑以下 13 题')
    for i,row in targets.items():
        print(row['query_id'],row['status'],'仅补回答' if i==576 else '重做关键词、检索和回答')
    if args.export:
        path = SCRIPT.with_name('ect_retry13_targets.json')
        save(path,[dict(number=i,query_id=row['query_id'],question=row['question'],
                        status=row['status'],error=row['error'],ledger_ref=row['ledger_ref'],
                        retry_stages=['answer'] if i==576 else ['keywords','hybrid_retrieval','answer'])
                   for i,row in targets.items()])
        print('补跑清单已导出',path)
        return
    if not args.run:
        print('只读预览完成，未加载模型、未调用 API、未合并。')
        return
    with FileLock(RESULTS/'job.lock',timeout=0):
        check(not MARKER.exists() and file_hash(BASE/'results.jsonl')==ORIGINAL_SHA,'Recheck original')
        spec = specification(False)
        spec['sources'][SCRIPT.name] = file_hash(SCRIPT)
        spec.update(original=BASE.name,graph=read(BASE/'run.json')['config']['graph'],
                    targets=list(TARGETS),max_attempts_per_stage=1,original_sha256=ORIGINAL_SHA)
        prior = None
        for folder in sorted(RESULTS.glob('HyperGraphRAG_ECTQA656_retry13_full_*'),reverse=True):
            if (folder/'run.json').is_file():
                meta = read(folder/'run.json')
                check(meta['fingerprint']==digest(spec),'Repair code changed. Review existing receipts first.')
                if meta['status'].startswith('COMPLETE'):
                    print('本轮补跑已结束，不自动重发。',folder)
                    return
                prior = folder
                break
        job = Job('retry13',13)
        status = 'INTERRUPTED'
        cwd = Path.cwd()
        try:
            os.chdir(job.root)
            job.register(spec,[dict(number=i,query_id=r['query_id'],question=r['question'],
                                    status=r['status']) for i,r in targets.items()],prior)
            asyncio.run(retry(job,targets,prior))
            status = 'COMPLETE'
        finally:
            os.chdir(cwd)
            job.end(status)


if __name__=='__main__':
    for stream in (sys.stdout,sys.stderr):
        if hasattr(stream,'reconfigure'):
            stream.reconfigure(encoding='utf-8',errors='replace')
    main()
