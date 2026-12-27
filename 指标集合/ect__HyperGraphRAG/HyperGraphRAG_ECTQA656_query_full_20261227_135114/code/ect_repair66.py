"""Single authorized ECT repair: original 66 failures, 10 new GLM attempts, 1 GPT fallback."""
import argparse
import asyncio
import json
import os
import shutil
import sys
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from uuid import uuid4

from filelock import FileLock
from ect_api import CURRENT, Failure, Ledger, classify, digest, now, payload, proxy
from ect_build import checkpoint, extract
from ect_data import RESULTS, ROOT, ROLES, check, file_hash, read, save, staged
from ect_run import Job, copy_dir, graph_path, native, specification

BASE = RESULTS/'HyperGraphRAG_ECTQA656_build_full_20261226_133539'
SCRIPT = Path(__file__).resolve()
LIMIT = 10
POINTER = RESULTS/'repair66.json'
V1 = '00eddf8b487cb46ecbe3fc95852d21b38c4b322d23a789dd590b864d620f7f87'


def audit():
    info = read(BASE/'run.json')
    check(info['fingerprint']==digest(specification(True)), 'Original code or inputs changed')
    state = read(BASE/'checkpoint.json')
    check(info['graph']==state and state['processed']==697, 'Original checkpoint mismatch')
    path = graph_path(BASE,state)
    _,chunks = staged()
    samples = read(BASE/f'{BASE.name}_samples.json')
    check(list(chunks)==[s['chunk_id'] for s in samples], 'Corpus order mismatch')
    rows, targets, causes = {}, [], Counter()
    for i,sample in enumerate(samples):
        row = read(BASE/'records'/f'{BASE.name}_record_{i:04}.json')
        check(all(row[k]==v for k,v in sample.items()),'Record mismatch')
        rows[i] = row
        if row['status']=='OK':
            continue
        targets.append(i)
        for c in row['attempts'][-1]['calls']:
            rec = read(BASE/c['ref'])
            check(rec['status']==c['status'] and rec['sample']==row['chunk_id']
                  and rec['request_sha256']==digest(rec['body'])==c['request_sha256']
                  and rec['request_id']==digest([rec['endpoint'],rec['stage'],rec['sample'],
                                                rec['item'],rec['body']]),'Receipt mismatch')
        check(rec['status']==row['error'],'Unexpected original failure')
        reason = rec.get('error') or str(json.loads(rec['receipt'])['error']['code'])
        causes[(rec['stage'],reason)] += 1
    check(causes=={('extract','ConnectError'):28,('summary','ConnectError'):22,
                   ('extract','1301'):16},'Unexpected failure set')
    check({v['__id__'] for v in read(path/'vdb_chunks.json')['data']}==
          {s['chunk_id'] for s in rows.values() if s['status']=='OK'},'Wrong original graph')
    print('Verified original graph, receipts and failure list:',causes,flush=True)
    return state,chunks,samples,rows,targets


class Repair:
    build = True
    def __init__(self,job,clients):
        self.job, self.root, self.clients = job, job.root, clients
        self.begin('',1)

    def begin(self,sample,n):
        self.sample,self.attempt = sample,n
        self.calls,self.events,self.blocked = [],[],None
        self.vendor = 'glm' if n<=LIMIT else 'gpt'
        self.gate = asyncio.Semaphore(4)
        self.active = 0
        self.drained = asyncio.Event()
        self.drained.set()

    observe = Ledger.observe

    def reject_extraction(self):
        for call in self.calls:
            if call['stage']=='extract':
                path = self.root/call['ref']
                rec = read(path)
                check(rec['run_id']!=BASE.name,'Original successful extraction failed to parse')
                rec['status']=call['status']='UNPARSEABLE'
                save(path,rec)

    async def complete(self,prompt,system_prompt=None,**kwargs):
        # Native as_completed cancels siblings on an exception. Drain all
        # in-flight receipts before propagating the first provider failure.
        try:
            async with self.gate:
                if self.blocked:
                    raise Failure(self.blocked)
                self.active += 1
                self.drained.clear()
                try:
                    return await self.request(prompt,system_prompt)
                finally:
                    self.active -= 1
                    if self.active==0:
                        self.drained.set()
        except Failure:
            await self.drained.wait()
            raise

    async def request(self,prompt,system_prompt):
        stage,item = CURRENT.get()
        check(stage in ('extract','summary') and system_prompt is None,'Build stages only')
        if stage in ('extract','summary'):
            if self.blocked:
                raise Failure(self.blocked)
            glm = payload(stage,prompt)
            rid = digest([self.clients['glm'].url,stage,self.sample,item,glm])
            old = self.root/'ledger'/stage/rid[:2]/f'{rid}-001.json'
            directory = self.root/'ledger'/'repair'/rid[:2]
            directory.mkdir(parents=True,exist_ok=True)
            path = directory/f'{rid}-{self.attempt:02}.json'
            rec = None
            for candidate in ([old] if old.exists() else []) + sorted(directory.glob(rid+'-*.json')):
                prev = read(candidate)
                check(prev['sample']==self.sample and prev['stage']==stage and prev['item']==item
                      and prev['request_sha256']==digest(prev['body'])
                      and prev['body']['messages']==glm['messages'],'Repair cache mismatch')
                if prev['status']=='OK' or candidate==path or prev['status'] in ('UNKNOWN','REFUSED'):
                    path,rec = candidate,prev
                    break
            cached = rec is not None
            if not cached:
                client = self.clients[self.vendor]
                body = glm if self.vendor=='glm' else payload('answer',prompt)
                rec = dict(request_id=digest([client.url,stage,self.sample,item,body]),attempt_id=uuid4().hex,
                    sample=self.sample,item=item,attempt=self.attempt,stage=stage,endpoint=client.url,
                    body=body,request_sha256=digest(body),request_tokens=proxy(body),status='RESERVED',
                    started=now(),usage=None,content='',latency_ms=None,run_id=self.root.name,
                    original_glm_hash=rid,repair_vendor=self.vendor)
                save(path,rec)
                start = time.monotonic()
                import httpx
                try:
                    code,raw = await client.send(body)
                except (httpx.HTTPError, OSError, TimeoutError) as err:
                    rec.update(status='NO_RECEIPT', error=type(err).__name__)
                else:
                    rec.update(http_status=code,receipt=raw,**classify(code,raw))
                rec.update(ended=now(),latency_ms=round((time.monotonic()-start)*1000))
                save(path,rec)
            status = rec['status']
            self.calls.append(dict(stage=stage,status=status,model=rec['body']['model'],
                ref=path.relative_to(self.root).as_posix(),cached=cached,request_sha256=rec['request_sha256']))
            if status!='OK':
                self.blocked = self.blocked or status
                raise Failure(status)
            return rec['content']


async def prepare_extraction(job,clients,row):
    """Only independent prompts from the original failed requests; never mutate the graph."""
    ledger = Repair(job,clients)
    original = read(BASE/row['attempts'][0]['calls'][0]['ref'])
    cid = row['chunk_id']
    check(original['stage']=='extract' and original['item']==cid, 'Unexpected extraction')
    prompt = original['body']['messages'][0]['content']
    check(original['body']==payload('extract',prompt),'Original native prompt mismatch')
    CURRENT.set(('extract',cid))
    history = []
    for n in range(1,LIMIT+1):
        ledger.begin(cid,n)
        try:
            await ledger.complete(prompt)
            break
        except Failure as exc:
            history.append(dict(attempt=n,vendor='glm',calls=ledger.calls,error=str(exc)))
            job.log(f'{cid} | GLM 抽取补跑 {n}/10 | {exc}')
            if str(exc) in ('REFUSED','UNKNOWN','AUTH_ERROR'):
                break
            if n<LIMIT and not ledger.calls[-1]['cached']:
                await asyncio.sleep(min(n,5))
    return history


def prefetch(job,clients,row):
    return asyncio.run(prepare_extraction(job,clients,row))


async def merge_window(job,ledger,state,rag,model,chunk,history,last):
    cid = chunk['chunk_id']
    for n in range(len(history)+1,last+1):
        ledger.begin(cid,n)
        t = time.monotonic()
        try:
            await extract(rag,ledger,chunk)
        except Failure as exc:
            error = ledger.blocked or str(exc)
            job.log(f'{cid} | {ledger.vendor} 补跑 {n} | {error}')
            if any(k=='structured' for k,v in ledger.events) and error!='UNPARSEABLE':
                rag = native(graph_path(job.root,state),model,ledger)
        else:
            error = None
            slot = 'A' if state['slot']=='B' else 'B'
            new = await checkpoint(rag,job.root/'provenance'/slot)
            state.update(new)
        history.append(dict(attempt=n,vendor=ledger.vendor,error=error,calls=ledger.calls,
                            events=ledger.events,seconds=time.monotonic()-t))
        if not error or error in ('UNKNOWN','REFUSED','AUTH_ERROR'):
            break
        if n<last:
            await asyncio.sleep(min(n,5))
    return rag


def validate(path,rows):
    import networkx as nx
    graph = nx.read_graphml(path/'graph_chunk_entity_relation.graphml')
    expected = {r['chunk_id'] for r in rows.values() if r['status']=='OK'}
    for data in (graph.nodes.values(),graph.edges.values()):
        check({cid for d in data for cid in d['source_id'].split('<SEP>')}==expected,'Source mismatch')
    for kind,field,role in [('chunks','__id__',None),('entities','entity_name','entity'),
                            ('hyperedges','hyperedge_name','hyperedge')]:
        entries = read(path/f'vdb_{kind}.json')['data']
        keys = expected if not role else {k for k,d in graph.nodes(data=True) if d['role']==role}
        check({v[field] for v in entries}==keys and len(entries)==len(keys),'Index mismatch '+kind)


async def work(job,source,original,chunks,samples,rows,targets):
    from complextr_embedding import local_embedding
    clients = {'glm':Ledger(job.root,True),'gpt':Ledger(job.root,False)}
    spec = specification(True)
    job.meta['repair'] = dict(original=BASE.name,script_sha256=file_hash(SCRIPT),
        max_new_glm_attempts=10,gpt_attempts=1,targets=targets,concurrency_limit=6,
        policy='Explicit retry of original ConnectError and HTTP 400/1301, GLM first, GPT only after 10 failures')
    job.register(spec,samples,source)
    shutil.copy2(SCRIPT,job.root/'code'/SCRIPT.name)
    resume = source!=BASE
    state = read(source/'repair_state.json') if resume else dict(original,done=[],pending={})
    prior_attempts = {}
    if resume:
        previous = read(source/'run.json')
        job.meta['repair']['parent'] = source.name
        if previous['repair']['script_sha256']==V1:
            check(source.name.endswith('20261227_131350'),'Unexpected migration')
            interrupted = []
            for i in list(state['done']):
                old = read(source/'records'/f'{source.name}_record_{i:04}.json')
                if old['status']=='NO_RECEIPT' and old['error']=='RESERVED':
                    prior_attempts[i] = old['attempts'][1:]
                    state['done'].remove(i)
            for f in (source/'ledger'/'repair').rglob('*.json'):
                rec = read(f)
                if rec['status']=='RESERVED':
                    interrupted.append(f.relative_to(source).as_posix())
                if rec['stage']=='summary' and rec['sample']=='ectqa-OKE-2021-q1-chunk-0':
                    i = next(k for k in targets if rows[k]['chunk_id']==rec['sample'])
                    h = prior_attempts.setdefault(i,[dict(attempt=1,vendor='glm',error='RATE_LIMIT',calls=[])])
                    h[0]['calls'].append(dict(stage='summary',status=rec['status'],ref=f.relative_to(source).as_posix()))
            check(len(interrupted)==52 and len(prior_attempts)==11 and len(state['done'])==2,
                  'Reconcile interrupted receipts')
            save(job.root/'unconfirmed_receipts.json',interrupted)
            save(job.root/'prior_attempts.json',prior_attempts)
        elif (source/'prior_attempts.json').exists():
            prior_attempts = {int(k):v for k,v in read(source/'prior_attempts.json').items()}
            for f in ('prior_attempts.json','unconfirmed_receipts.json'):
                shutil.copy2(source/f,job.root/f)
    copy_dir(graph_path(source,state),job.root/'provenance'/state['slot'])
    for i in range(len(rows)):
        if i in state['done']:
            rows[i] = read(source/'records'/f'{source.name}_record_{i:04}.json')
        if i not in targets or i in state['done']:
            save(job.record(i),rows[i])
            job.reused += 1
            job.counts[rows[i]['status']] += 1
            if rows[i]['status']!='OK':
                job.errors.append(dict(number=i,id=rows[i]['chunk_id'],status=rows[i]['status'],error=rows[i]['error']))
    save(job.root/'repair_state.json',state)
    save(POINTER,dict(run=job.root.name,script=file_hash(SCRIPT)))
    job.log('加载 BGE-M3，保留原图并复用成功回执')
    model = local_embedding(ROLES['embedding'],batch_size=4)
    ledger = Repair(job,clients)
    rag = native(graph_path(job.root,state),model,ledger)
    def commit(i,history):
        row = rows[i]
        error = history[-1]['error']
        status = 'OK' if not error else ('NO_RECEIPT' if error in ('NO_RECEIPT','RESERVED') else 'FAILED')
        row.update(attempts=row['attempts']+history,status=status,error=error,
                   repair_model=history[-1]['vendor'],seconds=sum(a.get('seconds',0) for a in history))
        job.finish_item(i,row)
        state['done'].append(i)
        state['pending'].pop(str(i),None)
        save(job.root/'repair_state.json',state)
    todo = [i for i in targets if i not in state['done'] and str(i) not in state['pending']]
    with ThreadPoolExecutor(max_workers=2) as pool:
        futures = {i:pool.submit(prefetch,job,clients,rows[i]) for i in todo if rows[i]['error']!='PROVIDER_REJECTION'}
        futures.update({i:pool.submit(prefetch,job,clients,rows[i]) for i in todo if i not in futures})
        for i in sorted(todo,key=lambda j:rows[j]['error']=='PROVIDER_REJECTION'):
            history = await asyncio.wrap_future(futures[i])
            history = prior_attempts.get(i,history)
            if not history or history[-1]['error'] not in ('REFUSED','UNKNOWN','AUTH_ERROR'):
                rag = await merge_window(job,ledger,state,rag,model,chunks[rows[i]['chunk_id']],history,LIMIT)
            if len(history)==LIMIT and history[-1]['error'] not in (None,'REFUSED','UNKNOWN','AUTH_ERROR'):
                state['pending'][str(i)] = history
                save(job.root/'repair_state.json',state)
                job.log(f"{rows[i]['chunk_id']} | GLM 已失败 10 次，登记为 GPT 待补")
            else:
                commit(i,history)
    job.log(f"GLM 补跑结束 | GPT 待补 {len(state['pending'])}")
    for key,history in list(state['pending'].items()):
        i = int(key)
        rag = await merge_window(job,ledger,state,rag,model,chunks[rows[i]['chunk_id']],history,LIMIT+1)
        commit(i,history)
    check(len(set(state['done']))==66,'Incomplete repair')
    final = {k:state[k] for k in original}
    validate(graph_path(job.root,final),rows)
    job.meta['graph'] = final
    job.meta['repair']['successful_by_vendor'] = dict(Counter(rows[i]['repair_model'] for i in targets
                                                               if rows[i]['status']=='OK'))
    save(job.root/'checkpoint.json',final)
    job.log(f"核验通过 | 节点 {final['nodes']} | 连接 {final['edges']} | {job.meta['repair']['successful_by_vendor']}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--run',action='store_true')
    args = parser.parse_args()
    with FileLock(RESULTS/'job.lock',timeout=0):
        data = audit()
        source = BASE
        if POINTER.exists():
            pointer = read(POINTER)
            source = RESULTS/pointer['run']
            check(source.parent==RESULTS and pointer['script'] in (V1,file_hash(SCRIPT)),'Check repair version')
            if read(source/'run.json')['status'].startswith('COMPLETE'):
                print('Already completed:',source)
                return
        if not args.run:
            print('Offline validation passed. No requests sent.')
            return
        job = Job('build',697)
        status = 'INTERRUPTED'
        try:
            os.chdir(job.root)
            asyncio.run(work(job,source,*data))
            status = 'COMPLETE'
        finally:
            job.end(status)
            os.chdir(ROOT)


if __name__=='__main__':
    main()
