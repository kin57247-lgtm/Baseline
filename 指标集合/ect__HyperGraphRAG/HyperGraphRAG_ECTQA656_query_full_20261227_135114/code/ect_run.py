"""Shared ECT run directories, native settings and progress reporting."""
import argparse
import asyncio
import logging
import os
import shutil
import sys
import threading
import time
from collections import Counter
from datetime import datetime
from pathlib import Path

from filelock import FileLock
from ect_data import (ROOT, STAGE, TASK, RESULTS, INPUTS, MANIFEST, METHOD, ROLES,
                      read, save, check, file_hash)
from ect_api import now, digest

ATTEMPTS = 10
PREFIX = 'HyperGraphRAG_ECTQA656_'


def duration(seconds):
    n = int(seconds)
    return f'{n//3600:02d}:{n//60%60:02d}:{n%60:02d}'


def params():
    from hypergraphrag import QueryParam
    return QueryParam(mode=METHOD['mode'], top_k=METHOD['top_k'],
                      max_token_for_text_unit=METHOD['text_unit_budget'],
                      max_token_for_global_context=METHOD['global_context_budget'],
                      max_token_for_local_context=METHOD['local_context_budget'],
                      response_type=METHOD['response_type'])


def native(path, model, ledger):
    from hypergraphrag import HyperGraphRAG
    async def complete(*args, **kwargs):
        return await ledger.complete(*args, **kwargs)
    rag = HyperGraphRAG(working_dir=str(path), llm_model_func=complete, enable_llm_cache=False,
             llm_model_name=ROLES['build' if ledger.build else 'online']['model'],
             entity_extract_max_gleaning=METHOD['gleaning'], log_level=logging.WARNING,
             entity_summary_to_max_tokens=METHOD['entity_summary_target'], llm_model_max_async=1,
             embedding_func=model, embedding_batch_num=4, embedding_func_max_async=1)
    rag.llm_model_func = complete
    for index in (rag.entities_vdb,rag.hyperedges_vdb,rag.chunks_vdb):
        check(index.cosine_better_than_threshold == METHOD['cosine_threshold'], 'Cosine mismatch')
        index.embedding_func = model
    return rag


def specification(build):
    paths = [ROOT/f'{n}.py' for n in ('ect_data','ect_run','ect_api','ect_build',
                                     'complextr_embedding','complextr_data')]
    if not build:
        paths.append(ROOT/'ect_query.py')
    paths.extend((ROOT/'hypergraphrag').glob('*.py'))
    return dict(method=METHOD, roles=ROLES, environment=read(STAGE/'environment.json'),
                manifest_sha256=MANIFEST, inputs=INPUTS, fixed_windows=True, second_chunking=False,
                sdk_retries=0, build_attempts=ATTEMPTS, batch=4, concurrency=1, seed=None,
                differences=['User requested up to 10 total build attempts per window',
                             'No automatic fallback or replay of unknown outcomes'],
                sources={p.relative_to(ROOT).as_posix():file_hash(p) for p in paths})


def matches(phase, spec):
    paths = RESULTS.glob(PREFIX+phase+'_full_*')
    for folder in sorted(paths,key=lambda p:p.stat().st_mtime_ns, reverse=True):
        if (folder/'run.json').exists() and read(folder/'run.json')['fingerprint']==digest(spec):
            yield folder


def copy_dir(src,dst):
    if src.is_dir():
        shutil.copytree(src,dst,dirs_exist_ok=True)


def inventory(path):
    return {p.name:file_hash(p) for p in path.iterdir() if p.is_file()}


def graph_path(root, state):
    path = root/'provenance'/state['slot']
    check(inventory(path)==state['hashes'], 'Incomplete graph checkpoint')
    return path


class Job:
    def __init__(self, phase, total):
        self.started = time.monotonic()
        self.phase, self.total = phase, total
        stamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        base = PREFIX+phase+'_full_'+stamp
        for i in range(10000):
            self.root = RESULTS/(base if not i else f'{base}_{i:02}')
            try:
                self.root.mkdir(parents=True)
                break
            except FileExistsError:
                continue
        else:
            raise FileExistsError(base)
        self.meta = dict(task_id=TASK,run_id=self.root.name,phase=phase,started=now(),status='RUNNING')
        self.logger = logging.getLogger(self.root.name)
        self.logger.propagate = False
        self.logger.setLevel(logging.INFO)
        for handler in (logging.StreamHandler(sys.stdout),
                        logging.FileHandler(self.file('progress.log'),encoding='utf8')):
            handler.setFormatter(logging.Formatter('%(asctime)s | %(message)s','%Y-%m-%d %H:%M:%S'))
            self.logger.addHandler(handler)
        self.reused = self.ok = self.failed = self.seconds = 0
        self.counts = Counter()
        self.errors = []
        self.stop = threading.Event()
        self.thread = threading.Thread(target=self.beat, daemon=True)
        self.thread.start()
        self.log(f'启动 | 结果 {self.root} | 日志 {self.file("progress.log")}')

    def file(self, suffix):
        return self.root/f'{self.root.name}_{suffix}'

    def record(self,i):
        return self.root/'records'/f'{self.root.name}_record_{i:04}.json'

    def beat(self):
        while not self.stop.wait(30):
            self.log('心跳')

    def log(self,msg):
        count = self.ok+self.failed
        n = self.reused+count
        eta = duration(self.seconds/count*(self.total-n)) if count else '估算中'
        self.logger.info('%s | %d/%d (%.2f%%) | 复用 %d | 本次成功 %d 失败 %d | 已用 %s | 预计剩余 %s | %s',
            self.phase,n,self.total,100*n/self.total,self.reused,self.ok,self.failed,
            duration(time.monotonic()-self.started),eta,msg)

    def register(self, spec, samples, previous):
        self.meta.update(config=spec, fingerprint=digest(spec), previous=previous.name if previous else None)
        save(self.file('config.json'),spec)
        save(self.file('samples.json'),samples)
        code = self.root/'code'
        for name in spec['sources']:
            (code/name).parent.mkdir(exist_ok=True,parents=True)
            shutil.copy2(ROOT/name,code/name)
        shutil.copy2(STAGE/'requirements.lock',code)
        if previous:
            for name in ('ledger','provenance/traces'):
                copy_dir(previous/name,self.root/name)
        save(self.root/'run.json',self.meta)
        self.log(f'复用来源 {previous or "无"} | 配置及样本已校验')

    def finish_item(self,i,row,reuse=False):
        key = row.get('chunk_id') or row.get('query_id')
        status = row['status']
        seconds = 0 if reuse else row['seconds']
        save(self.record(i),row)
        self.counts[status] += 1
        if status not in ('OK','ABSTAIN'):
            self.errors.append(dict(number=i,id=key,status=status,error=row['error']))
            save(self.file('failures.json'),self.errors)
        if reuse:
            self.reused += 1
        else:
            self.seconds += seconds
            if status in ('OK','ABSTAIN'):
                self.ok += 1
            else:
                self.failed += 1
        self.log(f'{key} | {status} | 单条耗时 {duration(seconds)} ({seconds:.2f}s)')

    def end(self,status):
        self.stop.set()
        self.thread.join()
        elapsed = time.monotonic()-self.started
        if status=='COMPLETE' and self.errors:
            status='COMPLETE_WITH_FAILURES'
        self.meta.update(status=status,ended=now(),counts=dict(self.counts),elapsed_seconds=elapsed)
        if 'fingerprint' in self.meta:
            save(self.root/'run.json',self.meta)
        save(self.file('failures.json'),self.errors)
        save(self.file('metrics.json'),dict(counts=dict(self.counts),reused=self.reused,elapsed_seconds=elapsed))
        self.log(f'结束 {status} | 总耗时 {duration(elapsed)} ({elapsed:.2f}s) | 累计 {dict(self.counts)}')
        for h in self.logger.handlers[:]:
            self.logger.removeHandler(h)
            h.close()


def launch(phase, total, worker):
    parser = argparse.ArgumentParser(description=f'ECT-QA {phase} | {total} | live API when started')
    parser.add_argument('--fresh',action='store_true',help='Ignore past runs, may incur repeat charges')
    args = parser.parse_args()
    for stream in (sys.stdout,sys.stderr):
        if hasattr(stream,'reconfigure'):
            stream.reconfigure(encoding='utf-8',errors='replace')
    RESULTS.mkdir(parents=True,exist_ok=True)
    with FileLock(RESULTS/'job.lock',timeout=0):
        job = Job(phase,total)
        cwd = Path.cwd()
        status = 'INTERRUPTED'
        try:
            os.chdir(job.root)
            asyncio.run(worker(job,args.fresh))
            status='COMPLETE'
        finally:
            os.chdir(cwd)
            job.end(status)
