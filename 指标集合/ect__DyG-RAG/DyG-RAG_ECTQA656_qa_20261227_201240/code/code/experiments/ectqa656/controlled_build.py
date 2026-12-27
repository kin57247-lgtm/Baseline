"""ECT graph adapter and durable per-window extraction requests."""
import asyncio
from datetime import datetime, timezone
import json
import os
import time
import uuid
from pathlib import Path

from .inputs import CFG, C, COMMON, EXEC, METHOD, REPO, digest, normalize_time, read, require
from experiments.temporal583.job_progress import write_json


def request_body(role, prompt):
    build = role == 'build'
    model = COMMON['model_roles']['build' if build else 'online']
    body = dict(model=model['model'], n=1, stream=False, reasoning_effort='low',
                messages=[dict(role='user',content=prompt)])
    if build:
        body.update(thinking=model['thinking'],max_tokens=model['physical_output_limit'])
    else:
        limit = (COMMON['planning_output_limit'] if role == 'planning' else
                 model['max_completion_tokens_by_role'][role])
        body.update(max_completion_tokens=limit)
        if role in ('planning','query_keywords'):
            body.update(response_format={'type':'json_object'})
    return body


def graph_options():
    excluded = {'repository','commit','mode','top_k','topk1','et_top_k','response_type',
                'time_cot','max_token_for_text_unit','auxiliary_models'}
    ce = METHOD['auxiliary_models'][0]
    return dict(**{k:v for k,v in METHOD.items() if k not in excluded},
                ce_model=ce['repo_id'], ce_device='cpu', ner_device='cpu', ner_batch_size=32,
                model_path=str(REPO/'models'), ner_model_name='dslim_bert_base_ner',
                query_reference_date=C['time_policy']['query_reference_date'],
                random_seed=EXEC['seed'], if_timeline_events=True, enable_timestamp_encoding=True,
                enable_llm_cache=False, embedding_batch_num=16, embedding_func_max_async=1,
                best_model_max_async=2, cheap_model_max_async=2, best_model_max_token_size=65536,
                cheap_model_max_token_size=65536, chunk_token_size=3000, chunk_overlap_token_size=300,
                tiktoken_model_name='o200k_base')


def query_params():
    from graphrag.base import QueryParam
    return QueryParam(**{k:METHOD[k] for k in
                         ('mode','top_k','topk1','et_top_k','max_token_for_text_unit','response_type')})


def local_embedding():
    os.environ['DYGRAG_CONFIG_PATH'] = str(CFG)
    from experiments.temporal583 import embedding
    require(embedding.CONFIG == C, 'Wrong embedding configuration in this interpreter')
    return embedding


def make_graph(index, callback):
    from graphrag import GraphRAG
    rag = GraphRAG(working_dir=str(index), **graph_options(),
                   embedding_func=local_embedding().local_bge_m3_embedding,
                   best_model_func=callback, cheap_model_func=callback)
    require(rag.cross_encoder is not None and rag.enable_ce_rerank
            and not rag.enable_bm25_reranking, 'Native CE unavailable')
    return rag


def bind_time(response, role):
    """Normalize only the time fields in a working copy. Keep the original receipt."""
    if role == 'final_answer_or_global_reduce':
        return response
    try:
        data = json.loads(response)
    except json.JSONDecodeError:
        # Native DyG also accepts JSON inside Markdown fences.
        start,stop = response.find('{'), response.rfind('}')
        if start < 0 or stop < start:
            raise ValueError('Missing JSON object')
        data = json.loads(response[start:stop+1])
    if role == 'build':
        require(isinstance(data.get('events'),list),'Missing events array')
        for e in data['events']:
            if isinstance(e,dict):
                e['time'] = normalize_time(e.get('time'))
    else:
        for field in ('start_time','end_time'):
            times = data.get('time_constraints') or {}
            if times.get(field):
                times[field] = normalize_time(times[field])
    return json.dumps(data,ensure_ascii=False)


def event_prompt(chunk):
    from graphrag.prompt import PROMPTS
    title = chunk.get('doc_title')
    content = ("Title: "+title+"\n\n" if title else "")+chunk['content']
    return PROMPTS['dynamic_event_units'].replace('{input_text}',content)


class EventRequests:
    """One terminal receipt per window. Recover from the full request before re-parsing."""
    def __init__(self,folder,chunks,send,*,sleep=asyncio.sleep,log=None):
        self.folder = Path(folder)
        self.folder.mkdir(parents=True,exist_ok=True)
        self.send = send
        self.sleep = sleep
        self.log = log
        self.reused = set()
        self.by_prompt = {digest(event_prompt(c)):k for k,c in chunks.items()}
        require(len(chunks)==len(self.by_prompt),'Duplicate event prompts require explicit window routing')
        self.replayed = 0
        self.blocked = []
        for key,c in chunks.items():
            path=self.folder/(key+'.json')
            if path.exists():
                self.validate(read(path),key,self.request(event_prompt(c)))

    @staticmethod
    def request(prompt):
        return dict(url=COMMON['model_roles']['build']['chat_completions_url'],
                    body=request_body('build',prompt))

    @staticmethod
    def validate(rec,key,request):
        h=digest(json.dumps(request,sort_keys=True,ensure_ascii=False))
        require(rec['window']==key and rec['request_sha256']==h and rec['request']==request,
                'Window or complete request changed: '+key)
        require(len(rec['attempts']) <= EXEC['build_retries']+1 and all(
            a['attempt']==i for i,a in enumerate(rec['attempts'],1)), 'Attempt sequence: '+key)

    @staticmethod
    def parse(reply):
        result = bind_time(reply,'build')
        events = json.loads(result)['events']
        require(all(isinstance(e,dict) and isinstance(e.get('sentence'),str)
                    and e['sentence'].strip() for e in events), 'Invalid event record')
        return result

    async def __call__(self,prompt,**kwargs):
        key=self.by_prompt[digest(prompt)]
        path=self.folder/(key+'.json')
        request=self.request(prompt)
        if path.exists():
            rec=read(path)
            self.validate(rec,key,request)
            if rec['status']!='retry':
                self.replayed += 1
                if rec['status']=='received':
                    self.reused.add(key)
                    return self.parse(rec['response'])
                self.blocked.append(key)
                raise RuntimeError('Previous window status: '+rec['status'])
        else:
            rec=dict(window=key,request=request,attempts=[],
                     request_sha256=digest(json.dumps(request,sort_keys=True,ensure_ascii=False)))
        limit=1+EXEC['build_retries']
        while len(rec['attempts']) < limit:
            if rec['attempts']:
                delay=rec['attempts'][-1]['retry_delay_seconds']
                if self.log:
                    self.log(f"{key} | 重试 {len(rec['attempts'])}/{limit-1} | 等待 {delay} 秒")
                await self.sleep(delay)
            number=len(rec['attempts'])+1
            attempt=dict(attempt=number,client_request_id=str(uuid.uuid4()),status='pending',
                         timestamp_utc=datetime.now(timezone.utc).isoformat(),
                         usage=None,provider_request_id=None,http_status=None,latency_ms=None)
            rec['attempts'].append(attempt)
            rec['status']='pending'
            write_json(path,rec)
            start=time.perf_counter()
            try:
                response=await self.send(key,request,attempt['client_request_id'])
            except Exception as exc:
                attempt.update(status='no_receipt',failure=type(exc).__name__)
            else:
                attempt.update(response)
                if attempt['status']=='success':
                    try:
                        parsed=self.parse(attempt['content'])
                    except (ValueError,TypeError,KeyError,AttributeError):
                        attempt.update(status='invalid_response',failure='InvalidEventJSON')
                    else:
                        rec.update(status='received',response=attempt['content'])
            attempt['latency_ms']=round((time.perf_counter()-start)*1000,3)
            if rec['status']=='received':
                write_json(path,rec)
                return parsed
            if number==limit or attempt['status']=='refusal':
                rec['status']='failed'
            else:
                rec['status']='retry'
                attempt['retry_delay_seconds']=max(min(2**(number-1),30),
                                                    attempt.get('retry_after_seconds',0))
            write_json(path,rec)
            if rec['status']=='failed':
                break
        self.blocked.append(key)
        last=rec['attempts'][-1]
        raise RuntimeError(f"{len(rec['attempts'])} attempts, {last['status']}, "
                           f"HTTP {last['http_status']}, {last.get('failure','')}")


async def insert_fixed(rag,docs,chunks,requests,records,progress):
    from graphrag._op import extract_events
    require(not await rag.full_docs.all_keys() and not await rag.text_chunks.all_keys(),
            'Use a fresh index, including on receipt replay')
    await rag._insert_start()
    try:
        # Native ID-only checkpoint reuse cannot detect prompt changes.
        graph,stats=await extract_events(chunks,rag.event_dynamic_graph,rag.events_vdb,{
            **rag.get_config_dict(),'best_model_func':requests,'chunk_record_dir':str(records),
            'resume_chunk_records':False,'event_extraction_concurrency':EXEC['build_workers'],
            'progress_callback':progress})
        require(graph is not None and not stats.get('failed') and stats['total_chunks']==len(chunks),
                'Native extraction incomplete')
        require(stats['relationships']['processes']==1,'Expected sequential edges')
        require(all((records/(k+'.json')).is_file() for k in chunks),'Missing window checkpoint')
        await rag.full_docs.upsert(docs)
        await rag.text_chunks.upsert(chunks)
        return stats
    finally:
        await rag._insert_done()
