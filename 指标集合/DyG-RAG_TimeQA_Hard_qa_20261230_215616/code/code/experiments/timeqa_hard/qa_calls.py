"""TimeQA-Hard native evidence and durable, individually journaled Terra attempts."""
import asyncio
import json
import re
import time
import uuid

import httpx2 as httpx

from .controlled_build import bind_time, request_body, wait_retry
from .inputs import C, COMMON, EXEC, digest, read, require
from .run_build_timeqa_hard import now, write_json

PLAN = 'query_keywords'  # DyG jointly extracts entities and times, no separate planner.
ANSWER = 'final_answer_or_global_reduce'
ONLINE = COMMON['model_roles']['online']
URL = ONLINE['chat_completions_url']
QA_RETRIES = EXEC['application_retries']


def receipt_ref(i,role,attempt=1):
    suffix='' if attempt==1 else f'_{attempt:02d}'
    return f'ledger/{i:04d}_{role}{suffix}.json'


def stage_history(run,i,qid,role):
    rows=[]
    while True:
        path=run/receipt_ref(i,role,len(rows)+1)
        if not path.exists():
            return rows
        row=read(path)
        check_row(row,qid,role)
        require(row['attempt']==len(rows)+1 and row['max_retries']==QA_RETRIES and
                0<=row['retries']<=QA_RETRIES,'Invalid attempt')
        if rows:
            prev=rows[-1]
            require(prev['status'] in ('FAILED','NO_RECEIPT') and not prev.get('refusal')
                    and row.get('previous_request_id')==prev['client_request_id']
                    and row['request_sha256']==prev['request_sha256'], 'Invalid replay chain')
            if row.get('manual_resend'):
                require(row['retries']==0,'Manual retry must start a new budget')
            else:
                require(prev.get('finished_at') and row['retries']==prev['retries']+1,'Retry gap')
        else:
            require(not row['retries'] and not row.get('manual_resend') and
                    not row.get('previous_request_id'),'Missing initial attempt')
        rows.append(row)


def history(run,i,qid):
    rows=stage_history(run,i,qid,PLAN)
    if rows and rows[-1]['status']=='OK':
        rows.extend(stage_history(run,i,qid,ANSWER))
    return rows


def proxy(encoder, obj):
    return len(encoder.encode(json.dumps(obj, ensure_ascii=False, sort_keys=True),
                              disallowed_special=())) + 32


def source(chunks, key):
    c = chunks[key]
    return dict(chunk_id=key, document_id=c['source_document_id'], start=c['source_start'],
                end=c['source_end'], source_sha256=c['source_sha256'])


def evidence(trace, chunks, encoder):
    """Reproduce the native renderer byte for byte before applying the joint budget."""
    from graphrag.prompt import PROMPTS, GRAPH_FIELD_SEP
    ranked = [dict(rank=r['rank'], unit_id=r['window_id'], kind='chunk',
                   score=r['event_frequency'], sources=[source(chunks, r['window_id'])])
              for r in trace['native_source_ranking']]
    scores = {r['unit_id']:r['score'] for r in ranked}
    static = ('static', None, '', 'unknown')
    events = sorted(trace['final_events'], key=lambda e: '' if e['timestamp'] in static else e['timestamp'])
    parts = []
    for i,e in enumerate(events, 1):
        date = 'Static' if e['timestamp'] in static else e['timestamp']
        text = f"Event #{i} [{date}]: {e['sentence']}"
        refs = [source(chunks, k.strip()) for k in e['source_id'].split(GRAPH_FIELD_SEP) if k.strip()]
        require(refs, 'Unmapped event')
        parts.append(dict(kind='event', unit_id=e['id'], score=None, sources=refs, text=text))
    windows = []
    for c in trace['delivered_evidence']:
        if c['delivered']:
            k = c['window_id']
            require(c['content']==chunks[k]['content'].strip(), 'Window text changed')
            windows.append(dict(kind='chunk', unit_id=k, score=scores[k], sources=[source(chunks,k)],
                                text=f"## Chunk {len(windows)+1}\n"+c['content']))

    template = PROMPTS['dynamic_QA']
    head, tail = template.split('# EVENTS\n')
    prefix = head.format(question=trace['query'])
    suffix = tail.split('{chunks_data}')[1]
    drops = list(trace['capacity_drops'])
    while True:
        context = '# EVENTS\n'
        delivered = []
        def append(unit):
            nonlocal context
            start = len(context)
            context += unit['text']
            delivered.append(dict(**unit, rank=len(delivered)+1, context_start=start, context_end=len(context)))
        for j,item in enumerate(parts):
            if j:
                context += '\n'
            append(item)
        context += '\n\n# TEXT CHUNKS\n'
        for item in windows:
            append(item)
            context += '\n\n'
        if not windows:
            context += 'No relevant chunks found.'
        prompt = prefix + context + suffix
        if len(drops)==len(trace['capacity_drops']):
            require(prompt==trace['context'], 'Native Time-CoT rendering mismatch')
        size = proxy(encoder, context)
        body_size = proxy(encoder, request_body(ANSWER, prompt))
        if size<=COMMON['evidence_proxy_limit'] and body_size<=COMMON['answer_request_proxy_limit']:
            break
        require(windows or parts, 'Prompt alone exceeds answer budget')
        last = (windows or parts).pop()
        drops.append(dict(unit_id=last['unit_id'], kind=last['kind'], reason='joint_budget',
                          evidence_tokens=size, request_tokens=body_size))
    trace.update(capacity_drops=drops, evidence_tokens=size, answer_request_tokens=body_size)
    return prompt, dict(ranked=ranked, delivered=delivered, answer_context=context,
                        context_sha256=digest(context), context_message_index=0,
                        message_start=len(prefix), message_end=len(prefix)+len(context))


def signature(request):
    return digest(json.dumps(request, sort_keys=True, ensure_ascii=False))


def check_row(row, qid, role):
    req = row['request']
    require(row['query_id']==qid and row['role']==role and req['url']==URL and
            req['body']==request_body(role,req['body']['messages'][0]['content']) and
            row['request_sha256']==signature(req), 'Request journal mismatch')


def decode(row):
    data = json.loads(row['provider_response'])
    row.update(provider_request_id=row['provider_request_id'] or data.get('id'),
               actual_model=data.get('model'), usage=data.get('usage'))
    if row['http_status']!=200:
        return
    choice = data['choices'][0]
    msg = choice['message']
    text = msg.get('content') or msg.get('refusal') or ''
    require(isinstance(text,str), 'Unexpected content')
    reason = choice.get('finish_reason')
    row.update(visible_content=text, finish_reason=reason, refusal=msg.get('refusal'))
    if msg.get('refusal') or reason in ('content_filter','sensitive'):
        if text.strip():
            row.update(status='ABSTAIN', error=None)
        else:
            row.update(status='FAILED', refusal=True, error='provider_refusal_without_text')
    elif not text.strip() or reason=='length':
        row.update(status='FAILED', error='empty_or_truncated')
    elif row['role']==PLAN:
        normalized = bind_time(text, PLAN)
        obj = json.loads(normalized)
        require(isinstance(obj.get('time_constraints'),dict) and
                isinstance(obj.get('entities'),list) and all(isinstance(e,str) for e in obj['entities']), 'Invalid native extraction')
        row.update(status='OK', normalized=normalized, error=None)
    else:
        refused = re.match(r"^(?:unknown\b|i (?:do not know|don't know|cannot answer)\b|"
                           r"not (?:enough information|provided|specified|available)\b|"
                           r"insufficient (?:information|evidence)\b|cannot be determined\b)",
                           text.lstrip(' \t\r\n*#'), re.I)
        row.update(status='ABSTAIN' if refused else 'OK', error=None)


class StopQuestion(Exception):
    pass


def observe_retrieval(rag):
    """Capture intermediate scores and expansion order without changing native selection."""
    search = rag.events_vdb.time_weighted_query
    predict = rag.cross_encoder.predict
    expand = rag.event_dynamic_graph.get_node_edges

    async def timed(**kw):
        trace = rag.last_query_trace
        try:
            rows = await search(**kw)
        except Exception as exc:
            trace['retrieval_error'] = type(exc).__name__
            raise
        trace.setdefault('time_probes',[]).append(dict(
            timestamp=kw['timestamp'],time_weight=kw['time_weight'],top_k=kw['top_k'],
            scores=[[r['id'],r['distance']] for r in rows]))
        return rows

    def ce(pairs,*args,**kw):
        trace = rag.last_query_trace
        try:
            scores = predict(pairs,*args,**kw)
        except Exception as exc:
            trace['retrieval_error'] = type(exc).__name__
            raise
        trace.setdefault('ce_batches',[]).append(dict(
            size=len(pairs),text_sha256=[digest(pair[1]) for pair in pairs],scores=scores))
        return scores

    async def neighbors(node):
        edges = await expand(node)
        rag.last_query_trace.setdefault('walk_expansions',[]).append(
            dict(node=node,neighbors=[v if u==node else u for u,v in edges or []]))
        return edges

    rag.events_vdb.time_weighted_query = timed
    rag.cross_encoder.predict = ce
    rag.event_dynamic_graph.get_node_edges = neighbors


class Calls:
    def __init__(self, run, i, q, rag, chunks, encoder, client, token, *, sleep=asyncio.sleep, log=None):
        self.run, self.i, self.q = run, i, q
        self.rag, self.chunks, self.encoder = rag, chunks, encoder
        self.client, self.token = client, token
        self.rows = []
        self.proof = None
        self.reused = []
        self.retrieval_ms = None
        self.approved_id = None
        self.sleep, self.log = sleep, log

    async def __call__(self, prompt, **kwargs):
        role = PLAN if not self.rows else ANSWER
        trace = self.rag.last_query_trace
        require((not self.rows or self.rows[-1]['role']==PLAN) and
                trace['query']==self.q['question'], 'Unexpected callback')
        if role==PLAN:
            require('Current date for reference: static' in prompt and 'response_format' in kwargs,
                    'Unexpected time reference or planning prompt')
        else:
            self.retrieval_ms = round((time.perf_counter()-self.plan_end)*1000,3)
            require('retrieval_error' not in trace and
                    (not trace['native_seed_ranking'] or trace['final_events']),
                    'Native retrieval failed. Resume after checking the local model and graph.')
            require(prompt==trace['context'] and trace['prompt_template']=='dynamic_QA', 'Unexpected QA prompt')
            prompt, self.proof = evidence(trace,self.chunks,self.encoder)
        req = dict(url=URL, body=request_body(role,prompt))
        prior=stage_history(self.run,self.i,self.q['query_id'],role)
        if prior:
            require(prior[-1]['request']==req,'Refusing a changed request or answer context')
            self.reused.extend(r['client_request_id'] for r in prior)
            self.rows.extend(prior)
        row=prior[-1] if prior else None
        manual=bool(row and row['client_request_id']==self.approved_id)
        if manual:
            require(row['status'] in ('FAILED','NO_RECEIPT') and not row.get('refusal'),
                    'Only reviewed failures may be resent')
        while True:
            previous=row['client_request_id'] if row else None
            retry=0
            if row and not manual:
                if (row['status'] not in ('FAILED','NO_RECEIPT') or not row.get('finished_at')
                        or row['retries']>=QA_RETRIES or row.get('refusal')):
                    break
                retry=row['retries']+1
                await wait_retry(f"{self.q['query_id']} {role}",retry,row,self.sleep,self.log)
            attempt=row['attempt']+1 if row else 1
            path=self.run/receipt_ref(self.i,role,attempt)
            require(role!=PLAN or not (self.run/receipt_ref(self.i,ANSWER)).exists(),
                    'Missing previous receipt')
            row = dict(query_id=self.q['query_id'], role=role, request=req, request_sha256=signature(req),
                       client_request_id=str(uuid.uuid4()), timestamp=now(), provider_request_id=None,
                       attempt=attempt, retries=retry, previous_request_id=previous, max_retries=QA_RETRIES,
                       manual_resend=manual,
                       input_proxy_tokens=proxy(self.encoder,req['body']), http_status=None,
                       latency_ms=None, usage=None, status='NO_RECEIPT', error='interrupted_or_pending')
            write_json(path,row)  # An interrupted reservation must never be billed a second time.
            start = time.perf_counter()
            try:
                resp = await self.client.post(URL,json=req['body'],headers={
                    'Authorization':'Bearer '+self.token,'X-Client-Request-Id':row['client_request_id']})
            except (httpx.RequestError,TimeoutError,OSError) as exc:
                row.update(error=type(exc).__name__)
            else:
                code = resp.status_code
                retry_after = resp.headers.get('retry-after','').strip()
                if retry_after.isdecimal() and len(retry_after)<=5:
                    row['retry_after_seconds'] = int(retry_after)
                row.update(http_status=code, provider_response=resp.text.replace(self.token,'[redacted]'),
                           provider_request_id=resp.headers.get('x-request-id'), status='FAILED',
                           error='rate_limit' if code==429 else f'http_{code}')
                try:
                    decode(row)
                except (ValueError,TypeError,KeyError,IndexError,AttributeError):
                    if code==200:
                        row.update(status='FAILED',error='invalid_response')
            row.update(finished_at=now(), latency_ms=round((time.perf_counter()-start)*1000,3))
            write_json(path,row)
            self.rows.append(row)
            manual=False
        if row['status']!='OK' and not (role==ANSWER and row['status']=='ABSTAIN'):
            raise StopQuestion
        self.plan_end = time.perf_counter()
        return row['normalized'] if role==PLAN else row['visible_content']


async def one(calls, param):
    start = time.perf_counter()
    rag = calls.rag
    rag.best_model_func = rag.cheap_model_func = calls
    try:
        await rag.aquery(calls.q['question'],param)
    except StopQuestion:
        pass
    last = calls.rows[-1]
    answer = last['role']==ANSWER
    status = last['status']
    error = last['error']
    if not answer and status=='ABSTAIN':
        status, error = 'FAILED', 'time_entity_refusal'
    raw = last.get('visible_content','') if answer else ''
    proof = calls.proof or dict(ranked=[],delivered=[],answer_context='',context_sha256=digest(''))
    if answer and last['http_status'] is None:
        proof = dict(ranked=proof['ranked'],delivered=[],answer_context='',context_sha256=digest(''))
    refs = [receipt_ref(calls.i,r['role'],r['attempt']) for r in calls.rows]
    result = dict(task_id=C['task_id'],**calls.q,status=status,raw_response=raw,
                  answer=raw if status in ('OK','ABSTAIN') else '',answer_items=None,
                  ledger_ref=refs[-1],ledger_refs=refs,error=error,
                  last_stage=last['role'],attempts=last['attempt'],stage_retries=last['retries'],usage=last['usage'] if answer else None,
                  latency_ms=last['latency_ms'] if answer else None, retrieval_ms=calls.retrieval_ms,
                  retrieval_status='OK' if answer else 'NOT_REACHED',
                  no_ranking_reason=None if proof['ranked'] else (
                      'no_native_windows' if answer else 'time_entity_stage_failed'),
                  no_delivery_reason=None if proof['delivered'] else (
                      'no_answer_request' if not answer else 'delivery_unknown' if last['http_status'] is None
                      else 'no_native_evidence'), **proof)
    trace = rag.last_query_trace.copy()
    trace.pop('context',None)
    trace.pop('delivered_evidence',None)
    trace['time_receipt']=next(ref for ref,r in reversed(list(zip(refs,calls.rows))) if r['role']==PLAN)
    trace['query_time_policy']='Native joint time/entity extraction, no separate time call or system clock'
    trace['endpoint_precision']={k:({4:'year',7:'month',10:'day'}.get(len(str(v)),'unknown')
                                   if v and v!='static' else 'open_or_unknown')
                                 for k,v in (trace.get('time_constraints') or {}).items()}
    trace.update(replayed_ids=calls.reused,request_ids=[r['client_request_id'] for r in calls.rows])
    return result, trace, time.perf_counter()-start
