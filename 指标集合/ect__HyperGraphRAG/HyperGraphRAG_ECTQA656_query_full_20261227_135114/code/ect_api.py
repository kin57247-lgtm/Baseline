"""ECT-only transport. Exactly one HTTP attempt per new ledger file."""
import asyncio
import json
import re
import time
from contextvars import ContextVar
from datetime import datetime
from uuid import uuid4

import httpx
import tiktoken
from dotenv import dotenv_values
from filelock import FileLock, Timeout

from ect_data import COMMON, ROOT, ROLES, check, encode, read, save, sha

CURRENT = ContextVar('native_call')
SLOTS = ROOT.parent / '.complextr-api-slots'
STOP = {'NO_RECEIPT', 'RESERVED', 'REFUSED', 'UNKNOWN', 'AUTH_ERROR', 'PROVIDER_REJECTION'}


def now():
    return datetime.now().astimezone().isoformat(timespec='milliseconds')


def digest(value):
    return sha(encode(value).encode())


def proxy(value):
    return len(tiktoken.get_encoding(COMMON['tokenizer']).encode(encode(value), disallowed_special=())) + 32


def payload(stage, prompt, system=None):
    build = stage in ('extract','summary')
    role = ROLES['build' if build else 'online']
    messages = [{'role':'system','content':system}] if system else []
    messages.append({'role':'user','content':prompt})
    body = dict(model=role['model'], reasoning_effort=role['reasoning_effort'],
                stream=False, n=1, messages=messages)
    if build:
        body.update(thinking=role['thinking'], max_tokens=role['physical_output_limit'])
    else:
        key = 'query_keywords' if stage == 'keywords' else 'final_answer_or_global_reduce'
        body.update(max_completion_tokens=role['max_completion_tokens_by_role'][key])
    return body


class Failure(Exception):
    pass


def classify(code, raw):
    try:
        obj = json.loads(raw)
        if not isinstance(obj, dict):
            obj = {}
    except ValueError:
        obj = {}
    result = dict(usage=obj.get('usage'), provider_id=obj.get('id'), content='')
    status = 'HTTP_ERROR'
    if code == 200:
        status = 'INVALID_RESPONSE'
        try:
            choice = obj['choices'][0]
            msg = choice['message']
            finish = choice.get('finish_reason')
            content = msg.get('content') or msg.get('refusal') or ''
            result.update(content=content if isinstance(content,str) else '', finish_reason=finish)
            if msg.get('refusal') or finish in ('content_filter','sensitive'):
                status = 'REFUSED'
            elif finish == 'length':
                status = 'TRUNCATED'
            elif result['content'].strip().upper().strip(' .!') in ('UNKNOWN','I DO NOT KNOW',"I DON'T KNOW"):
                status = 'UNKNOWN'
            elif finish == 'stop' and result['content'].strip():
                status = 'OK'
        except (KeyError, IndexError, TypeError, AttributeError):
            pass
    elif code == 429:
        status = 'RATE_LIMIT'
    elif code in (401,403):
        status = 'AUTH_ERROR'
    if isinstance(obj.get('error'),dict) and str(obj['error'].get('code')) in ('1301','content_filter'):
        status = 'PROVIDER_REJECTION'
    return dict(result, status=status)


class Ledger:
    def __init__(self, folder, build, transport=None):
        self.root = folder
        self.build = build
        self.lock = asyncio.Lock()
        self.transport = transport
        self.url = ROLES['build' if build else 'online']['chat_completions_url']
        if transport is None:
            env = dotenv_values(ROOT.parent/'.env', encoding='utf-8-sig', interpolate=False)
            prefix = 'GRAPH_BUILD' if build else 'ANSWER'
            url = (env.get(prefix+'_API_URL') or '').strip().rstrip('/')
            self.key = (env.get(prefix+'_API_KEY') or '').strip()
            check(url.removesuffix('/chat/completions')+'/chat/completions' == self.url and
                  re.fullmatch(r'[\x21-\x7e]+', self.key), 'Check ECT endpoint and credentials')

    async def send(self, body):
        if self.transport:
            return await self.transport(body)
        SLOTS.mkdir(exist_ok=True)
        while True:
            for i in range(COMMON['max_concurrent_api_calls_per_account']):
                try:
                    with FileLock(SLOTS/f'{i}.lock', timeout=0, thread_local=False):
                        async with httpx.AsyncClient(timeout=httpx.Timeout(1200, connect=30),
                                transport=httpx.AsyncHTTPTransport(retries=0, trust_env=False),
                                trust_env=False, follow_redirects=False) as client:
                            resp = await client.post(self.url, content=encode(body).encode(),
                                headers={'Authorization':'Bearer '+self.key,'Content-Type':'application/json'})
                            return resp.status_code, resp.text.replace(self.key,'[REDACTED]')
                except Timeout:
                    continue
            await asyncio.sleep(.25)

    def begin(self, sample, attempt):
        self.sample, self.attempt = sample, attempt
        self.calls, self.events, self.last = [], [], {}
        self.context = None
        self.blocked = None

    def observe(self, event, fields):
        if event in ('extract','summary'):
            CURRENT.set((event, fields['item']))
        if event == 'context':
            self.context = fields['context']
        self.events.append((event, fields))

    async def complete(self, prompt, system_prompt=None, **kwargs):
        stage, item = CURRENT.get() if self.build else (
            'answer' if system_prompt else 'keywords', self.sample)
        body = payload(stage, prompt, system_prompt)
        evidence = None
        tokens = proxy(body)
        if stage == 'answer':
            check(self.context is not None and self.context in system_prompt, 'Missing context')
            evidence = proxy(self.context)
            check(evidence <= COMMON['evidence_proxy_limit'] and
                  tokens <= COMMON['answer_request_proxy_limit'], 'Answer budget exceeded')
        async with self.lock:
            if self.blocked:
                raise Failure(self.blocked)
            rid = digest([self.url,stage,self.sample,item,body])
            directory = self.root/'ledger'/stage/rid[:2]
            directory.mkdir(parents=True,exist_ok=True)
            history = sorted(directory.glob(rid+'-*.json'))
            old = read(history[-1]) if history else None
            if old:
                check(old['body']==body and old['request_id']==rid, 'Ledger mismatch')
            reuse = old and (old['status'] in STOP or old['status']=='OK'
                             or old['attempt'] >= self.attempt)
            if reuse:
                row, path = old, history[-1]
            else:
                path = directory/f'{rid}-{len(history)+1:03}.json'
                row = dict(request_id=rid, attempt_id=uuid4().hex, sample=self.sample, item=item,
                           attempt=self.attempt, stage=stage, endpoint=self.url, body=body,
                           request_sha256=digest(body), request_tokens=tokens, evidence_tokens=evidence,
                           status='RESERVED', started=now(), usage=None, content='', latency_ms=None,
                           run_id=self.root.name)
                save(path,row)
                start = time.monotonic()
                try:
                    code, raw = await self.send(body)
                except (httpx.HTTPError, OSError, TimeoutError) as exc:
                    row.update(status='NO_RECEIPT', error=type(exc).__name__)
                else:
                    row.update(http_status=code, receipt=raw, **classify(code,raw))
                row.update(ended=now(),latency_ms=round((time.monotonic()-start)*1000))
                save(path,row)
            state = 'NO_RECEIPT' if row['status']=='RESERVED' else row['status']
            self.calls.append(dict(stage=stage, status=state, ref=path.relative_to(self.root).as_posix(),
                                   cached=bool(reuse), request_sha256=row['request_sha256']))
            self.last[stage] = row
            if state != 'OK':
                self.blocked = state
                raise Failure(state)
            return row['content']

    def reject_extraction(self):
        # HTTP 200 alone does not mean the official parser recovered usable structures.
        for ref in self.calls:
            if ref['stage']=='extract' and ref['status']=='OK':
                path = self.root/ref['ref']
                row = read(path)
                row['status'] = ref['status'] = 'UNPARSEABLE'
                save(path,row)
