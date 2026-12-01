"""Audited BUILD/ONLINE calls using the same private API configuration as TH-RAG."""
from __future__ import annotations

import asyncio
from datetime import datetime, timezone
from dataclasses import dataclass, field
import fcntl
import hashlib
import json
from pathlib import Path
import os
import threading
import time
import uuid

from .api_environment import api_env_path, read_api_environment
from .config import LLM_MAX_ASYNC, SOURCE_COMMIT, WORKSPACE
from .network import httpx, make_http_transport

_HTTP_SLOTS = threading.BoundedSemaphore(LLM_MAX_ASYNC)


def digest(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True).encode()).hexdigest()


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + '.' + uuid.uuid4().hex + '.tmp')
    with temporary.open('w', encoding='utf-8') as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2)
        stream.write('\n')
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(path)


def proxy_tokens(value):
    os.environ.setdefault('TIKTOKEN_CACHE_DIR', str(WORKSPACE / '.cache/tiktoken'))
    import tiktoken
    return len(tiktoken.get_encoding('o200k_base').encode(
        json.dumps(value, ensure_ascii=False, sort_keys=True), disallowed_special=())) + 32


class StageError(RuntimeError):
    def __init__(self, status, message, *, reference=None, details=None):
        super().__init__(message)
        self.status = status
        self.reference = reference
        self.details = details or {}

BUILD_STAGES = frozenset({'build_extraction', 'build_summary', 'build_glean', 'build_glean_check'})
ONLINE_LIMITS = {'query_keywords': 8192, 'final_answer': 65536}


@dataclass(frozen=True)
class LLMConfig:
    build_url: str
    build_api_key: str = field(repr=False)
    online_url: str
    online_api_key: str = field(repr=False)
    build_context_tokens: int
    online_context_tokens: int
    build_max_output_tokens: int
    online_max_output_tokens: int
    build_capacity_source: str
    online_capacity_source: str
    api_env_file: str = ''
    timeout_seconds: int = 600
    build_model: str = 'glm-5.3-flash'
    online_model: str = 'gpt-5.6-terra'

    @classmethod
    def from_environment(cls, path=None, *, file_only=False):
        settings = read_api_environment(path, file_only=file_only)
        names = ('build_url', 'build_api_key', 'online_url', 'online_api_key',
                 'build_context_tokens', 'online_context_tokens',
                 'build_max_output_tokens', 'online_max_output_tokens',
                 'build_capacity_source', 'online_capacity_source')
        values = {name: settings['TH_RAG_' + name.upper()] for name in names}
        for name in names:
            if name.endswith('_tokens'):
                values[name] = int(values[name] or '0')
        return cls(**values, api_env_file=str(api_env_path(path)),
                   timeout_seconds=int(os.getenv('TH_RAG_TIMEOUT_SECONDS', '600')))

    def public(self):
        return {
            'build_model': self.build_model, 'online_model': self.online_model,
            'build_url': self.build_url, 'online_url': self.online_url,
            'build_context_tokens': self.build_context_tokens,
            'online_context_tokens': self.online_context_tokens,
            'build_max_output_tokens': self.build_max_output_tokens,
            'online_max_output_tokens': self.online_max_output_tokens,
            'build_capacity_source': self.build_capacity_source,
            'online_capacity_source': self.online_capacity_source,
            'api_env_file': self.api_env_file, 'timeout_seconds': self.timeout_seconds,
            'reasoning_effort': 'low', 'n': 1, 'stream': False,
            'http_concurrency': LLM_MAX_ASYNC, 'transport_retries': 0, 'application_retries': 0,
            'online_output_limits': ONLINE_LIMITS, 'build_output_limit': 65536,
            'temperature_and_top_p': 'omitted', 'evidence_proxy_limit': 65536,
            'request_proxy_limit': 81920, 'native_keywords_format': 'delimiter text, not JSON',
        }

    def require_role(self, role):
        if not getattr(self, role + '_url') or not getattr(self, role + '_api_key'):
            raise ValueError(role.upper() + ' URL/key is missing in the shared TH-RAG API configuration')
        if (getattr(self, role + '_context_tokens') <= 0
                or getattr(self, role + '_max_output_tokens') <= 0
                or not getattr(self, role + '_capacity_source').strip()):
            raise ValueError(role.upper() + ' provider capacity/source is not configured')
        if self.timeout_seconds <= 0:
            raise ValueError('TH_RAG_TIMEOUT_SECONDS must be positive')


def wire_body(config, stage, messages):
    if stage not in BUILD_STAGES and stage not in ONLINE_LIMITS:
        raise ValueError('Explicit supported HyperGraphRAG request_stage is required')
    build = stage in BUILD_STAGES
    body = {'model': config.build_model if build else config.online_model,
            'messages': messages, 'reasoning_effort': 'low', 'n': 1, 'stream': False}
    if build and getattr(config, 'build_wire_format', 'glm') == 'gpt_chat':
        body['max_completion_tokens'] = 65536
    elif build:
        body.update(max_tokens=65536, thinking={'type': 'enabled'}, response_format={'type': 'text'})
    else:
        body['max_completion_tokens'] = ONLINE_LIMITS[stage]
    return body


def capacity_check(config, stage, body, evidence=None):
    role = 'build' if stage in BUILD_STAGES else 'online'
    config.require_role(role)
    request_count = proxy_tokens(body)
    evidence_count = proxy_tokens(evidence) if evidence is not None else None
    accounting = {'request_proxy_tokens': request_count, 'evidence_proxy_tokens': evidence_count,
                  'request_proxy_limit': 81920, 'evidence_proxy_limit': 65536, 'drops': [],
                  'provider_context_tokens': getattr(config, role + '_context_tokens'),
                  'provider_max_output_tokens': getattr(config, role + '_max_output_tokens'),
                  'provider_capacity_source': getattr(config, role + '_capacity_source'),
                  'reserved_output_tokens': body.get('max_tokens', body.get('max_completion_tokens'))}
    reason = None
    if stage == 'final_answer' and (evidence is None or evidence_count > 65536 or request_count > 81920):
        reason = 'final_evidence_or_request_exceeds_common_capacity'
    elif accounting['reserved_output_tokens'] > accounting['provider_max_output_tokens']:
        reason = 'required_output_exceeds_confirmed_provider_output_capacity'
    elif request_count + accounting['reserved_output_tokens'] > accounting['provider_context_tokens']:
        reason = 'request_plus_reserved_output_exceeds_provider_context_capacity'
    if reason:
        accounting['rejection_reason'] = reason
        raise StageError('CAPACITY_ERROR', reason, details=accounting)
    return accounting


def prepare_messages(prompt, system_prompt=None, history_messages=None, *, request_stage=None,
                     evidence=None, **kwargs):
    """Shared wire-message validation for original calls and audited recovery."""
    native_target = kwargs.pop('max_tokens', None)
    kwargs.pop('hashing_kv', None)
    if kwargs.pop('stream', False):
        raise ValueError('Streaming is disabled for this baseline')
    if kwargs:
        raise ValueError('Unapproved LLM request options: ' + ', '.join(sorted(kwargs)))
    if request_stage not in BUILD_STAGES and request_stage not in ONLINE_LIMITS:
        raise ValueError('Explicit supported HyperGraphRAG request_stage is required')
    if not isinstance(prompt, str) or (system_prompt is not None and not isinstance(system_prompt, str)):
        raise ValueError('Native prompt and system_prompt must be text')
    if request_stage == 'build_summary' and native_target is not None:
        if type(native_target) is not int or native_target <= 0:
            raise ValueError('Native summary length target must be a positive integer')
        prompt += '\nTarget summary length: at most ' + str(native_target) + ' tokens.'
    messages = ([{'role': 'system', 'content': system_prompt}] if system_prompt else [])
    for message in history_messages or []:
        if (not isinstance(message, dict) or message.get('role') not in {'user', 'assistant', 'system'}
                or not isinstance(message.get('content'), str)):
            raise ValueError('Unsupported native history message')
        messages.append({'role': message['role'], 'content': message['content']})
    messages.append({'role': 'user', 'content': prompt})
    if request_stage == 'final_answer' and (not isinstance(evidence, str)
            or not isinstance(system_prompt, str) or evidence not in system_prompt):
        raise ValueError('Final Answer must include its exact delivered evidence in system_prompt')
    return messages, native_target


class LLMRouter:
    """One callback for explicitly tagged native calls; never infer roles from prompts."""

    def __init__(self, working_dir, *, config=None, transport=None):
        self.directory = Path(working_dir).resolve() / 'runtime/llm'
        self._config = config
        self._transport = transport
        self._lock = threading.RLock()
        self.http = None
        self.records = []
        self.dependencies = None

    @property
    def config(self):
        with self._lock:
            if self._config is None:
                self._config = LLMConfig.from_environment()
            return self._config

    def _initialize(self):
        with self._lock:
            if self.http is not None:
                return
            root = Path(__file__).resolve().parents[1]
            paths = sorted((root / 'temporal583_runtime').glob('*.py')) + sorted((root / 'hypergraphrag').glob('*.py'))
            self.dependencies = {'method': 'HyperGraphRAG', 'source_commit': SOURCE_COMMIT,
                                 'config': self.config.public(),
                                 'source_sha256': {str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}}
            write_json(self.directory / 'dependencies' / (digest(self.dependencies) + '.json'), self.dependencies)
            write_json(self.directory / 'resolved_config.json', self.dependencies)
            self.http = httpx.Client(
                transport=self._transport if self._transport is not None else make_http_transport(),
                timeout=self.config.timeout_seconds, follow_redirects=False, trust_env=False)

    def _redact(self, value):
        if isinstance(value, dict):
            return {key: ('[REDACTED]' if key.casefold() in {'authorization', 'api_key', 'build_api_key', 'online_api_key'}
                          else self._redact(item)) for key, item in value.items()}
        if isinstance(value, list):
            return [self._redact(item) for item in value]
        if isinstance(value, str):
            for key in (self.config.build_api_key, self.config.online_api_key):
                if key:
                    value = value.replace(key, '[REDACTED]')
        return value

    def _save(self, path, record):
        write_json(path, self._redact(record))

    def _reference(self, path, record, reused):
        event = {key: record.get(key) for key in ('request_hash', 'stage', 'role', 'object_id', 'status',
                 'dispatch_count', 'usage', 'usage_state', 'cost', 'cost_state', 'latency_seconds',
                 'finish_reason', 'http_status', 'request_id', 'response_model', 'capacity')}
        event.update(reference=str(path), cache_reuse=reused)
        with self._lock:
            self.records.append(event)

    async def __call__(self, prompt, system_prompt=None, history_messages=None, *, request_stage=None,
                       object_id=None, evidence=None, **kwargs):
        messages, native_target = prepare_messages(prompt, system_prompt, history_messages,
            request_stage=request_stage, evidence=evidence, **kwargs)
        return await asyncio.to_thread(self.complete, request_stage, messages,
                                       object_id=object_id, evidence=evidence, native_target=native_target)

    def complete(self, stage, messages, *, object_id=None, evidence=None, native_target=None):
        body = wire_body(self.config, stage, messages)
        role = 'build' if stage in BUILD_STAGES else 'online'
        self.config.require_role(role)
        self._initialize()
        identity = {'dependencies': digest(self.dependencies), 'stage': stage, 'body': body,
                    'object_id': object_id, 'evidence_sha256': digest(evidence) if evidence is not None else None}
        request_hash = digest(identity)
        path = self.directory / 'requests' / (request_hash + '.json')
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.with_suffix('.lock').open('a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            if path.is_file():
                record = json.loads(path.read_text(encoding='utf-8'))
                self._reference(path, record, True)
                if record['status'] != 'OK':
                    raise StageError(record['status'], 'Saved failed/unknown request is not replayed', reference=str(path))
                return record['content']
            record = {'method': 'HyperGraphRAG', 'request_hash': request_hash, 'stage': stage, 'role': role,
                      'object_id': object_id, 'endpoint': getattr(self.config, role + '_url'), 'request': body,
                      'dependency_hash': digest(self.dependencies), 'dispatch_count': 0, 'status': 'NOT_DISPATCHED',
                      'created_at': datetime.now(timezone.utc).isoformat(), 'usage': None, 'usage_state': 'NOT_DISPATCHED',
                      'native_length_target': native_target, 'cost': None, 'cost_state': 'UNKNOWN_NO_VERIFIED_PRICE'}
            try:
                record['capacity'] = capacity_check(self.config, stage, body, evidence)
            except StageError as error:
                record.update(status=error.status, capacity=error.details)
                self._save(path, record)
                self._reference(path, record, False)
                error.reference = str(path)
                raise
            # The semaphore covers only actual HTTP dispatches, across every router.
            with _HTTP_SLOTS:
                record.update(status='DISPATCH_UNKNOWN', dispatch_count=1, usage_state='UNKNOWN')
                self._save(path, record)
                started = time.perf_counter()
                try:
                    response = self.http.post(record['endpoint'],
                        headers={'Authorization': 'Bearer ' + getattr(self.config, role + '_api_key'),
                                 'Content-Type': 'application/json'},
                        content=json.dumps(body, ensure_ascii=False, sort_keys=True).encode())
                    record.update(http_status=response.status_code, raw_response=response.text,
                                  retry_after=response.headers.get('retry-after'),
                                  response_sha256=hashlib.sha256(response.content).hexdigest(),
                                  request_id=response.headers.get('x-request-id') or response.headers.get('request-id'))
                    try:
                        payload = response.json()
                    except ValueError:
                        payload = None
                    record['response'] = payload
                    if isinstance(payload, dict):
                        record.update(usage=payload.get('usage'),
                                      usage_state='REPORTED' if payload.get('usage') is not None else 'UNKNOWN',
                                      response_model=payload.get('model'), response_id=payload.get('id'))
                    if not response.is_success:
                        record['status'] = 'PROVIDER_ERROR'
                    else:
                        try:
                            choice = payload['choices'][0]
                            content = choice['message'].get('content')
                            record.update(finish_reason=choice.get('finish_reason'),
                                          content=content if isinstance(content, str) else '')
                            finish = record['finish_reason']
                            if finish in {'length', 'max_tokens', 'repeat', 'repetition'}:
                                record['status'] = 'TRUNCATED'
                            elif finish == 'content_filter':
                                record['status'] = 'PROVIDER_ERROR'
                            elif not record['content'].strip():
                                record['status'] = 'EMPTY'
                            elif finish not in {'stop', 'end_turn', 'eos_token'}:
                                record['status'] = 'UNPARSED'
                            else:
                                record['status'] = 'OK'
                        except (TypeError, KeyError, IndexError, AttributeError):
                            record['status'] = 'UNPARSED'
                except httpx.HTTPError as error:
                    record.update(status='DISPATCH_UNKNOWN', error_type=type(error).__name__)
                finally:
                    record['latency_seconds'] = time.perf_counter() - started
                    self._save(path, record)
            self._reference(path, record, False)
            if record['status'] != 'OK':
                raise StageError(record['status'], stage + ': ' + record['status'], reference=str(path))
            return record['content']

    def close(self):
        if self.http is not None:
            self.http.close()


def make_llm_func(working_dir, *, config=None, transport=None):
    # A function is preserved by dataclasses.asdict; a router containing locks is not.
    router = LLMRouter(working_dir, config=config, transport=transport)
    async def callback(*args, **kwargs):
        return await router(*args, **kwargs)
    callback.router = router
    return callback
