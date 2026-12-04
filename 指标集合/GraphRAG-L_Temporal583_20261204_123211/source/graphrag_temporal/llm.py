"""Audited nonstreaming HTTP providers for GraphRAG, with no automatic replay."""
from __future__ import annotations

import asyncio
import contextvars
import fcntl
import hashlib
import json
import os
import threading
import time
import uuid
from contextlib import contextmanager
from pathlib import Path
from urllib.parse import urlsplit

import httpx
import tiktoken
from dotenv import dotenv_values

from .common import ROOT, V3_ROOT, now, sha256, write_json

BUILD_TYPE = "temporal_flash_build"
ONLINE_TYPE = "temporal_terra_online"
CALL_CONTEXT = contextvars.ContextVar("graphrag_call_context", default={})
_SLOTS = threading.BoundedSemaphore(8)
_METRICS_LOCK = threading.Lock()
_ACTIVE = 0
_PEAK = 0
_RUNTIME = None


def json_default(value):
    if hasattr(value, "tolist"):
        return value.tolist()
    if hasattr(value, "item"):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    raise TypeError(type(value).__name__)


def proxy_tokens(value):
    text = json.dumps(value, ensure_ascii=False, sort_keys=True)
    return len(tiktoken.get_encoding("o200k_base").encode(text, disallowed_special=())) + 32


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True, default=json_default).encode()).hexdigest()


@contextmanager
def call_context(**values):
    token = CALL_CONTEXT.set({**CALL_CONTEXT.get(), **values})
    try:
        yield
    finally:
        CALL_CONTEXT.reset(token)


class CallError(RuntimeError):
    def __init__(self, status, message, record=None):
        super().__init__(message)
        self.status, self.record = status, record


def read_settings():
    selected = Path(os.environ.get("GRAPHRAG_API_ENV_FILE", ROOT / "api.env"))
    source = dotenv_values(selected, interpolate=False)
    result = {}
    for stage in ["BUILD", "ONLINE"]:
        names = ["URL", "API_KEY", "CONTEXT_TOKENS", "MAX_OUTPUT_TOKENS", "CAPACITY_SOURCE"]
        values = {key: os.environ.get(f"TH_RAG_{stage}_{key}", source.get(f"TH_RAG_{stage}_{key}") or "") for key in names}
        url = urlsplit(values["URL"])
        if url.scheme != "https" or not url.hostname or url.username or url.password or url.query or url.fragment or not url.path.endswith("/chat/completions"):
            raise ValueError(f"Invalid {stage} endpoint; full HTTPS chat/completions URL required")
        if not values["API_KEY"]:
            raise ValueError(f"Missing {stage} API key")
        for key in ["CONTEXT_TOKENS", "MAX_OUTPUT_TOKENS"]:
            values[key] = int(values[key] or 0)
        if min(values["CONTEXT_TOKENS"], values["MAX_OUTPUT_TOKENS"]) <= 0 or not values["CAPACITY_SOURCE"]:
            raise ValueError(f"Missing confirmed {stage} capacity/source")
        result[stage.lower()] = values
    return result


def make_body(role, messages, json_output=False):
    build = role in {"graph_extraction", "description_summary", "community_report"}
    body = {"model": "glm-5.3-flash" if build else "gpt-5.6-terra", "messages": messages,
            "reasoning_effort": "low", "n": 1, "stream": False}
    if build:
        body.update(max_tokens=65536, thinking={"type": "enabled"})
    else:
        if role not in {"local_answer", "global_map", "global_reduce"}:
            raise ValueError(f"Unknown ONLINE role: {role}")
        body["max_completion_tokens"] = 8192 if role == "global_map" else 65536
    if json_output:
        body["response_format"] = {"type": "json_object"}
    return body


def check_capacity(role, body, settings, evidence=None):
    count = proxy_tokens(body)
    evidence_count = proxy_tokens(evidence) if evidence is not None else None
    output = body.get("max_tokens", body.get("max_completion_tokens"))
    result = {"request_proxy_tokens": count, "evidence_proxy_tokens": evidence_count,
              "evidence_type": type(evidence).__name__ if evidence is not None else None,
              "evidence_proxy_limit": 65536, "answer_request_proxy_limit": 81920,
              "provider_context_tokens": settings["CONTEXT_TOKENS"], "reserved_output_tokens": output,
              "provider_output_limit": settings["MAX_OUTPUT_TOKENS"], "capacity_source": settings["CAPACITY_SOURCE"],
              "counter": "tiktoken0.14.0/o200k_base/json.dumps(default separators)+32", "drops": []}
    if role in {"local_answer", "global_reduce"} and (evidence is None or evidence_count > 65536 or count > 81920):
        raise CallError("CAPACITY_ERROR", "Final evidence or full request exceeds common capacity", result)
    if output > settings["MAX_OUTPUT_TOKENS"] or count + output > settings["CONTEXT_TOKENS"]:
        raise CallError("CAPACITY_ERROR", "Request and output reservation exceed configured provider capacity", result)
    return result


class Runtime:
    def __init__(self, directory, dependencies, *, transport=None, settings=None):
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        self.settings = settings if settings is not None else read_settings()
        self.dependencies = dependencies
        self.run_hash = fingerprint(dependencies)
        self.events_lock = threading.Lock()
        self.events = []
        self.stop_dispatch = False
        self.proxy = os.environ.get("GRAPHRAG_PROXY_URL") or None
        self.http = httpx.Client(transport=transport if transport is not None else httpx.HTTPTransport(
            proxy=self.proxy, retries=0, trust_env=False), timeout=httpx.Timeout(1200, connect=30),
            trust_env=False, follow_redirects=False)
        write_json(self.directory / "dependencies.json", dependencies)

    def scrub(self, value):
        text = value if isinstance(value, str) else json.dumps(value, ensure_ascii=False, default=json_default)
        for settings in self.settings.values():
            if settings["API_KEY"]:
                text = text.replace(settings["API_KEY"], "[REDACTED]")
        return text

    def event(self, item):
        with self.events_lock:
            self.events.append(item)
            with (self.directory / "events.jsonl").open("a", encoding="utf-8") as stream:
                stream.write(self.scrub(item) + "\n")
                stream.flush()
                os.fsync(stream.fileno())

    def note(self, kind, data):
        self.event({"kind": kind, "at": now(), "context": CALL_CONTEXT.get(), **data})

    def complete(self, role, messages, *, json_model=None, json_output=False):
        global _ACTIVE, _PEAK
        stage = "build" if role in {"graph_extraction", "description_summary", "community_report"} else "online"
        settings = self.settings[stage]
        body = make_body(role, messages, json_output)
        context = dict(CALL_CONTEXT.get())
        key = fingerprint({"method": "GraphRAG-shared-build" if stage == "build" else context.get("method", "GraphRAG"),
                           "dependencies": self.dependencies, "role": role, "endpoint": settings["URL"], "body": body})
        folder = self.directory / "calls" / key
        folder.mkdir(parents=True, exist_ok=True)
        with (folder / "lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            record_path = folder / "record.json"
            if record_path.exists():
                record = json.loads(record_path.read_text())
                if record["status"] == "OK":
                    self.event({"kind": "cache_reuse", "role": role, "request_hash": key,
                                "record": str(record_path), "context": context, "dispatch_count": 0})
                    return self._result(record, folder, messages, json_model)
                raise CallError(record["status"], "Prior failed or unknown dispatch is not automatically replayed", str(record_path))
            record = {"request_hash": key, "role": role, "stage": stage, "status": "PREPARED", "created_at": now(),
                      "context": context, "endpoint": settings["URL"], "model_requested": body["model"], "retries": 0,
                      "dispatch_count": 0, "cost": None, "cost_state": "UNKNOWN_NO_VERIFIED_TARIFF"}
            write_json(folder / "request.json", body)
            record["request_sha256"] = sha256(folder / "request.json")
            try:
                record["capacity"] = check_capacity(role, body, settings, context.get("evidence"))
            except CallError as exc:
                record.update(status=exc.status, error=str(exc), capacity=exc.record)
                write_json(record_path, record)
                self.event({"kind": "call", **record, "record": str(record_path)})
                raise
            if self.stop_dispatch:
                raise CallError("CANCELLED", "A previous dispatch failed; further sends stopped")
            begin = time.perf_counter()
            with _SLOTS:
                if self.stop_dispatch:
                    raise CallError("CANCELLED", "A previous dispatch failed; further sends stopped")
                with _METRICS_LOCK:
                    _ACTIVE += 1
                    _PEAK = max(_PEAK, _ACTIVE)
                try:
                    record.update(status="DISPATCH_UNKNOWN", dispatched_at=now(), dispatch_count=1)
                    write_json(record_path, record)  # durable before send; crashes never silently replay
                    response = self.http.post(settings["URL"], headers={"Authorization": "Bearer " + settings["API_KEY"]}, json=body)
                    raw = self.scrub(response.text)
                    (folder / "response.txt").write_text(raw, encoding="utf-8")
                    record.update(http_status=response.status_code, response_sha256=sha256(folder / "response.txt"))
                    try:
                        payload = json.loads(raw)
                    except ValueError:
                        payload = {}
                    record["usage"] = payload.get("usage")
                    record["usage_state"] = "PROVIDER_REPORTED" if record["usage"] else "UNKNOWN"
                    record["model_returned"] = payload.get("model")
                    record["provider_request_id"] = response.headers.get("x-request-id") or payload.get("id")
                    if response.status_code >= 400:
                        raise CallError("PROVIDER_ERROR", f"HTTP {response.status_code}; see raw response")
                    if not payload.get("choices"):
                        raise CallError("EMPTY", "Provider response has no choices")
                    choice = payload["choices"][0]
                    record["finish_reason"] = choice.get("finish_reason")
                    message = choice.get("message", {})
                    content = message.get("content")
                    if record["finish_reason"] not in {"stop", "end_turn"}:
                        raise CallError("TRUNCATED", "Provider response did not end normally")
                    if not isinstance(content, str) or not content.strip():
                        raise CallError("EMPTY", "Provider returned no visible content")
                    if json_model is not None:
                        json_model.model_validate_json(strip_json_fence(content))
                    record.update(status="OK", content_sha256=fingerprint(content))
                except CallError as exc:
                    record.update(status=exc.status, error=str(exc))
                    self.stop_dispatch = True
                except httpx.RequestError as exc:
                    record.update(status="DISPATCH_UNKNOWN", error=type(exc).__name__)
                    self.stop_dispatch = True
                except Exception as exc:
                    record.update(status="UNPARSED", error=type(exc).__name__ + ": " + self.scrub(str(exc)))
                    self.stop_dispatch = True
                finally:
                    with _METRICS_LOCK:
                        _ACTIVE -= 1
                    record.update(completed_at=now(), latency_seconds=time.perf_counter() - begin)
                    write_json(record_path, record)
                    self.event({"kind": "call", **record, "record": str(record_path)})
            if record["status"] != "OK":
                raise CallError(record["status"], record.get("error", "LLM call failed"), str(record_path))
            return self._result(record, folder, messages, json_model)

    def _result(self, record, folder, messages, json_model):
        from graphrag.language_model.response.base import BaseModelOutput, BaseModelResponse
        raw = json.loads((folder / "response.txt").read_text())
        content = raw["choices"][0]["message"]["content"]
        return BaseModelResponse(output=BaseModelOutput(content=content, full_response=raw),
            parsed_response=json_model.model_validate_json(strip_json_fence(content)) if json_model is not None else None,
            history=[*messages, {"role": "assistant", "content": content}], metrics=raw.get("usage"))

    def summary(self):
        calls = [json.loads(path.read_text()) for path in self.directory.glob("calls/*/record.json")]
        roles = {}
        for call in calls:
            role = roles.setdefault(call["role"], {"sent": 0, "ok": 0, "failed": 0, "prompt_tokens": 0,
                                                  "completion_tokens": 0, "reasoning_tokens": 0, "unknown_usage": 0})
            role["sent"] += call.get("dispatch_count", 0)
            role["ok" if call["status"] == "OK" else "failed"] += 1
            usage = call.get("usage") or {}
            role["unknown_usage"] += not bool(usage)
            for field in ["prompt_tokens", "completion_tokens"]:
                role[field] += usage.get(field, 0) or 0
            role["reasoning_tokens"] += (usage.get("completion_tokens_details") or {}).get("reasoning_tokens", 0) or 0
        latencies = sorted(c["latency_seconds"] for c in calls if "latency_seconds" in c)
        result = {"roles": roles, "physical_calls": sum(c.get("dispatch_count", 0) for c in calls),
                  "cache_reuse_events": sum(e["kind"] == "cache_reuse" for e in self.events),
                  "peak_concurrent_requests": _PEAK, "concurrency_limit": 8, "automatic_retries": 0,
                  "p50_seconds": latencies[len(latencies)//2] if latencies else None,
                  "p95_seconds": latencies[min(len(latencies)-1, int(len(latencies)*.95))] if latencies else None,
                  "cost": None, "cost_state": "UNKNOWN_NO_VERIFIED_TARIFF"}
        write_json(self.directory / "summary.json", result)
        return result


def strip_json_fence(content):
    content = content.strip()
    if content.startswith("```json\n") and content.endswith("\n```"):
        return content[8:-4]
    if content.startswith("```\n") and content.endswith("\n```"):
        return content[4:-4]
    return content


def configure_runtime(directory, dependencies, **kwargs):
    global _RUNTIME
    _RUNTIME = Runtime(directory, dependencies, **kwargs)
    return _RUNTIME


def runtime():
    if _RUNTIME is None:
        raise RuntimeError("Configure the audited GraphRAG runtime before any model call")
    return _RUNTIME


class AuditedChat:
    def __init__(self, *, config, name="", **kwargs):
        self.config, self.name = config, name

    def role(self, kwargs):
        if self.config.type == BUILD_TYPE:
            return {"extract_graph": "graph_extraction", "summarize_descriptions": "description_summary",
                    "community_reporting": "community_report"}.get(self.name, CALL_CONTEXT.get().get("role", "graph_extraction"))
        if self.name == "global_search":
            return "global_map" if kwargs.get("json") else "global_reduce"
        return CALL_CONTEXT.get().get("role", "local_answer")

    def chat(self, prompt, history=None, **kwargs):
        messages = list(history or [])
        # Native reduce already includes the query; do not append it twice.
        if not messages or messages[-1] != {"role": "user", "content": prompt}:
            messages.append({"role": "user", "content": prompt})
        return runtime().complete(self.role(kwargs), messages, json_model=kwargs.get("json_model"),
                                  json_output=bool(kwargs.get("json") or kwargs.get("json_model")))

    async def achat(self, prompt, history=None, **kwargs):
        return await asyncio.to_thread(self.chat, prompt, history, **kwargs)

    def chat_stream(self, prompt, history=None, **kwargs):
        yield self.chat(prompt, history, **kwargs).output.content

    async def achat_stream(self, prompt, history=None, **kwargs):
        # Framework-facing generator; the actual HTTP call always sends stream=false.
        yield (await self.achat(prompt, history, **kwargs)).output.content
