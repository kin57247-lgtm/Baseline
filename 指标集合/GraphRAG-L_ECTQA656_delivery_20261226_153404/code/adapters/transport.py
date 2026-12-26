"""Single-attempt HTTP with a durable intent written before sending."""
import asyncio
import hashlib
import json
import os
import time
from contextlib import contextmanager, ExitStack
from contextvars import ContextVar

CURRENT_ITEM = ContextVar("build_item", default=None)
from urllib.parse import urlsplit

import httpx
import tiktoken
from dotenv import dotenv_values
from filelock import FileLock, Timeout

from .common import BASE, ROOT, read, require, save

C = BASE["common"]
ROLES = C["model_roles"]
KEYS = {"build": "GRAPH_BUILD_API_KEY", "online": "ANSWER_API_KEY"}
URLS = {"build": "GRAPH_BUILD_API_URL", "online": "ANSWER_API_URL"}
DOTENV = ROOT.parent / ".env"
ENC = tiktoken.get_encoding("o200k_base")


def serial(x):
    return json.dumps(x, sort_keys=True, ensure_ascii=False, allow_nan=False)


def digest(x):
    return hashlib.sha256(serial(x).encode()).hexdigest()


def tokens(x):
    return len(ENC.encode(serial(x), disallowed_special=())) + 32


def payload(role, messages):
    cfg = ROLES[role]
    result = dict(messages=messages, model=cfg["model"], reasoning_effort="low", n=1, stream=False)
    if role == "build":
        result.update(thinking=cfg["thinking"], max_tokens=cfg["physical_output_limit"])
    else:
        result.update(max_completion_tokens=C["answer_output_limit"])
    return result


def resolve_credentials(role, values=None):
    """Read the requested role's credentials without placing secrets in process env."""
    require(role in ROLES, "Unknown API role")
    if values is None:
        values = {**dotenv_values(DOTENV, encoding="utf-8-sig", interpolate=False), **os.environ}
    key_name, url_name = KEYS[role], URLS[role]
    key = (values.get(key_name) or "").strip()
    base = (values.get(url_name) or "").strip().rstrip("/")
    url = base if base.endswith("/chat/completions") else base + "/chat/completions"
    expected = ROLES[role]["chat_completions_url"]
    parsed = urlsplit(url)
    if url != expected or parsed.scheme != "https" or not parsed.netloc or parsed.username or parsed.password:
        raise RuntimeError(f"{url_name} missing or does not match the pinned endpoint")
    if (not key or not key.isascii() or not key.isprintable()
            or any(c.isspace() for c in key)
            or key.lower() in {"changeme", "placeholder", "your_api_key", "your_openai_api_key"}):
        raise RuntimeError(f"{key_name} missing or malformed")
    return url, key


def jsonl(path, records):
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", encoding="utf8", newline="\n") as out:
        for record in records:
            out.write(serial(record) + "\n")
    tmp.replace(path)


@contextmanager
def shared_slot():
    # Coordinate with both slot conventions used by the other local baselines.
    dirs = [ROOT.parent / ".complextr-api-slots", ROOT.parent / "TH-RAG/temp/api-slots"]
    for directory in dirs:
        directory.mkdir(exist_ok=True, parents=True)
    with ExitStack() as stack:
        for i in range(C["max_concurrent_api_calls_per_account"]):
            try:
                for d in dirs:
                    stack.enter_context(FileLock(d / f"{i}.lock", timeout=0, preserve_lock_file=True))
                break
            except Timeout:
                stack.close()
        else:
            raise RuntimeError("No free shared API slot")
        # Independent slot pools cannot by themselves enforce an aggregate limit.
        occupied = 0
        for d in dirs:
            for j in range(8):
                if j == i:
                    continue
                try:
                    with FileLock(d / f"{j}.lock", timeout=0, preserve_lock_file=True):
                        pass
                except Timeout:
                    occupied += 1
        require(occupied < 8, "Shared account busy")
        yield i


class Gateway:
    def __init__(self, path, binding, *, mock=None, live=False, on_attempt=None,
                 file_prefix=None, reuse_records=None):
        require(live != (mock is not None), "Select exactly one transport")
        self.path, self.binding, self.live = path, binding, live
        self.file_prefix = file_prefix
        self.dir = path / "requests"
        self.dir.mkdir(exist_ok=True, parents=True)
        self.client = httpx.Client(transport=httpx.HTTPTransport(retries=0, trust_env=False)
                                   if live else httpx.MockTransport(mock),
                                   timeout=600, follow_redirects=False, trust_env=False)
        self.trace = {}
        self.blocked = False
        self.graph = None
        self.cache_hits = 0
        self.success_cache = {
            r["logical_id"]: r for r in [*self.records(), *(reuse_records or [])]
            if r.get("status") == "OK" and r.get("validated") and r.get("logical_id")
        }
        self.on_attempt = on_attempt
        self.logical_failures = []
        self.history = {}
        self.build_attempt_limit = 10

    def records(self):
        return sorted((read(p) for p in self.dir.glob("*.json")), key=lambda x:x["start"])

    def record_path(self, request_id):
        stem = f"{self.file_prefix}_request_{request_id}" if self.file_prefix else request_id
        return self.dir / (stem + ".json")

    def request(self, stage, messages, query=None, evidence=None, attempt=1, sample_id=None,
                role_override=None):
        role = role_override or ("online" if stage == "answer" else "build")
        require(role in ("build", "online"), "role")
        require(stage == "answer" or (query is None and evidence is None), "build role")
        require(stage != "answer" or (role == "online" and query is not None and isinstance(evidence, str)), "answer role")
        body = payload(role, messages)
        url = ROLES[role]["chat_completions_url"]
        logical_id = digest([self.live, self.binding, self.graph, query, stage, sample_id, url, body])
        key = digest([self.path.name, logical_id, attempt])
        dest = self.record_path(key)
        if dest.exists():
            self.cache_hits += 1
            cached = read(dest)
            if role == "online" and self.on_attempt:
                self.on_attempt(cached)
            return cached
        if (reuse := self.success_cache.get(logical_id)) is not None:
            self.cache_hits += 1
            reused = dict(reuse, id=key, attempt=0, reused=True, sample_id=sample_id,
                          start=time.time(), original_receipt_id=reuse.get("original_receipt_id",reuse["id"]), billing=0)
            save(dest, reused)
            self.success_cache[logical_id] = reused
            if role == "online" and self.on_attempt:
                self.on_attempt(reused)
            return reused
        marker = self.dir / (key + ".intent")
        if marker.exists():
            pending = read(marker)
            pending.update(status="UNKNOWN", reason="interrupted_after_reservation")
            save(dest, pending)
            return pending
        record = dict(id=key, request_sha256=digest(body), logical_id=logical_id, attempt=attempt, sample_id=sample_id, stage=stage,
                      role=role, query_id=query, mock=not self.live,
                      start=time.time(), endpoint=url, body=body, graph=self.graph,
                      evidence_tokens=tokens(evidence) if evidence is not None else None,
                      request_tokens=tokens(body), status="UNKNOWN", billing="UNKNOWN")
        if query and (record["evidence_tokens"] > C["evidence_proxy_limit"] or
                      record["request_tokens"] > C["answer_request_proxy_limit"]):
            record.update(status="NOT_SENT", reason="capacity", billing=0)
            save(dest, record)
            return record
        require(not self.blocked or stage != "answer", "Request stream suspended")
        if getattr(self, "on_send", None):
            self.on_send(stage, sample_id, attempt)
        if self.live:
            url, secret = resolve_credentials(role)
            record["endpoint"] = url
        else:
            secret = "mock-only"
        with ExitStack() as stack:
            if self.live:
                while True:
                    try:
                        record["slot"] = stack.enter_context(shared_slot())
                        break
                    except (RuntimeError, ValueError) as busy:
                        if str(busy) not in {"No free shared API slot", "Shared account busy"}:
                            raise
                        time.sleep(3)
            with marker.open("x", encoding="utf8") as f:
                f.write(serial(record))
                f.flush()
                os.fsync(f.fileno())
            record["sent_at"] = time.time()
            try:
                resp = self.client.post(url, content=serial(body).encode(),
                    headers={"Content-Type":"application/json", "Authorization":"Bearer " + secret})
                raw = resp.content.decode("utf8", errors="replace")
                if self.live:
                    raw = raw.replace(secret, "[redacted]")
                record.update(http=resp.status_code, receipt_raw=raw,
                              provider_request_id=(resp.headers.get("x-request-id") or "").replace(secret, "[redacted]") or None,
                              status="HTTP_ERROR" if resp.is_error else "INVALID_RECEIPT")
                data = json.loads(raw)
                record.update(actual_model=data.get("model"), usage=data.get("usage"),
                              provider_id=data.get("id"))
                if resp.is_success:
                    ch = data["choices"][0]
                    msg = ch["message"]
                    finish = ch.get("finish_reason")
                    text = msg.get("content") or ""
                    state = ("REFUSED" if msg.get("refusal") or finish == "content_filter"
                             else "TRUNCATED" if finish == "length"
                             else "OK" if isinstance(text, str) and text.strip() and finish == "stop"
                             else "INVALID_RECEIPT")
                    record.update(status=state, content=text if isinstance(text,str) else "",
                                  reasoning=msg.get("reasoning_content", msg.get("reasoning")),
                                  refusal=msg.get("refusal"), finish_reason=finish)
            except Exception as exc:
                record["reason"] = type(exc).__name__
            finally:
                record["elapsed_s"] = time.time() - record["sent_at"]
                record["queue_s"] = record["sent_at"] - record["start"]
                save(dest, record)
        if stage == "answer" and record["status"] in ("UNKNOWN", "HTTP_ERROR","INVALID_RECEIPT"):
            self.blocked = True
        if role == "online" and self.on_attempt:
            self.on_attempt(record)
        return record

    def update_record(self, record):
        save(self.record_path(record["id"]), record)


class Chat:
    def __init__(self, gateway, config, **kwargs):
        self.gateway, self.config = gateway, config

    async def achat(self, prompt, history=None, **kwargs):
        from graphrag.language_model.response.base import BaseModelOutput, BaseModelResponse
        from json_repair import repair_json
        stage = kwargs.get("name") or "extract_graph"
        require(stage in {"extract_graph", "summarize", "create_community_report"}, stage)
        require(self.config.model == ROLES["build"]["model"], "invalid build model")
        item_id = CURRENT_ITEM.get()
        require(item_id is not None, "Missing native build identifier")
        window_id = item_id if stage == "extract_graph" else None
        started = time.monotonic()
        gpt_fallback = (stage, item_id) in getattr(self.gateway, "gpt_fallback_items", set())
        role = "online" if gpt_fallback else "build"
        attempts = 1 if gpt_fallback else self.gateway.build_attempt_limit
        messages = [*(history or []), dict(role="user", content=prompt)]
        logical_id = digest([
            self.gateway.live, self.gateway.binding, self.gateway.graph, None, stage, item_id,
            ROLES[role]["chat_completions_url"], payload(role, messages),
        ])
        previous = self.gateway.history.get(logical_id, {})
        last = None
        for attempt in range(1, attempts + 1):
            if logical_id not in self.gateway.success_cache and attempt in previous:
                last = previous[attempt]
                if self.gateway.on_attempt:
                    self.gateway.on_attempt(last)
                continue
            if attempt > 1 and self.gateway.live and not gpt_fallback:
                await asyncio.sleep(min(2 ** (attempt - 2), 30))
            r = self.gateway.request(stage, messages, attempt=attempt, sample_id=item_id,
                                     role_override=role)
            if gpt_fallback:
                r["supplement"] = "provider_refusal_1301"
                r["original_model"] = ROLES["build"]["model"]
                self.gateway.update_record(r)
            last = r
            parsed = None
            if r["status"] == "OK":
                try:
                    if schema := kwargs.get("json_model"):
                        parsed = schema.model_validate_json(repair_json(r["content"]))
                    elif stage == "extract_graph":
                        from graphrag.index.operations.extract_graph.graph_extractor import GraphExtractor
                        native = await GraphExtractor(self)._process_results({0:r["content"]}, "<|>", "##")
                        require(native.number_of_nodes() > 0, "No parseable graph records")
                except Exception as exc:
                    r.update(status="INVALID_FORMAT", reason=type(exc).__name__)
                    self.gateway.success_cache.pop(logical_id, None)
                else:
                    r["validated"] = True
                    self.gateway.success_cache[logical_id] = r
                self.gateway.update_record(r)
            if self.gateway.on_attempt:
                self.gateway.on_attempt(r)
            if r["status"] == "OK":
                if window_id:
                    self._sample_finished(window_id, "SUCCESS", started, r["attempt"],
                                          reused=r.get("reused", False))
                return BaseModelResponse(output=BaseModelOutput(content=r["content"]), parsed_response=parsed)
        failure = dict(logical_id=logical_id, stage=stage, role=role,
                       sample_id=item_id, attempts=attempts, first_attempt=1,
                       final_attempt=attempts, final_status=last["status"], last_request_id=last["id"],
                       reason=last.get("reason", last["status"]), decision="SKIPPED_CONTINUE")
        self.gateway.logical_failures.append(failure)
        with (self.gateway.path/"skipped.jsonl").open("a", encoding="utf8") as out:
            out.write(serial(failure)+"\n")
        if window_id:
            self._sample_finished(window_id, "FAILED", started, attempts, failure)
        return BaseModelResponse(output=BaseModelOutput(content=""), parsed_response=None)

    def _sample_finished(self, sample_id, status, started, attempts, failure=None,
                         reused=False):
        callback = getattr(self.gateway, "on_sample", None)
        if callback:
            callback(sample_id, status, time.monotonic() - started, attempts, failure, reused)

    async def achat_stream(self, prompt, history=None, **kwargs):
        trace = self.gateway.trace
        require(self.config.model == ROLES["online"]["model"], "invalid online model")
        require(len(history) == 1 and history[0]["role"] == "system" and
                trace["context"] in history[0]["content"], "context mismatch")
        r = self.gateway.request("answer", [*history, dict(role="user",content=prompt)],
                                 trace["query_id"], trace["context"])
        trace["record"] = r
        yield r.get("content", "")
