"""Role-specific Chat Completions requests for the pinned TH-RAG experiment."""
from contextlib import contextmanager
from functools import lru_cache
import os
from uuid import uuid4
from urllib.parse import urlsplit
import timeqa_job as job
import json
from pathlib import Path
from threading import BoundedSemaphore
import time

from dotenv import dotenv_values
from filelock import FileLock, Timeout
import httpx2
import tiktoken

from timeqa_data import COMMON, METHOD
import complextr_log as log

ROOT = log.ROOT
ROLES = COMMON["model_roles"]
OUTPUT = ROLES["online"]["max_completion_tokens_by_role"]
LIMITS = {
    "build": ROLES["build"]["physical_output_limit"],
    "topic": OUTPUT["topic_navigation"],
    "subtopic": OUTPUT["subtopic_navigation"],
    "answer": OUTPUT["final_answer_or_global_reduce"],
}
MAX_ACTIVE = COMMON["max_concurrent_api_calls_per_account"]
TIMEOUT_SECONDS = 600
_SLOTS = BoundedSemaphore(MAX_ACTIVE)
RETRIES = 0
SLOT_DIR = ROOT.parent / ".complextr-api-slots"


def configure(cfg):
    cfg.openai_api_key = None  # Never use unrelated OpenAI credentials for this dataset.
    cfg.default_model = ROLES["build"]["model"]
    cfg.chat_model = ROLES["online"]["model"]
    cfg.embed_model = ROLES["embedding"]["repo_id"]
    cfg.max_tokens_response = LIMITS["build"]
    cfg.answer_max_tokens = LIMITS["answer"]
    cfg.max_tokens = COMMON["actual_max_window_tokens"]
    cfg.overlap = COMMON["actual_overlap_tokens"]
    cfg.max_context_length = COMMON["evidence_proxy_limit"]
    cfg.answer_request_limit = COMMON["answer_request_proxy_limit"]
    cfg.top_k1, cfg.top_k2 = METHOD["K1"], METHOD["K2"]
    cfg.topic_choice_min, cfg.topic_choice_max = map(int, METHOD["topic_selection"].split("-"))
    cfg.subtopic_choice_min, cfg.subtopic_choice_max = map(
        int, METHOD["subtopic_selection_per_topic"].split("-")
    )
    cfg.max_retries = COMMON["automatic_retries"]
    cfg.max_workers = MAX_ACTIVE
    cfg.batch_size = ROLES["embedding"]["reference_encoding_environment"]["batch_size"]
    cfg.temperature = cfg.answer_temperature = None
    cfg.timeout_seconds = TIMEOUT_SECONDS
    cfg.overretrieve_factor = 5  # Original edge-search default.


def endpoint(role):
    # No implicit use of old project credentials. Only explicitly designated settings.
    name = "TIMEQA_" + role.upper() + "_API_KEY"
    fn = os.getenv("TIMEQA_ENV_FILE")
    url = ROLES[role]["chat_completions_url"]
    parsed = urlsplit(url)
    if (
        parsed.scheme != "https"
        or not parsed.hostname
        or parsed.username is not None
        or parsed.query
        or parsed.fragment
        or not parsed.path.endswith("/chat/completions")
    ):
        raise ValueError("TimeQA requires the pinned HTTPS chat completions endpoint")
    if fn:
        values = dotenv_values(Path(fn), encoding="utf-8-sig", interpolate=False)
        prefix = {"build": "GRAPH_BUILD", "online": "ANSWER"}[role]
        key = values.get(name) or values.get(prefix + "_API_KEY")
        specified = (values.get(prefix + "_API_URL") or url).rstrip("/")
        if not specified.endswith("/chat/completions"):
            specified += "/chat/completions"
        if specified != url:
            raise ValueError(f"Wrong {role} URL in TIMEQA_ENV_FILE")
    else:
        key = os.getenv(name)
    if not key or not key.isascii() or not key.isprintable() or any(c.isspace() for c in key):
        raise ValueError(f"Set {name} or designate a credential file with TIMEQA_ENV_FILE")
    return url, key


def payload(stage, messages):
    role = ROLES["build" if stage == "build" else "online"]
    body = {k: role[k] for k in ("model", "reasoning_effort", "n", "stream")}
    body["messages"] = messages
    if stage == "build":
        body.update(temperature=role["temperature"], thinking=role["thinking"], max_tokens=LIMITS[stage])
    else:
        body["max_completion_tokens"] = LIMITS[stage]
        if stage in ("topic", "subtopic"):
            body["response_format"] = {"type": "json_object"}
    return body


def serialize(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True)


def scrub_headers(value):
    if isinstance(value, dict):
        return {
            k: scrub_headers(v)
            for k, v in value.items()
            if k.lower()
            not in {"authorization", "cookie", "set-cookie", "x-api-key", "access_token", "api_key"}
        }
    if isinstance(value, list):
        return [scrub_headers(v) for v in value]
    return value


def proxy_tokens(value):
    enc = tiktoken.get_encoding(COMMON["tokenizer"])
    return len(enc.encode(serialize(value), disallowed_special=())) + 32


@contextmanager
def request_slot():
    # Share eight slots across question threads, nested topic workers and local runs.
    SLOT_DIR.mkdir(parents=True, exist_ok=True)
    with _SLOTS:
        while True:
            for i in range(MAX_ACTIVE):
                lock = FileLock(SLOT_DIR / f"{i}.lock", timeout=0, preserve_lock_file=True)
                try:
                    lock.acquire()
                except Timeout:
                    continue
                try:
                    yield
                finally:
                    lock.release()
                return
            time.sleep(0.05)


class THClient:
    def __init__(self, role, *, transport=None, timeout=TIMEOUT_SECONDS):
        self.role = role
        self.url, key = endpoint(role)
        self._key = key
        self._live = transport is None
        self._http = httpx2.Client(
            headers={"Authorization": "Bearer " + key, "Content-Type": "application/json"},
            transport=transport or httpx2.HTTPTransport(retries=0),
            timeout=timeout,
            follow_redirects=False,
        )

    def complete(self, stage, messages, *, evidence=None, branch=None, probe=False):
        if (stage == "build") != (self.role == "build"):
            raise ValueError("Wrong model role for request")
        if self._live and log.CURRENT.get() is None:
            raise RuntimeError("Use the logged TimeQA-Hard pipeline for real requests")
        body = payload(stage, messages)
        if probe:
            raise ValueError("Probes disabled")
        counts = dict(request_tokens=proxy_tokens(body), evidence_tokens=None)
        if stage == "answer":
            if not isinstance(evidence, str) or evidence not in messages[-1]["content"]:
                raise ValueError("Missing original answer evidence")
            counts["evidence_tokens"] = proxy_tokens(evidence)
        state = log.CURRENT.get()
        if state is None:
            raise RuntimeError("TimeQA calls require a ledger scope")
        item = state["item"]
        ledger = state["folder"]
        prior = state.get("construction_refusal")
        if prior:
            counts.update(construction_refusal=prior, mixed_build=True)
        actual = "build" if prior else stage
        rid = log.digest([item, actual, branch])
        fingerprint = log.digest([state["dependency"], body])
        state["calls"][rid] = actual
        path = ledger / "requests" / (rid + ".json")
        path.parent.mkdir(parents=True, exist_ok=True)
        run_id = ledger.parent.name
        with FileLock(str(path) + ".lock", timeout=0):
            last = log.read(path) if path.exists() else None
            if last:
                if (
                    last["fingerprint"] != fingerprint
                    or last["request"] != body
                    or last["request_id"] != rid
                ):
                    raise RuntimeError("Changed request or dependency")
                if last["status"] == "OK":
                    return last["receipt"]["choices"][0]["message"]["content"]
                # Replays are allowed only in the explicitly selected retry profile, in a new job.
                if not RETRIES or last.get("run_id") == run_id or not retryable(last):
                    raise RuntimeError(f"Saved {last['status']}, no replay")
            for i in range(RETRIES + 1):
                if i:
                    job.event(f"{item} | {stage} | {reason(last)} | 重试 {i}/{RETRIES}，等待 {2*i} 秒")
                    time.sleep(2 * i)
                if last:
                    archived = ledger / "history" / "requests" / (last["attempt_id"] + ".json")
                    log.write(archived, last)
                row = dict(
                    request_id=rid,
                    attempt_id=uuid4().hex,
                    run_id=run_id,
                    previous_attempt_id=last["attempt_id"] if last else None,
                    attempt=i + 1,
                    item=item,
                    branch=branch,
                    stage=actual,
                    fingerprint=fingerprint,
                    request=body,
                    queued_at=time.time(),
                    status="NOT_SENT",
                    **counts,
                )
                try:
                    return self._send(stage, body, row, path, counts)
                except (RuntimeError, ValueError):
                    if i == RETRIES or not retryable(row):
                        raise
                    last = row

    def _send(self, stage, body, row, path, counts):
        if stage == "answer" and (
            counts["evidence_tokens"] > COMMON["evidence_proxy_limit"]
            or counts["request_tokens"] > COMMON["answer_request_proxy_limit"]
        ):
            log.finish(row, path, "NOT_SENT", reason="capacity")
            raise ValueError(f"NOT_SENT: {counts}")
        with request_slot():
            log.finish(row, path, "UNKNOWN", started_at=time.time())
            try:
                response = self._http.post(self.url, content=serialize(body).encode("utf-8"))
            except httpx2.HTTPError as exc:
                log.finish(row, path, "UNKNOWN", ended_at=time.time(), reason=type(exc).__name__)
                raise RuntimeError(f"{stage}: UNKNOWN ({type(exc).__name__})") from None
            row.update(ended_at=time.time(), http_status=response.status_code)
        raw = response.text.replace(self._key, "[REDACTED]")
        try:
            row["receipt"] = scrub_headers(json.loads(raw))
        except ValueError:
            row["receipt"] = raw
        if not response.is_success:
            log.finish(row, path, "HTTP_ERROR")
            raise RuntimeError(f"{stage}: HTTP {response.status_code}")
        try:
            choice = row["receipt"]["choices"][0]
            message = choice["message"]
            content = message.get("content")
            row["finish_reason"] = choice.get("finish_reason")
        except (AttributeError, IndexError, KeyError, TypeError):
            log.finish(row, path, "MALFORMED")
            raise RuntimeError(f"{stage}: malformed response") from None
        if row["finish_reason"] in ("length", "content_filter") or message.get("refusal"):
            log.finish(row, path, "TRUNCATED" if row["finish_reason"] == "length" else "REFUSED")
            raise RuntimeError(f"{stage}: truncated or refused")
        if not isinstance(content, str) or not content.strip():
            log.finish(row, path, "EMPTY")
            raise RuntimeError(f"{stage}: missing visible content")
        if row["receipt"].get("model", body["model"]) != body["model"]:
            log.finish(row, path, "MODEL_MISMATCH")
            raise RuntimeError("Unexpected returned model")
        if RETRIES:
            try:
                validate_content(row["stage"], content, body["messages"])
            except (ValueError, TypeError, KeyError, AttributeError, IndexError):
                log.finish(row, path, "MALFORMED", reason="Invalid " + row["stage"] + " response")
                raise RuntimeError("Invalid structured response") from None
        log.finish(row, path, "OK")
        return content


@lru_cache(maxsize=2)
def client_for(role):
    return THClient(role)


def reason(row):
    return " ".join(str(v) for v in (row["status"], row.get("http_status"), row.get("reason")) if v)


def retryable(row):
    if row["status"] == "HTTP_ERROR":
        return row.get("http_status") in (401, 403, 408, 429, 500, 502, 503, 504, 524)
    return row["status"] in ("UNKNOWN", "EMPTY", "MALFORMED", "TRUNCATED")


def validate_content(stage, content, messages):
    if stage == "build":
        from index.graph_construction import parse_triples_response

        triples = parse_triples_response(content, strict=True)
        if not triples:
            raise ValueError("Empty extraction")
        for t in triples:
            ss = t.get("sentence")
            ss = ss if isinstance(ss, list) else [ss]
            if not ss or not all(isinstance(v, str) and v.strip() for v in t["triple"] + ss):
                raise ValueError("Invalid triple")
    elif stage in ("topic", "subtopic"):
        field = stage + "s"
        choice = json.loads(content)[field]
        if (
            not isinstance(choice, list)
            or not choice
            or not all(isinstance(v, str) and v.strip() for v in choice)
        ):
            raise ValueError("Invalid navigation")
        marker = "\nAllowed " + field + ":\n"
        if messages and marker in messages[-1]["content"]:
            allowed = json.loads(messages[-1]["content"].rsplit(marker, 1)[1])
            if not set(choice).intersection(allowed):
                raise ValueError("No valid navigation choices")
