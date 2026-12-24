"""Role-specific Chat Completions requests for the pinned TH-RAG experiment."""
from contextlib import contextmanager
from functools import lru_cache
import hashlib
import json
from pathlib import Path
from threading import BoundedSemaphore
import time

from dotenv import dotenv_values
from filelock import FileLock, Timeout
import httpx2
import tiktoken

from complextr import DATASET, HANDOFF
import complextr_log as log

ROOT = Path(__file__).resolve().parent
ENV_FILE = ROOT.parent / ".env"
CONFIG_SHA256 = "640c08c0acc31ca0545ea02b670e93a1ace88378457946543353acc500d4d875"
raw_config = (HANDOFF / "baseline_config.json").read_bytes()
if hashlib.sha256(raw_config).hexdigest() != CONFIG_SHA256:
    raise ValueError(
        "ComplexTR329 baseline_config.json changed. Review the protocol before sending requests."
    )
SPEC = json.loads(raw_config.decode("utf-8-sig"))
COMMON = SPEC["common"]
METHOD = SPEC["methods"]["TH-RAG"]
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
SLOT_DIR = ROOT / "temp" / "api-slots"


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
    prefix = {"build": "GRAPH_BUILD", "online": "ANSWER"}[role]
    values = dotenv_values(ENV_FILE, encoding="utf-8-sig", interpolate=False)
    url = (values.get(prefix + "_API_URL") or "").strip().rstrip("/")
    key = (values.get(prefix + "_API_KEY") or "").strip()
    if not url.endswith("/chat/completions"):
        url += "/chat/completions"
    if url != ROLES[role]["chat_completions_url"] or not url.startswith("https://"):
        raise ValueError(f"Check {prefix}_API_URL in the workspace .env against baseline_config.json")
    if not key or not key.isascii() or not key.isprintable() or any(c.isspace() for c in key):
        raise ValueError(f"Missing or malformed {prefix}_API_KEY in the workspace .env")
    return url, key


def payload(stage, messages):
    role = ROLES["build" if stage == "build" else "online"]
    body = {k: role[k] for k in ("model", "reasoning_effort", "n", "stream")}
    body["messages"] = messages
    if stage == "build":
        body.update(thinking=role["thinking"], max_tokens=LIMITS[stage])
    else:
        body["max_completion_tokens"] = LIMITS[stage]
        if stage in ("topic", "subtopic"):
            body["response_format"] = {"type": "json_object"}
    return body


def serialize(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True)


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
            raise RuntimeError("Use the logged ComplexTR329 pipeline for real requests")
        body = payload(stage, messages)
        if probe:
            body["max_tokens" if stage == "build" else "max_completion_tokens"] = 256
        counts = dict(request_tokens=proxy_tokens(body), evidence_tokens=None)
        if stage == "answer":
            if not isinstance(evidence, str) or evidence not in messages[-1]["content"]:
                raise ValueError("Missing original answer evidence")
            counts["evidence_tokens"] = proxy_tokens(evidence)
        with log.checkpoint(stage, body, counts, branch) as (row, path):
            if row.get("status") == "OK":
                return row["receipt"]["choices"][0]["message"]["content"]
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
                    raise RuntimeError(f"{stage}: UNKNOWN ({type(exc).__name__}), no retry") from None
                row.update(ended_at=time.time(), http_status=response.status_code)
            raw = response.text.replace(self._key, "[REDACTED]")
            try:
                row["receipt"] = json.loads(raw)
            except ValueError:
                row["receipt"] = raw
            if not response.is_success:
                log.finish(row, path, "HTTP_ERROR")
                raise RuntimeError(f"{stage}: HTTP {response.status_code}, no retry")
            try:
                choice = row["receipt"]["choices"][0]
                message = choice["message"]
                content = message.get("content")
                row["finish_reason"] = choice.get("finish_reason")
            except (AttributeError, IndexError, KeyError, TypeError):
                log.finish(row, path, "MALFORMED")
                raise RuntimeError(f"{stage}: malformed response, no retry") from None
            if row["finish_reason"] in ("length", "content_filter") or message.get("refusal"):
                log.finish(row, path, "TRUNCATED" if row["finish_reason"] == "length" else "REFUSED")
                raise RuntimeError(f"{stage}: truncated or refused, no retry")
            if not isinstance(content, str) or not content.strip():
                log.finish(row, path, "EMPTY")
                raise RuntimeError(f"{stage}: missing visible content, no retry")
            log.finish(row, path, "OK")
            return content


@lru_cache(maxsize=2)
def client_for(role):
    return THClient(role)


def preflight():
    """Validate local settings without constructing a client or exposing credentials."""
    from types import SimpleNamespace

    cfg = SimpleNamespace()
    configure(cfg)
    for role in ("build", "online"):
        endpoint(role)
    return {
        "dataset": DATASET,
        "baseline_sha256": CONFIG_SHA256,
        "local_url_and_key_format_ok": True,
        "llm_calls": 0,
        "stages": {stage: payload(stage, []) for stage in LIMITS},
        "retrieval": {
            k: METHOD[k]
            for k in (
                "K1",
                "K2",
                "topic_selection",
                "subtopic_selection_per_topic",
                "answer_entry",
                "gleaning",
            )
        },
        "evidence_limit": cfg.max_context_length,
        "answer_request_limit": cfg.answer_request_limit,
        "concurrency": cfg.max_workers,
        "automatic_retries": cfg.max_retries,
        "timeout_seconds": cfg.timeout_seconds,
    }


if __name__ == "__main__":
    print(json.dumps(preflight(), indent=2))
