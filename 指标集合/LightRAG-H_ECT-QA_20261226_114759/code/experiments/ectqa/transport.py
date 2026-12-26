"""Single-attempt build requests and explicit adjudication of recorded provider refusals."""
import hashlib
import json
import time
from contextlib import contextmanager, ExitStack
from pathlib import Path

from . import config as cfg
from .config import check, log
import httpx2
from dotenv import dotenv_values
from filelock import FileLock, Timeout

ENV_FILE = cfg.ROOT.parent / ".env"


def credentials(terra: bool) -> tuple[str, str]:
    """Read only the designated file without exporting secrets into the process."""
    prefix = "ANSWER" if terra else "GRAPH_BUILD"
    check(ENV_FILE.is_file(), f"Missing credentials file: {ENV_FILE}")
    values = dotenv_values(ENV_FILE, encoding="utf-8-sig", interpolate=False)
    url = (values.get(prefix + "_API_URL") or "").strip().rstrip("/")
    if not url.endswith("/chat/completions"):
        url += "/chat/completions"
    expected = cfg.ROLES["online" if terra else "build"]["chat_completions_url"]
    check(url == expected, f"Check {prefix}_API_URL in {ENV_FILE} against the handoff")
    key = (values.get(prefix + "_API_KEY") or "").strip()
    check(
        key
        and key.isascii()
        and key.isprintable()
        and not any(t.isspace() for t in key)
        and not key.startswith("$"),
        f"Missing or malformed {prefix}_API_KEY in {ENV_FILE}",
    )
    return url, key


def payload(messages: list, terra: bool = False) -> dict:
    spec = cfg.ROLES["online" if terra else "build"]
    args = {k: spec[k] for k in ("model", "reasoning_effort", "stream", "n")}
    if terra:
        args["max_completion_tokens"] = spec["max_completion_tokens_by_role"][
            "final_answer_or_global_reduce"
        ]
    else:
        args.update(thinking=spec["thinking"], max_tokens=spec["physical_output_limit"])
    return dict(**args, messages=messages)


def status(code: int, receipt) -> str:
    obj = receipt if isinstance(receipt, dict) else {}
    error = obj.get("error")
    if code == 400 and isinstance(error, dict) and str(error.get("code")) == "1301":
        return "REFUSED"
    if code == 429:
        return "RATE_LIMIT"
    if not 200 <= code < 300:
        return "HTTP_ERROR"
    try:
        choice = obj["choices"][0]
        msg = choice["message"]
        end = choice.get("finish_reason")
        if msg.get("refusal") or end == "content_filter":
            return "REFUSED"
        if end == "length":
            return "TRUNCATED"
        if end == "stop" and isinstance(msg.get("content"), str) and msg["content"].strip():
            return "OK"
    except (KeyError, TypeError, IndexError, AttributeError):
        pass
    return "MALFORMED"


@contextmanager
def slot():
    pools = [cfg.ROOT.parent / ".complextr-api-slots", cfg.ROOT.parent / "TH-RAG/temp/api-slots"]
    for directory in pools:
        directory.mkdir(exist_ok=True, parents=True)
    while True:
        for i in range(cfg.COMMON["max_concurrent_api_calls_per_account"]):
            with ExitStack() as stack:
                try:
                    for pool in pools:
                        stack.enter_context(
                            FileLock(pool / f"{i}.lock", timeout=0, preserve_lock_file=True)
                        )
                except Timeout:
                    continue
                yield
                return
        time.sleep(0.25)


def address(dep: str, messages: list, parent: str | None = None) -> tuple:
    url = cfg.ROLES["online" if parent else "build"]["chat_completions_url"]
    body = payload(messages, bool(parent))
    rid = log.digest([dep, url, body, parent])
    return rid, url, body


class Journal:
    def __init__(
        self, folder: Path, dep: str, connection: tuple[str, str], client, terra: bool = False
    ):
        self.folder = folder
        self.dep = dep
        self.endpoint, self.key = connection
        self.client = client
        self.terra = terra
        self.blocked = False
        self.encoder = cfg.tokenizer()

    def path(self, rid: str) -> Path:
        return self.folder / "requests" / (rid + ".json")

    def attempt(
        self, item: str, messages: list, chunk: str | None = None, parent: str | None = None
    ) -> dict:
        rid, url, body = address(self.dep, messages, parent)
        path = self.path(rid)
        if path.exists():
            saved = log.read(path)
            check(
                saved["request_id"] == rid
                and saved["request"] == body
                and saved["item"] == item
                and saved["chunk_id"] == chunk
                and saved["construction_refusal"] == parent,
                "Request identity changed",
            )
            return saved
        check(not self.blocked and self.terra == bool(parent), "No permission for this model role")
        check(self.endpoint == url, "Request endpoint differs from the configured role")
        if parent:
            original = log.read(self.path(parent))
            check(
                eligible(original, self.dep)
                and original["request"]["messages"] == messages
                and original["item"] == item
                and original["chunk_id"] == chunk,
                "Not a saved refusal",
            )
        data = log.encode(body)
        row = dict(
            request_id=rid,
            item=item,
            chunk_id=chunk,
            stage="build",
            operation="extraction" if chunk else "summary",
            dependency=self.dep,
            request=body,
            endpoint=url,
            request_sha256=hashlib.sha256(data.encode()).hexdigest(),
            request_tokens=len(self.encoder.encode(data, disallowed_special=())) + 32,
            construction_refusal=parent,
            mixed_build=bool(parent),
            attempt=1,
            max_attempts=1,
            queued_at=time.time(),
        )
        with slot():
            # Persist the uncertain state before the only network operation.
            log.finish(row, path, "NO_RECEIPT", started_at=time.time())
            try:
                result = self.client.post(
                    self.endpoint,
                    content=data.encode(),
                    headers={
                        "Content-Type": "application/json",
                        "Authorization": "Bearer " + self.key,
                    },
                )
            except httpx2.HTTPError as exc:
                log.finish(row, path, "NO_RECEIPT", reason=type(exc).__name__, ended_at=time.time())
                return row
            row.update(http_status=result.status_code, ended_at=time.time())
            text = result.text.replace(self.key, "[REDACTED]")
            try:
                receipt = json.loads(text)
            except ValueError:
                receipt = text
            state = status(result.status_code, receipt)
            if state in {"REFUSED", "OK", "TRUNCATED"} and result.status_code == 200:
                row["finish_reason"] = receipt["choices"][0].get("finish_reason")
            if result.status_code in (401, 402, 403):
                self.blocked = True
            log.finish(row, path, state, receipt=receipt)
        return row

    def complete(self, item: str, messages: list, chunk: str | None) -> str:
        row = self.attempt(item, messages, chunk)
        if row["status"] == "REFUSED":
            rid = address(self.dep, messages, row["request_id"])[0]
            # Only consume an already saved response. Never switch models here.
            if self.path(rid).exists() and eligible(row, self.dep):
                row = self.attempt(item, messages, chunk, row["request_id"])
        if row["status"] != "OK" or status(row["http_status"], row["receipt"]) != "OK":
            raise RuntimeError(f"Recorded {row['status']} for {row['request_id']}. No retry.")
        return row["receipt"]["choices"][0]["message"]["content"]


def eligible(row: dict, dep: str) -> bool:
    if row["status"] != "REFUSED" or row.get("mixed_build") or row.get("dependency") != dep:
        return False
    rid, url, body = address(dep, row["request"]["messages"])
    return (
        rid == row["request_id"]
        and row["request"] == body
        and row["endpoint"] == url
        and status(row["http_status"], row.get("receipt")) == "REFUSED"
    )


def pending(folder: Path, dep: str) -> list:
    todo = []
    for path in sorted((folder / "requests").glob("*.json")):
        row = log.read(path)
        if eligible(row, dep):
            child = address(dep, row["request"]["messages"], row["request_id"])[0]
            if not (path.parent / (child + ".json")).exists():
                todo.append(row)
    return todo
