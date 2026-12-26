"""Serial, bounded and resumable calls for native keyword extraction and answering."""
import asyncio
import json
import random
import time

from .. import config as c, transport
from ..config import check, log

RETRIES = 10
SPEC = c.ROLES["online"]
LIMITS = SPEC["max_completion_tokens_by_role"]
PARAMS = {
    stage: dict(
        model=SPEC["model"], reasoning_effort=SPEC["reasoning_effort"],
        stream=False, n=1, max_completion_tokens=LIMITS[role],
    )
    for stage, role in (("keyword", "query_keywords"), ("answer", "final_answer_or_global_reduce"))
}


def visible(row):
    try:
        msg = row["receipt"]["choices"][0]["message"]
        value = msg.get("content") or msg.get("refusal")
        return value if isinstance(value, str) else ""
    except (KeyError, IndexError, TypeError, AttributeError):
        return ""


def transient(row):
    return (row["status"] in ("RATE_LIMIT", "MALFORMED", "NO_RECEIPT")
            or row.get("http_status") in (408, 425)
            or row.get("http_status", 0) >= 500)


def blocked(row):
    obj = row.get("receipt")
    error = obj.get("error") if isinstance(obj, dict) else None
    return row.get("http_status") in (401, 402, 403) or (
        isinstance(error, dict) and any(
            error.get(k) in ("insufficient_quota", "invalid_api_key", "billing_hard_limit_reached")
            for k in ("type", "code")
        )
    )


class Online:
    def __init__(self, root, dep, connection, client, encoder, report):
        self.root, self.dep, self.client = root, dep, client
        self.url, self.key = connection
        self.encoder, self.report = encoder, report
        self.halt = False

    def begin(self, qid):
        self.qid = qid
        self.calls = {}
        self.evidence = ""
        self.sent = False
        self.response_id = None
        self.last = None
        self.failure = None

    def count(self, value):
        return len(self.encoder.encode(log.encode(value), disallowed_special=())) + 32

    def callback(self, stage):
        async def invoke(prompt, system_prompt=None, history_messages=None, **kwargs):
            check(not kwargs.get("stream") and not self.halt and not self.failure
                  and stage not in self.calls, "Unexpected or duplicate role")
            messages = []
            if system_prompt:
                messages.append(dict(role="system", content=system_prompt))
            messages.extend(history_messages or [])
            messages.append(dict(role="user", content=prompt))
            self.report(f"{self.qid} {stage}", "关键词" if stage == "keyword" else "回答")
            try:
                value = await asyncio.to_thread(self.complete, stage, messages)
            except Exception as exc:
                self.failure = type(exc).__name__
                self.halt = True
                raise
            if self.failure:
                raise RuntimeError(self.failure)
            if stage == "keyword":
                self.report(self.qid, "混合检索")
            return value
        return invoke

    def send(self, row, path):
        with transport.slot():
            log.finish(row, path, "NO_RECEIPT", started_at=time.time())
            try:
                resp = self.client.post(
                    self.url, content=log.encode(row["request"]).encode(),
                    headers={"Content-Type": "application/json", "Authorization": "Bearer " + self.key},
                )
            except transport.httpx2.HTTPError as exc:
                log.finish(row, path, "NO_RECEIPT", reason=type(exc).__name__, ended_at=time.time())
                return
            text = resp.text.replace(self.key, "[REDACTED]")
            try:
                receipt = json.loads(text)
            except ValueError:
                receipt = text
            state = transport.status(resp.status_code, receipt)
            if state in ("OK", "TRUNCATED", "REFUSED") and resp.status_code == 200:
                row["finish_reason"] = receipt["choices"][0].get("finish_reason")
            log.finish(row, path, state, receipt=receipt, http_status=resp.status_code,
                       ended_at=time.time())

    def complete(self, stage, messages):
        body = dict(**PARAMS[stage], messages=messages)
        count = self.count(body)
        evidence = None
        if stage == "answer":
            check(self.evidence and self.evidence in messages[0]["content"], "Missing context")
            evidence = self.count(self.evidence)
            if evidence > c.COMMON["evidence_proxy_limit"] or count > c.COMMON["answer_request_proxy_limit"]:
                self.failure = "answer budget exceeded"
                return ""
        fp = log.digest([self.dep, self.qid, stage, self.url, body])
        refs = self.calls[stage] = []
        previous = None
        for attempt in range(1, RETRIES + 2):
            rid = log.digest([self.qid, stage, attempt])
            ref = f"ledger/requests/{rid}.json"
            path = self.root / ref
            if path.exists():
                row = log.read(path)
                check(row["request_id"] == rid and row["fingerprint"] == fp
                      and row["request"] == body and row["request_sha256"] == log.digest(body)
                      and row["endpoint"] == self.url and row["attempt"] == attempt
                      and row["item"] == self.qid and row["stage"] == stage,
                      "Incompatible request checkpoint")
                if "http_status" in row:
                    check(transport.status(row["http_status"], row["receipt"]) == row["status"],
                          "Inconsistent receipt")
            else:
                if previous:
                    delay = min(60, 2 ** (attempt - 2)) + random.random()
                    self.report(f"{self.qid} {stage} {previous['status']}，{delay:.1f} 秒后重试 "
                                f"{attempt - 1}/{RETRIES}", "重试")
                    time.sleep(delay)
                row = dict(item=self.qid, stage=stage, request_id=rid, request=body,
                           fingerprint=fp, endpoint=self.url, request_sha256=log.digest(body),
                           request_tokens=count, evidence_tokens=evidence, attempt=attempt,
                           max_attempts=RETRIES + 1, queued_at=time.time(), run_id=self.root.name)
                self.send(row, path)
            refs.append(ref)
            self.last = row
            if stage == "answer":
                self.response_id = rid
                self.sent = True
            if row["status"] == "OK":
                return visible(row)
            if blocked(row):
                if row["run_id"] != self.root.name and attempt <= RETRIES:
                    previous = row
                    continue
                self.halt = True
                break
            # A crash during POST leaves billing uncertain. Keep this attempt for reconciliation.
            if "ended_at" not in row or not transient(row):
                break
            previous = row
        self.failure = f"{stage} {row['status']} HTTP {row.get('http_status', '-')}"
        return ""
