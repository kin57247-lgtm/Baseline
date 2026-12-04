"""Role-audited ONLINE calls, durable attempts and bounded explicit recovery."""
from datetime import datetime
import json
from pathlib import Path
import threading
import time

from pydantic import BaseModel

import graphrag_temporal.llm as llm
from graphrag_temporal.common import now
from finish_shared_build import report_recovery_time, report_retry_eligible


class MapPoint(BaseModel):
    description: str
    score: int


class MapResponse(BaseModel):
    points: list[MapPoint]


class OnlineRuntime(llm.Runtime):
    def __init__(self, directory, dependencies, *, settings=None, transport=None, gap=10):
        super().__init__(directory, dependencies, settings=settings, transport=transport)
        self.serial = threading.Lock()
        self.gap = gap
        self.last_finished = 0.0
        self.child_transport = transport
        self.logical = []
        self.fatal = None

    def complete(self, role, messages, *, json_model=None, json_output=False):
        if role not in {"local_answer", "global_map", "global_reduce"}:
            raise RuntimeError("Formal QA cannot dispatch BUILD model roles")
        body = llm.make_body(role, messages, json_output)
        method = llm.CALL_CONTEXT.get().get("method")
        key = llm.fingerprint({"method": method, "dependencies": self.dependencies,
            "role": role, "endpoint": self.settings["online"]["URL"], "body": body})
        if role == "global_map":
            json_model = MapResponse
        with self.serial:
            root = self.directory / "attempts" / key
            existing = sorted(root.glob("attempt-*/calls/*/record.json"))
            for path in existing:
                record = json.loads(path.read_text())
                if record["status"] == "OK":
                    if llm.sha256(path.parent / "request.json") != record["request_sha256"] or llm.sha256(path.parent / "response.txt") != record["response_sha256"]:
                        raise RuntimeError("An exact successful cached request or response changed")
                    self.logical.append({"role": role, "record": str(path), "request_hash": key, "cache_reuse": True})
                    self.note("cache_reuse", {"role": role, "record": str(path), "request_hash": key})
                    return self._result(record, path.parent, messages, json_model)
            if self.fatal:
                raise llm.CallError("CANCELLED", self.fatal)
            if existing:
                last_path = existing[-1]
                record = json.loads(last_path.read_text())
                # Crash after DISPATCH_UNKNOWN is still an explicit replay under the
                # user's five-retry authorization; preserve unknown consumption.
                if not record.get("completed_at"):
                    record = {**record, "completed_at": record["dispatched_at"]}
                if not report_retry_eligible(record):
                    self.logical.append({"role": role, "record": str(last_path), "request_hash": key, "cache_reuse": True})
                    raise llm.CallError(record["status"], "Prior failure is not retryable", str(last_path))
            for number in range(len(existing), 6):
                if number:
                    prior_path = sorted(root.glob("attempt-*/calls/*/record.json"))[-1]
                    prior = json.loads(prior_path.read_text())
                    if not prior.get("completed_at"):
                        prior = {**prior, "completed_at": prior["dispatched_at"]}
                    due, reset = report_recovery_time(prior, prior_path.parent, number)
                    self.note("explicit_online_retry", {"role": role, "retry_number": number,
                        "request_hash": key, "prior_record": str(prior_path), "not_before": due.isoformat(), "provider_reset": reset})
                    while (delay := (due-datetime.fromisoformat(now())).total_seconds()) > 0:
                        time.sleep(min(30, delay))
                if self.last_finished:
                    delay = self.gap-(time.monotonic()-self.last_finished)
                    if delay > 0:
                        time.sleep(delay)
                child = llm.Runtime(root / f"attempt-{number:02d}", self.dependencies,
                    settings=self.settings, transport=self.child_transport)
                child_key = llm.fingerprint({"method": method, "dependencies": self.dependencies,
                    "role": role, "endpoint": self.settings["online"]["URL"], "body": body})
                path = child.directory / "calls" / child_key / "record.json"
                try:
                    result = child.complete(role, messages, json_model=json_model, json_output=json_output)
                except llm.CallError as exc:
                    if not path.exists():
                        raise
                    record = json.loads(path.read_text())
                    self.logical.append({"role": role, "record": str(path), "request_hash": key, "cache_reuse": False})
                    self.note("online_attempt_failed", {"role": role, "record": str(path), "status": record["status"]})
                    if record.get("http_status") in {401, 403}:
                        self.fatal = "Authentication failure: further model dispatch disabled"
                    if not report_retry_eligible(record) or number == 5:
                        raise exc
                else:
                    self.logical.append({"role": role, "record": str(path), "request_hash": key, "cache_reuse": False})
                    self.note("online_attempt_success", {"role": role, "record": str(path)})
                    return result
                finally:
                    self.last_finished = time.monotonic()
                    child.http.close()
            path = sorted(root.glob("attempt-*/calls/*/record.json"))[-1]
            record = json.loads(path.read_text())
            self.logical.append({"role": role, "record": str(path), "request_hash": key, "cache_reuse": False})
            raise llm.CallError(record["status"], "Five explicit retries exhausted", str(path))
