"""Replay only the saved ECT-QA 347 answer. Default is a local integrity check."""
import argparse
import hashlib
import threading
from types import SimpleNamespace
import random
import shutil
import time
from pathlib import Path

from .. import config as c, transport
from ..config import check, log
from ..qa import __main__ as qa
from ..qa.online import Online, PARAMS, SPEC, blocked, transient, visible

BASE = qa.ROOT / "LightRAG-H_ECT-QA_full_20261226_001752"
PREFIX = "LightRAG-H_ECT-QA_retry347_"
QID = "ectqa:local:base:347"
MANIFEST = "6a576e5da2576cde1c7457ca71b63a2c581c3812f8c3fb4bd61e2f906bfdad12"
REQUEST = "6240bf3f680bca798221e4abcca785490690cbbd0ffcf61d5e9c010d03f917e2"
RETRIES = 10
COMMAND = "python -B -X utf8 -m experiments.ectqa.retry347 --live"


def inspect_source():
    manifest = BASE / "checksums.sha256"
    check(log.checksum(manifest) == MANIFEST, "Wrong source manifest")
    hashes = {}
    for line in manifest.read_text(encoding="utf8").splitlines():
        digest, ref = line.split("  ", 1)
        check(log.checksum(BASE / ref) == digest, "Source changed: " + ref)
        hashes[ref] = digest
    state = log.read(BASE / "run.json")
    check(state["validated"] and state["counts"] == {"OK": 655, "NO_RECEIPT": 1}
          and state["graph_id"] == qa.GRAPH_ID and state["task_id"] == c.TASK,
          "Not the expected failed run")
    for name in c.INPUTS:
        c.verified("data/ect384/" + name)
    c.verified("verify.py")
    for name in ("qa/online.py", "qa/__main__.py", "config.py", "transport.py"):
        check(log.checksum(c.HERE / name) == hashes["code/experiments/ectqa/" + name],
              "Adapter changed: " + name)
    rec = log.read(BASE / "records" / f"{BASE.name}_record_347.json")
    row = rec["result"]
    check(rec["checksum"] == log.digest(row) and row["query_id"] == QID
          and row["status"] == "NO_RECEIPT" and not row["answer"]
          and rec["dependency"] == state["dependency"], "Unexpected saved record")
    calls = row["requests"]
    keyword = log.read(BASE / calls["keyword"][-1])
    check(keyword["item"] == QID and keyword["status"] == "OK"
          and len(calls["answer"]) == 11, "Unexpected previous attempts")
    for i, ref in enumerate(calls["answer"], 1):
        last = log.read(BASE / ref)
        check(last["item"] == QID and last["stage"] == "answer" and last["attempt"] == i
              and last["status"] == "NO_RECEIPT" and "ended_at" in last
              and last["request_sha256"] == log.digest(last["request"]) == REQUEST
              and last["endpoint"] == SPEC["chat_completions_url"]
              and rec["receipts"][ref] == hashes[ref], "Unexpected attempt")
    body = last["request"]
    context = row["answer_context"]
    check(body == dict(**PARAMS["answer"], messages=body["messages"])
          and body["messages"][-1]["content"] == row["question"]
          and context and context in body["messages"][0]["content"]
          and hashlib.sha256(context.encode()).hexdigest() == row["context_sha256"]
          and last["fingerprint"] == log.digest([state["dependency"], QID, "answer",
                                                 last["endpoint"], body]), "Request mismatch")
    encoder = c.tokenizer()
    for obj, field, limit in ((body, "request_tokens", "answer_request_proxy_limit"),
                              (context, "evidence_tokens", "evidence_proxy_limit")):
        check(len(encoder.encode(log.encode(obj), disallowed_special=())) + 32
              == last[field] <= c.COMMON[limit], "Budget mismatch")
    print(f"已校验 {QID}，仅补发原回答请求，证据 {len(row['delivered'])} 条，"
          f"本轮最多 1 + {RETRIES} 次。", flush=True)
    return hashes, state, rec, last


def replay(job, original):
    previous = None
    refs = []
    for n in range(1, RETRIES + 2):
        attempt = original["attempt"] + n
        rid = log.digest([QID, "answer", attempt])
        ref = f"ledger/requests/{rid}.json"
        path = job.root / ref
        if path.exists():
            saved = log.read(path)
            check(saved["request_sha256"] == log.digest(saved["request"]) == REQUEST
                  and saved["run_id"] == job.root.name and saved["request_id"] == rid
                  and saved["attempt"] == attempt and saved["item"] == QID
                  and saved["stage"] == "answer" and saved["endpoint"] == original["endpoint"]
                  and saved["fingerprint"] == original["fingerprint"], "Bad checkpoint")
            check("ended_at" in saved, "Interrupted POST. Reconcile the receipt before retrying.")
            if "http_status" in saved:
                check(transport.status(saved["http_status"], saved["receipt"]) == saved["status"],
                      "Inconsistent receipt")
        else:
            if previous:
                delay = min(60, 2 ** (n - 2)) + random.random()
                job.report(f"{previous['status']}，{delay:.1f} 秒后重试 {n-1}/{RETRIES}", "重试")
                time.sleep(delay)
            job.report(f"{QID} 第 {n} 次请求", "回答")
            connection = transport.credentials(True)
            check(connection[0] == original["endpoint"], "Endpoint mismatch")
            saved = {k: original[k] for k in (
                "item", "stage", "request", "request_sha256", "request_tokens", "endpoint",
                "evidence_tokens", "fingerprint")}
            saved.update(request_id=rid, run_id=job.root.name, attempt=attempt,
                         max_attempts=original["attempt"] + RETRIES + 1,
                         retry_round_attempt=n, parent_request=original["request_id"],
                         queued_at=time.time())
            http = transport.httpx2
            with http.Client(transport=http.HTTPTransport(retries=0), timeout=600,
                             follow_redirects=False) as client:
                api = Online(job.root, original["fingerprint"], connection, client, None, job.report)
                api.send(saved, path)
        refs.append(ref)
        job.report(f"第 {n} 次 {saved['status']} HTTP {saved.get('http_status', '-')}")
        if blocked(saved) or not transient(saved):
            break
        previous = saved
    return saved, refs


def merge(job, state, rec, saved, refs):
    row = rec["result"]
    original = row["ledger_ref"]
    row["requests"]["answer"].extend(refs)
    row["ledger_ref"] = refs[-1]
    text = visible(saved)
    answer = text
    if saved["status"] == "OK":
        # Same non-streaming cleanup used by LightRAG kg_query.
        messages = saved["request"]["messages"]
        system = messages[0]["content"]
        if len(text) > len(system):
            for part in (system, "user", "model", messages[-1]["content"], "<system>", "</system>"):
                answer = answer.replace(part, "")
            answer = answer.strip()
    else:
        answer = ""
    session = SimpleNamespace(sent=True, last=saved)
    session.failure = None if saved["status"] == "OK" else "answer " + saved["status"]
    status, raw, answer, error = qa.outcome(session, {"llm_response": {"content": answer}})
    receipt = saved.get("receipt")
    elapsed = saved["ended_at"] - log.read(job.root / refs[0])["queued_at"]
    row.update(status=status, raw_response=raw, answer=answer, error=error,
               prior_latency_ms=row["latency_ms"], latency_ms=round(elapsed * 1000),
               usage=receipt.get("usage") if isinstance(receipt, dict) else None)
    trace = log.read(BASE / row["trace_ref"])
    trace["delivered"]["request_id"] = saved["request_id"]
    trace.update(requests=row["requests"], error=error, original_ledger_ref=original)
    log.write(job.root / row["trace_ref"], trace)
    rec["receipts"].update({ref: log.checksum(job.root / ref) for ref in refs})
    rec["checksum"] = log.digest(row)
    log.write(job.path("record_347.json", "records"), rec)
    job.elapsed = elapsed
    job.ok = int(status in qa.SUCCESS)
    job.failed = 1 - job.ok
    job.report(f"{QID} {status}，核验 656 条结果", "合并")
    state.update(new_requests=len(refs), retry_status=status,
                 latency_scope_347="Answer replay only, prior_latency_ms retains original runtime")
    qa.export(job, state)
    with (BASE / "results.jsonl").open("rb") as before, (job.root / "results.jsonl").open("rb") as after:
        changed = [i for i, (x, y) in enumerate(zip(before, after, strict=True)) if x != y]
    check(changed == [347], "Unexpected change in other answers")
    state["unchanged_rows"] = 655
    log.write(job.root / "run.json", state)
    job.report("其余 655 条逐字节一致，交付校验通过", "校验")


def prepare(job, hashes, base_state):
    root = job.root
    state = dict(base_state)
    for field in ("counts", "ended", "validated"):
        state.pop(field, None)
    state.update(run_id=root.name, started=job.started, status="retrying", command=COMMAND,
                 resumed_from=BASE.name, reused=655, checkpoint_ready=False,
                 source_manifest_sha256=MANIFEST, retry_query=QID, retry_request_sha256=REQUEST,
                 retry_limit=RETRIES, retry_code_sha256=log.checksum(Path(__file__)))
    state["differences"].append("Authorized answer-only replay after 11 prior unacknowledged attempts")
    log.write(root / "run.json", state)
    job.report("复制原始账本、共享图与记录", "准备")
    for ref, digest in hashes.items():
        name = ref.replace(BASE.name + "_", root.name + "_")
        if ref.startswith(("code/", "ledger/", "provenance/", "records/")):
            if ref in ("ledger/usage.json", "ledger/request_ledger.jsonl"):
                continue
        elif not ref.endswith("_samples.json"):
            continue
        target = root / name
        target.parent.mkdir(parents=True, exist_ok=True)
        if not target.exists() or log.checksum(target) != digest:
            shutil.copyfile(BASE / ref, target)
    dest = root / "code/experiments/ectqa/retry347/__main__.py"
    dest.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(__file__, dest)
    log.write(job.path("config.json"), state)
    return state


class RetryJob(qa.Job):
    def __init__(self, root):
        self.root = root
        self.start = time.monotonic()
        self.started = qa.build.now()
        self.phase = "初始化"
        self.cached = 655
        self.ok = self.failed = self.elapsed = 0
        self.lock = threading.Lock()
        self.stop = threading.Event()

    def __enter__(self):
        self.file = self.path("progress.log").open("a", encoding="utf-8")
        self.report(f"单题补跑，目录 {self.root}")
        self.timer = threading.Thread(target=self.heartbeat, daemon=True)
        self.timer.start()
        return self


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--live", action="store_true", help="仅补跑编号 347 的回答并合并")
    args = parser.parse_args()
    hashes, base_state, rec, last = inspect_source()
    with log.FileLock(qa.ROOT / ".ectqa.lock", timeout=0):
        roots = sorted(qa.ROOT.glob(PREFIX + "*"))
        check(len(roots) <= 1, "Multiple retry folders. Check the ledger.")
        if roots and (roots[0] / "checksums.sha256").exists():
            state = log.read(roots[0] / "run.json")
            print("本轮已结束，不重复付费。", roots[0], state["counts"])
            return
        if not args.live:
            print("仅离线检查，未发送请求。")
            return
        root = roots[0] if roots else qa.ROOT / (PREFIX + time.strftime("%Y%m%d_%H%M%S"))
        root.mkdir(exist_ok=True)
        with RetryJob(root) as job:
            state = prepare(job, hashes, base_state)
            saved, refs = replay(job, last)
            merge(job, state, rec, saved, refs)
        manifest = "".join(f"{log.checksum(p)}  {p.relative_to(root).as_posix()}\n"
                           for p in sorted(root.rglob("*")) if p.is_file())
        log.write(root / "checksums.sha256", manifest, text=True)
        print(root, state["counts"])


if __name__ == "__main__":
    main()


