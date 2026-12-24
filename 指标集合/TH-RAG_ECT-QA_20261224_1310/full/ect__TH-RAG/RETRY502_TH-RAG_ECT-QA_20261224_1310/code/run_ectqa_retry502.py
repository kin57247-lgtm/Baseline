"""Resume only the 178 ECT-QA failures from 20261223_2239. Offline unless --run."""
import argparse
from collections import Counter, defaultdict
from datetime import datetime
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from threading import BoundedSemaphore
import time

from filelock import FileLock

import complextr_api as api
import complextr_log as log
import ectqa as data
import ectqa_answer as qa
import run_ectqa_qa as base


ORIGINAL = data.OUTPUT / "QA_TH-RAG_ECT-QA_20261223_2239"
MANIFEST = "3dc8851c820c9f78a46516feeca57aef3a4e18310314695c81d91c7fb97e0698"
PREFIX = "RETRY502_TH-RAG_ECT-QA_"
SCRIPT = "run_ectqa_retry502.cmd"
DELAYS = (5, 10, 20, 40, 60, 60, 60, 60, 60, 60)


class Retry502:
    """Keep one immutable checkpoint per attempt and one terminal call per logical branch."""

    def __init__(self, client, allowed):
        self.client = client
        self.allowed = allowed

    def complete(self, stage, messages, *, evidence=None, branch=None):
        outer = log.CURRENT.get()
        qid, ledger, dep = outer["item"], outer["folder"], outer["dependency"]
        if qid not in self.allowed or stage not in ("topic", "subtopic", "answer"):
            raise ValueError("Outside ECT-QA 502 recovery scope")
        body = api.payload(stage, messages)
        fingerprint = log.digest([dep, body])
        previous = None
        for n in range(len(DELAYS) + 1):
            # This branch is local ledger metadata only. Model, request body and prompt stay identical.
            key = branch if n == 0 else {"original_branch": branch, "retry_502": n}
            rid = log.digest([qid, stage, key])
            path = ledger / "requests" / (rid + ".json")
            if not path.exists():
                if n:
                    delay = max(0, previous["ended_at"] + DELAYS[n - 1] - time.time())
                    print(
                        f"{qid} | {stage} {branch or ''} | HTTP 502 重试 {n}/{len(DELAYS)}，等待 {delay:.1f} 秒",
                        flush=True,
                    )
                    if delay:
                        time.sleep(delay)
                # Keep transient failures out of qa.process's final status calculation.
                with log.scope(ledger, qid, dep):
                    try:
                        self.client.complete(stage, messages, evidence=evidence, branch=key)
                    except (ValueError, RuntimeError):
                        if not path.exists():
                            raise
            row = log.read(path)
            if (
                row["request_id"] != rid
                or row["item"] != qid
                or row["stage"] != stage
                or row["branch"] != key
                or row["fingerprint"] != fingerprint
                or row["request"] != body
            ):
                raise ValueError(f"Request changed for {qid} / {stage}. No replay.")
            if row["status"] == "HTTP_ERROR" and row.get("http_status") == 502 and n < len(DELAYS):
                previous = row
                continue
            outer["calls"][rid] = stage
            if row["status"] == "OK":
                return row["receipt"]["choices"][0]["message"]["content"]
            raise RuntimeError(f"{qid} {stage} {row['status']} {row.get('http_status')} after {n} retries")


def inspect_original(questions, dep):
    manifest = ORIGINAL / "checksums.sha256"
    if log.checksum(manifest) != MANIFEST:
        raise ValueError("Original ECT-QA file list changed")
    hashes = {
        name: h
        for h, name in (line.split("  ", 1) for line in manifest.read_text(encoding="utf8").splitlines())
    }
    for name in ("run.json", "results.jsonl", "ledger/request_ledger.jsonl"):
        if log.checksum(ORIGINAL / name) != hashes[name]:
            raise ValueError("Original changed: " + name)
    run = log.read(ORIGINAL / "run.json")
    if run["dependency"] != log.digest(dep) or run["settings"] != dep or run["phase"] != "verified":
        raise ValueError("Original experiment code, data, environment or graph differs")
    grouped = defaultdict(list)
    receipts = {}
    with (ORIGINAL / "ledger/request_ledger.jsonl").open(encoding="utf8") as stream:
        for line in stream:
            c = json.loads(line)
            rid = log.digest([c["item"], c["stage"], c["branch"]])
            path = "ledger/requests/" + rid + ".json"
            if rid != c["request_id"] or "ledger/" + c["record"] != path or path in receipts:
                raise ValueError("Inconsistent request ledger")
            receipts[path] = hashes[path]
            grouped[c["item"]].append(c)
    targets = []
    stages = Counter()
    retained = 0
    with (ORIGINAL / "results.jsonl").open(encoding="utf8") as stream:
        for q, line in zip(questions, stream, strict=True):
            row = json.loads(line)
            qid = q["query_id"]
            if row["query_id"] != qid or row["question"] != q["query"] or qid not in grouped:
                raise ValueError("Original question mismatch")
            calls = grouped[qid]
            bad = [c for c in calls if c["status"] != "OK"]
            if row["status"] in ("OK", "ABSTAIN") and not bad:
                continue
            if (
                row["status"] != "FAILED"
                or not bad
                or row["raw_response"]
                or any(c["status"] != "HTTP_ERROR" or c.get("http_status") != 502 for c in bad)
                or len({c["stage"] for c in bad}) != 1
            ):
                raise ValueError("Unexpected failure category: " + qid)
            targets.append(q)
            stages[bad[0]["stage"]] += 1
            retained += len(calls) - len(bad)
    if stages != {"topic": 42, "subtopic": 123, "answer": 13} or len(receipts) != 6205 or retained != 1106:
        raise ValueError("Unexpected 502 recovery cohort")
    print(f"仅补跑 {len(targets)} 题 {dict(stages)} | 保留 478 题及失败题内 {retained} 条成功请求")
    print(f"补跑规则覆盖原配置 | 仅 HTTP 502 最多重试 {len(DELAYS)} 次，其他错误不重试")
    return targets, receipts, hashes


def initialize(root, directory, dep, questions, targets, receipts, hashes):
    run = base.prepare(root, directory, dep)
    ids = {q["query_id"] for q in targets}
    policy = dict(
        source_run=ORIGINAL.name,
        source_manifest=MANIFEST,
        scripts={name: log.checksum(log.ROOT / name) for name in (SCRIPT, Path(__file__).name)},
        backoff_seconds=list(DELAYS),
        http_status=502,
        max_retries=len(DELAYS),
        selected=len(ids),
        original_requests=len(receipts),
    )
    if "retry_policy" in run:
        if run["retry_policy"] != policy:
            raise RuntimeError("Recovery script or source changed. Old results preserved.")
    else:
        print("正在复制原始回执和保留题目的检查点，原目录保持只读。", flush=True)
        for name in policy["scripts"]:
            shutil.copyfile(log.ROOT / name, root / "code" / name)
        for name in ("run.json", "checksums.sha256"):
            dest = root / "provenance" / "original" / name
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(ORIGINAL / name, dest)
        for q in questions:
            qid = q["query_id"]
            stem = log.digest(qid) + ".json"
            for name in ("ledger/questions/" + stem, "provenance/queries/" + stem):
                dest = (root / "provenance" / "original" if qid in ids else root) / name
                dest.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(ORIGINAL / name, dest)
                if log.checksum(dest) != hashes[name]:
                    raise ValueError("Invalid copied trace: " + name)
        (root / "ledger" / "requests").mkdir(parents=True, exist_ok=True)
        for name in receipts:
            shutil.copyfile(ORIGINAL / name, root / name)
        log.write(root / "retry_targets.jsonl", targets, lines=True)
        run["retry_policy"] = policy
        run["notes"].extend(
            [
                "User-authorized 502 recovery. Base automatic_retries=0 remains the SDK setting.",
                "Only HTTP 502 gets up to 10 additional sends, counting the original 502 as attempt zero.",
                "Request ledger includes original and new calls. Retry number is stored in branch.retry_502.",
                "Original failed checkpoints are archived under provenance/original. Their references use the original run.",
                "Question records reference terminal attempts. retry_remaining.jsonl lists current unresolved questions.",
            ]
        )
        log.write(root / "run.json", run)
    for name, expected in receipts.items():
        if log.checksum(root / name) != expected:
            raise ValueError("Original receipt mismatch: " + name)
    return run


def summarize(root, targets, rows, receipts):
    unresolved = []
    counts = Counter()
    for q in targets:
        row = rows.get(q["query_id"])
        status = row["status"] if row else "PENDING"
        counts[status] += 1
        if status not in ("OK", "ABSTAIN"):
            unresolved.append(
                dict(
                    **q,
                    status=status,
                    error=row["error"] if row else None,
                    ledger_ref=row["ledger_ref"] if row else None,
                )
            )
    fresh = [c for c in log.ledger(root / "ledger", {}) if "ledger/" + c["record"] not in receipts]
    log.write(root / "retry_remaining.jsonl", unresolved, lines=True)
    report = dict(
        selected=len(targets),
        statuses=dict(counts),
        unresolved=len(unresolved),
        new_calls=log.summary(fresh),
    )
    log.write(root / "retry_summary.json", report)
    print(f"本批 {dict(counts)} | 新增请求 {len(fresh)} | 尚未获得回答 {len(unresolved)}")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true", help="Offline only (default)")
    mode.add_argument("--run", action="store_true", help="Start or resume the 178-question recovery")
    parser.add_argument("--workers", type=int, choices=range(1, api.MAX_ACTIVE + 1), default=2)
    args = parser.parse_args()
    os.environ["HF_HUB_OFFLINE"] = os.environ["TRANSFORMERS_OFFLINE"] = "1"
    questions, windows, sources, directory, dep = base.preflight()
    targets, receipts, hashes = inspect_original(questions, dep)
    api.endpoint("online")
    if not args.run:
        print("补跑离线预检通过，未发起 API 请求。")
        return 0
    api.SLOT_DIR = log.ROOT.parent / ".complextr-api-slots"
    api._SLOTS = BoundedSemaphore(args.workers)
    with FileLock(data.OUTPUT / "qa.lock", timeout=0):
        runs = [p for p in data.OUTPUT.glob(PREFIX + "*") if p.is_dir()]
        if len(runs) > 1:
            parser.error("Multiple retry directories. Refusing ambiguous resume.")
        root = (
            runs[0]
            if runs
            else data.OUTPUT / (PREFIX + datetime.now(base.build.TZ).strftime("%Y%m%d_%H%M"))
        )
        print(f"补跑及合并结果目录 {root}", flush=True)
        run = initialize(root, directory, dep, questions, targets, receipts, hashes)
        dependency = run["dependency"]
        rows = base.restore(root, questions, dependency)
        ids = {q["query_id"] for q in targets}
        if len(rows.keys() - ids) != len(questions) - len(ids):
            raise ValueError("Missing preserved question. No repeat calls allowed.")
        pending = ids - rows.keys()
        if run["phase"] == "verified" and not pending:
            if log.checksum(root / "results.jsonl") != run["result_sha256"]:
                raise ValueError("Merged output changed")
            print("补跑已结束，不会重复发送。", run["statuses"])
            return 0
        stopped = False
        if pending:
            session = dict(
                started_at=time.time(),
                workers=args.workers,
                resumed=len(ids) - len(pending),
                command=SCRIPT + " " + subprocess.list2cmdline(sys.argv[1:]),
            )
            run["sessions"].append(session)
            run["phase"] = "retry502"
            log.write(root / "run.json", run)
            try:
                print(f"加载既有索引，待处理 {len(pending)}/{len(ids)} 题，并发 {args.workers}", flush=True)
                client = Retry502(api.client_for("online"), pending)
                retriever = qa.open_retriever(directory, args.workers, client)
                stopped = base.collect(
                    root, targets, rows, dependency, retriever, windows, sources, args.workers
                )
            finally:
                session["ended_at"] = time.time()
                log.write(root / "run.json", run)
        run["recovery"] = summarize(root, targets, rows, receipts)
        base.export(root, questions, run, rows)
        if stopped:
            print("已暂停派发新题。请检查鉴权、额度、限流或连续无回执问题。")
            return 2
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
