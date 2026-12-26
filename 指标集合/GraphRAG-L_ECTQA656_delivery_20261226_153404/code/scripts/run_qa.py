"""GraphRAG-L ECT-QA Local base. Preview by default, --run starts or resumes QA."""
import argparse
import asyncio
import os
import shutil
import sys
import threading
import time
from datetime import datetime
from pathlib import Path

START = time.monotonic()
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"

from build_graph import Progress, duration
from filelock import FileLock
from adapters.common import INPUT, read, require, rows, save, sha, validate_source
from adapters.search import ask, check_graph, engine
from adapters.settings import prepare, register
from adapters.transport import Gateway, ROLES, digest, jsonl, resolve_credentials

RESULTS = ROOT / "results"
PREFIX = "GraphRAG-L_ECTQA656_qa656_"
GRAPH = "1c391f20f813fe8413c9cacc2424f2437c17f3bf52a2252d027a2122be76bf84"
LIMIT = 10
DELAYS = (1, 2, 4, 8, 16, 30, 30, 30, 30)


def questions():
    path = INPUT / "queries.jsonl"
    validate_source(path)
    items = rows(path)
    require(len(items) == 656 and all(
        set(q) == {"query_id", "question"} and q["question"].strip()
        and q["query_id"] == f"ectqa:local:base:{i}" for i, q in enumerate(items)),
        "Unexpected ECT-QA input")
    return items


def directory():
    jobs = list(RESULTS.glob(PREFIX + "*"))
    require(len(jobs) <= 1, "Multiple QA jobs found")
    if jobs:
        require(jobs[0].is_dir() and jobs[0].resolve().parent == RESULTS.resolve(), "Invalid QA directory")
        return jobs[0]
    out = RESULTS / (PREFIX + datetime.now().strftime("%Y%m%d_%H%M%S"))
    out.mkdir()
    return out


def snapshot(out):
    pointer = read(ROOT / "shared_graph.json")
    src = RESULTS / pointer["shared_graph_run"]
    require(pointer["task_id"] == "ect__GraphRAG-L" and src.resolve().parent == RESULTS.resolve()
            and pointer["status"] == read(src / "run.json")["status"] == "COMPLETED"
            and pointer["graph_sha256"] == GRAPH == read(src / "graph_check.json")["graph"],
            "Shared graph mismatch")
    if not (out / "graph_check.json").exists():
        for name in ("graph", "db"):
            shutil.copytree(src / name, out / name, dirs_exist_ok=True)
        save(out / "graph_check.json", read(src / "graph_check.json"))
    data, report, mapping = check_graph(out)
    require(report["graph"] == GRAPH and len(mapping) == 697 and not any(report[k] for k in
            ("documents_without_entities", "windows_without_entities", "communities_without_report")),
            "Incomplete QA graph")
    return data, mapping, pointer


class QAProgress(Progress):
    def progress_line(self, detail="", sample_seconds=None):
        done = self.reused + len(self.done)
        left = self.sample_total - done
        eta = duration(sum(self._durations) * left / len(self._durations)) if self._durations else "估算中"
        elapsed = duration(time.monotonic() - self.started)
        line = (f"{self.stage} | 问答 {done}/{self.sample_total} ({done/self.sample_total:.2%})"
                f" | 复用 {self.reused} | 本次成功 {self.success} 失败 {self.failure}"
                f" | 已用 {elapsed} | 预计剩余 {eta if left else '00:00:00'} | {detail}")
        if sample_seconds is not None:
            line += f" | 单题耗时 {sample_seconds:.2f} 秒"
        return line


class AnswerGateway(Gateway):
    """Retry only the answer. The base transport persists each attempt before sending."""
    def __init__(self, path, binding, progress, *, mock=None):
        super().__init__(path, binding, live=mock is None, mock=mock)
        self.graph = GRAPH
        self.progress = progress
        self.reserved = {}
        for file in self.dir.glob("*.intent"):
            r = read(file)
            qid = r["query_id"]
            require(r["graph"] == GRAPH and r["stage"] == "answer" and r["mock"] != self.live
                    and 1 <= r["attempt"] <= LIMIT and file.stem == r["id"], "Invalid intent")
            previous = self.reserved.setdefault(qid, r["logical_id"])
            require(previous == r["logical_id"], "Multiple prompts for one question")

    def request(self, stage, messages, query=None, evidence=None, attempt=1, sample_id=None):
        from adapters.transport import payload
        history = self.trace["attempts"] = []
        require(stage == "answer" and query == self.trace["query_id"] and attempt == 1, "QA only")
        body = payload("online", messages)
        key = digest([self.live, self.binding, GRAPH, query, stage, query,
                      ROLES["online"]["chat_completions_url"], body])
        require(self.reserved.setdefault(query, key) == key, "Question context changed")
        for n in range(1, LIMIT + 1):
            rid = digest([self.path.name, key, n])
            cached = self.record_path(rid).exists() or (self.dir / (rid + ".intent")).exists()
            if n > 1 and self.live and not cached:
                time.sleep(DELAYS[n - 2])
            self.progress.set_stage(f"{query} 第 {n}/{LIMIT} 次" + (" 恢复" if cached else ""))
            # The default online transport latches HTTP errors. This job explicitly continues.
            self.blocked = False
            r = super().request(stage, messages, query, evidence, n, query)
            require(r["id"] == rid and r["body"] == body and r["attempt"] == n
                    and r["query_id"] == query and r["logical_id"] == key, "Receipt mismatch")
            history.append(dict(attempt=n, id=rid, status=r["status"], http=r.get("http"),
                                reason=r.get("reason"), elapsed_s=r.get("elapsed_s")))
            if r["status"] in ("OK", "NOT_SENT"):
                break
            self.progress.write(self.progress.progress_line(
                f"{r['status']} HTTP {r.get('http')} " +
                ("达到上限，记录后继续下一题" if n == LIMIT else f"重试间隔 {DELAYS[n-1]} 秒")))
        return r


async def answer(search, gateway, mapping, q):
    gateway.trace = {}
    try:
        row = await ask(search, gateway, mapping, q)
    except Exception as exc:
        # An individual retrieval failure must not drop a question from the output.
        if gateway.trace.get("attempts") is not None or isinstance(exc, (MemoryError, OSError)):
            raise
        return dict(**q, status="FAILED", error="retrieval:" + type(exc).__name__,
                    attempts=[], retrieval_ok=False, raw_response_id=None, raw_response="",
                    answer="", native=None, delivered=None, capacity=None)
    r = gateway.trace["record"]
    state = r["status"]
    row.update(attempts=gateway.trace["attempts"], retrieval_ok=True, transport_status=state,
               usage=r.get("usage"), latency_ms=round(1000*r["elapsed_s"]) if "elapsed_s" in r else None,
               answer=row["raw_response"] if state == "OK" else "", error=None)
    if state != "OK":
        row["status"] = "NO_RECEIPT" if state == "UNKNOWN" else "FAILED"
        row["error"] = r.get("reason") or state
    return row


def export(out, named, results, gateway, p, status, started, binding):
    ledger = []
    if gateway is not None:
        gateway.client.close()
        for file in gateway.dir.glob("*.json"):
            record = read(file)
            ledger.append(dict(file=file.relative_to(out).as_posix(), **{
                k: v for k, v in record.items()
                if k not in ("body", "content", "receipt_raw", "reasoning")}))
        for file in gateway.dir.glob("*.intent"):
            if not gateway.record_path(file.stem).exists():
                r = read(file)
                ledger.append(dict(id=file.stem, query_id=r["query_id"], attempt=r["attempt"],
                                   start=r["start"], status="UNKNOWN", file=file.relative_to(out).as_posix()))
        jsonl(named("request_ledger.jsonl"), sorted(ledger, key=lambda r: r["start"]))
    failures = [r for r in results if r["status"] != "OK"]
    save(named("predictions.json"), results)
    jsonl(named("predictions.jsonl"), results)
    save(named("failures.json"), failures)
    sent = [r for r in ledger if r["status"] != "NOT_SENT"]
    usage = dict(reserved_attempts=len(sent), missing_usage=sum(not r.get("usage") for r in sent),
                 cost=None, **{k: sum((r.get("usage") or {}).get(k) or 0 for r in sent)
                               for k in ("prompt_tokens", "completion_tokens")})
    save(named("usage.json"), usage)
    manifest = dict(task_id="ect__GraphRAG-L", run_id=out.name, status=status, phase="qa",
                    graph=GRAPH, run_binding=binding, online_max_attempts=LIMIT,
                    total=p.sample_total, processed=len(results), reused=p.reused,
                    success=len(results)-len(failures), failed=len(failures), usage=usage,
                    started_local=started, ended_local=datetime.now().astimezone().isoformat(),
                    elapsed_seconds=time.monotonic()-START)
    save(named("run_manifest.json"), manifest)
    save(out / "run.json", manifest)


async def run(out, items):
    def named(suffix):
        return out / f"{out.name}_{suffix}"

    started = datetime.now().astimezone().isoformat()
    p = QAProgress(out, out.name, START, [dict(chunk_id=q["query_id"]) for q in items])
    records = out / "records"
    records.mkdir(exist_ok=True)
    results = []
    gateway = search = binding = None
    status = "FAILED_PIPELINE"
    previous_manifest = out / "run.json"
    previous_count = read(previous_manifest)["processed"] if previous_manifest.exists() else 0
    heartbeat = threading.Thread(target=p.heartbeat, daemon=True)
    heartbeat.start()
    try:
        p.set_stage("核验共享图副本")
        p.write(p.progress_line(str(out)))
        data, mapping, pointer = snapshot(out)
        p.set_stage("核验环境和配置")
        # Keep the original single-attempt adapter defaults separate from this job's retry policy.
        base = prepare(out / "baseline", mock=False)
        config = dict(task_id="ect__GraphRAG-L", shared_graph=pointer, adapter_binding=base,
                      script_sha256=sha(Path(__file__)), queries_sha256=sha(INPUT / "queries.jsonl"),
                      total=len(items), model=ROLES["online"], online_max_attempts=LIMIT,
                      retry_delays_s=list(DELAYS), http_transport_retries=0, evaluation=False,
                      retry_protocol_change="User requested ten total attempts per answer, then continue")
        binding = digest(config)
        config["run_binding"] = binding
        if named("config.json").exists():
            require(read(named("config.json")) == config, "QA configuration changed")
        else:
            save(named("config.json"), config)
        save(named("samples.json"), items)
        gateway = AnswerGateway(out, binding, p)
        for i, q in enumerate(items):
            start = time.monotonic()
            qid = q["query_id"]
            target = records / f"{out.name}_record_{i:03d}.json"
            prior = target.exists()
            if prior:
                row = read(target)
                require(row["query_id"] == qid and row["question"] == q["question"]
                        and row["graph"] == GRAPH and row["binding"] == binding, "Resume mismatch")
                if row["raw_response_id"]:
                    r = read(gateway.record_path(row["raw_response_id"]))
                    require(r["query_id"] == qid and r["status"] == row["transport_status"]
                            and r.get("content", "") == row["raw_response"], "Receipt mismatch")
            else:
                if search is None:
                    p.set_stage("加载 BGE-M3 和 Local Search")
                    resolve_credentials("online")
                    register(gateway)
                    search = engine(out, data)
                p.set_stage(f"检索 {qid}")
                row = await answer(search, gateway, mapping, q)
                row.update(task_id="ect__GraphRAG-L", graph=GRAPH, binding=binding,
                           elapsed_seconds=time.monotonic()-start)
                save(target, row)
            results.append(row)
            elapsed = time.monotonic()-start
            ok = row["status"] == "OK"
            with p.lock:
                if prior and ok:
                    p.reused += 1
                else:
                    p.done.add(qid)
                    p.success += int(ok)
                    p.failure += int(not ok)
                    if not prior:
                        p._durations.append(elapsed)
                p.stage = "恢复已记录结果" if prior else "问答"
                p.write(p.progress_line(f"{qid} {row['status']} 尝试 {len(row['attempts'])} 次", elapsed))
        status = "COMPLETED_WITH_FAILURES" if p.failure else "COMPLETED"
    except (KeyboardInterrupt, asyncio.CancelledError):
        status = "INTERRUPTED"
        raise
    finally:
        p.set_stage("导出结果")
        try:
            if gateway is not None and len(results) >= previous_count:
                export(out, named, results, gateway, p, status, started, binding)
            else:
                if gateway is not None:
                    gateway.client.close()
                p.write(p.progress_line("未恢复到上次进度，保留原有汇总文件"))
        except Exception:
            status = "EXPORT_FAILED"
            raise
        finally:
            p.closed.set()
            heartbeat.join(timeout=2)
            elapsed = time.monotonic()-START
            p.stage = "结束"
            p.write(p.progress_line(f"{status} | 总耗时 {duration(elapsed)} ({elapsed:.2f} 秒)"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", action="store_true", help="启动或续跑正式问答，会产生 API 费用")
    if parser.parse_args().run:
        with FileLock(RESULTS / "qa656.lock", timeout=0):
            asyncio.run(run(directory(), questions()))
    else:
        print(f"仅预览 | ECT-QA 656 题 | {ROLES['online']['model']} | 每题含首次最多 {LIMIT} 次，失败后继续。"
              " 正式运行请加 --run。")
