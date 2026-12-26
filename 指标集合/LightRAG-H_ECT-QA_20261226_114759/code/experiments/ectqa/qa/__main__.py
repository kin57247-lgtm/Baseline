"""Run the full ECT-QA Local base job only with --live."""
import argparse
import asyncio
from collections import Counter
from datetime import datetime
from pathlib import Path
import runpy
import shutil
import tempfile
import threading
import time

from .. import build, config as c, transport
from ..config import check, log
from .online import Online, PARAMS, RETRIES, SPEC, visible

GRAPH_ID = "22dba08d2d085b97eeb9ab2df119b00226ef85dec379cc7103507b97eb8ed74f"
PREFIX = "LightRAG-H_ECT-QA_full_"
ROOT = c.RUN.parent
TOTAL = 656
SUCCESS = ("OK", "ABSTAIN")


def duration(seconds):
    hours, rest = divmod(int(seconds), 3600)
    return f"{hours:02}:{rest // 60:02}:{rest % 60:02}"


class Job:
    def __init__(self):
        self.start = time.monotonic()
        self.started = build.now()
        base = PREFIX + datetime.now().strftime("%Y%m%d_%H%M%S")
        for i in range(10000):
            self.root = ROOT / (base if not i else f"{base}_{i:02}")
            try:
                self.root.mkdir()
                break
            except FileExistsError:
                continue
        else:
            raise FileExistsError(base)
        self.phase = "初始化"
        self.cached = self.ok = self.failed = self.elapsed = 0
        self.lock = threading.Lock()
        self.stop = threading.Event()

    def path(self, name, folder=""):
        return self.root / folder / (self.root.name + "_" + name)

    def report(self, message, phase=None):
        with self.lock:
            self.phase = phase or self.phase
            count = self.ok + self.failed
            done = count + self.cached
            left = TOTAL - done
            eta = duration(self.elapsed * left / count) if count else "估算中"
            line = (f"{datetime.now():%Y-%m-%d %H:%M:%S} | {self.phase} | {message} | "
                    f"{done}/{TOTAL} ({done/TOTAL:.2%}) | 复用 {self.cached} | "
                    f"本次成功 {self.ok} 失败 {self.failed} | 已用 {duration(time.monotonic()-self.start)}"
                    f" | 预计剩余 {eta if left else '00:00:00'}")
            print(line, file=self.file, flush=True)
            print(line, flush=True)

    def heartbeat(self):
        while not self.stop.wait(30):
            self.report("运行中")

    def __enter__(self):
        self.file = self.path("progress.log").open("x", encoding="utf-8")
        self.report(f"目录 {self.root}，日志 {self.file.name}")
        self.timer = threading.Thread(target=self.heartbeat, daemon=True)
        self.timer.start()
        return self

    def __exit__(self, kind, exc, tb):
        self.stop.set()
        self.timer.join()
        label = f"中止 {kind.__name__}" if kind else f"已完成，失败 {self.failed} 题"
        self.report(f"{label}，本次耗时 {time.monotonic()-self.start:.2f} 秒", "结束")
        self.file.close()


def verify_graph(graph, dep):
    manifest = log.read(graph / "build_manifest.json")
    check(manifest["ready_for_shared_query"] and manifest["task_id"] == c.TASK
          and manifest["dependency"] == dep and manifest["documents"] == 384
          and manifest["structured_windows"] == manifest["windows"] == 697
          and manifest["graph_id"] == GRAPH_ID == log.digest(manifest["files"])
          and manifest["window_sha256"] == log.checksum(graph / "windows.jsonl"),
          "Shared graph binding mismatch")
    folder = graph / "storage" / c.NS
    check({p.name: log.checksum(p) for p in folder.iterdir() if p.is_file()}
          == manifest["files"], "Shared graph checksum mismatch")


def prepare(job):
    job.report("核验环境和已发布图", "离线校验")
    dep = build.verify_binding()
    verify_graph(c.GRAPH, dep)
    for name in c.INPUTS:
        c.verified("data/ect384/" + name)
    qs = c.rows(c.DATA / "queries.jsonl")
    check(len(qs) == TOTAL and all(
        set(q) == {"query_id", "question"} and q["query_id"] == f"ectqa:local:base:{i}"
        and q["question"].strip() for i, q in enumerate(qs)), "Question list changed")
    code = job.root / "code"
    shutil.copytree(c.RUN / "code", code)
    files = [*Path(__file__).parent.glob("*.py"), c.HERE.parent / "complextr329/observe.py",
             c.HERE.parent / "complextr329/__init__.py", c.HERE.parent / "__init__.py"]
    adapter = {}
    for p in files:
        if p.is_file():
            name = p.relative_to(c.ROOT).as_posix()
            adapter[name] = log.checksum(p)
            (code / name).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(p, code / name)
    config = dict(task_id=c.TASK, graph_id=GRAPH_ID, build_dependency=dep,
                  inputs=c.INPUTS, input_manifest=c.PIN, commit=c.METHOD["commit"],
                  adapter=adapter, query=c.QUERY, cosine=c.METHOD["cosine_threshold"],
                  embedding=c.BGE, embedding_batch_size=c.BATCH, random_seed=None,
                  endpoint=SPEC["chat_completions_url"], requests=PARAMS,
                  automatic_retries=RETRIES, transport_retries=0, concurrency=1,
                  evidence_limit=c.COMMON["evidence_proxy_limit"],
                  request_limit=c.COMMON["answer_request_proxy_limit"],
                  differences=["User requested 10 extra transient retries instead of 0",
                               "Shared graph includes Terra recovery, see provenance/recovery_report.json"],
                  environment_and_prompts="code/resolved_config.json",
                  command="python -B -X utf8 -m experiments.ectqa.qa --live")
    log.write(job.path("config.json"), config)
    log.write(job.path("samples.json"), qs)
    return qs, config


def restore(job, qs, dep):
    for prev in sorted(ROOT.glob(PREFIX + "*"), reverse=True):
        if prev == job.root or not (prev / "run.json").is_file():
            continue
        state = log.read(prev / "run.json")
        if state.get("dependency") != dep or not state.get("checkpoint_ready"):
            continue
        job.report(f"检查 {prev.name}", "断点恢复")
        if (prev / "ledger/requests").is_dir():
            shutil.copytree(prev / "ledger/requests", job.root / "ledger/requests")
        for i, q in enumerate(qs):
            old = prev / "records" / f"{prev.name}_record_{i}.json"
            if not old.is_file():
                continue
            record = log.read(old)
            row = record["result"]
            if row["status"] not in SUCCESS:
                continue
            check(record["dependency"] == dep and all(row[k] == v for k, v in q.items())
                  and record["checksum"] == log.digest(row), "Invalid saved result")
            for ref, digest in record["receipts"].items():
                check(log.checksum(job.root / ref) == digest, "Receipt changed")
            trace = row["trace_ref"]
            (job.root / trace).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(prev / trace, job.root / trace)
            log.write(job.path(f"record_{i}.json", "records"), record)
            job.cached += 1
        return prev.name
    return None


def engine(session, storage):
    from lightrag import LightRAG
    args = build.arguments(build.forbidden, storage=storage)
    args["llm_model_name"] = SPEC["model"]
    for role, stage in (("keyword", "keyword"), ("query", "answer")):
        args["role_llm_configs"][role] = dict(func=session.callback(stage), max_async=1, timeout=10800)
    return LightRAG(**args)


def outcome(session, native):
    row = session.last or {}
    text = visible(row) if session.sent else ""
    message = native.get("llm_response") or {}
    answer = message.get("content") or ""
    if session.sent and row["status"] == "REFUSED" and text.strip():
        return "ABSTAIN", text, text, None
    if session.failure:
        return ("NO_RECEIPT" if row.get("status") == "NO_RECEIPT" else "FAILED",
                text, "", session.failure)
    if session.sent and text.strip() and answer.strip() and row["status"] == "OK":
        flag = answer.strip().upper().rstrip(".") == "UNKNOWN"
        return "ABSTAIN" if flag else "OK", text, answer, None
    if not session.sent and message.get("llm_generated") is False and answer.strip():
        return "ABSTAIN", answer, answer, None
    return "FAILED", text, "", native.get("message") or "No native answer"


async def ask(job, rag, online, sources, q, i):
    from lightrag import QueryParam
    from . import evidence
    start = time.monotonic()
    online.begin(q["query_id"])
    trace, native = {}, {}
    job.report(q["query_id"], "逐题问答")
    try:
        with evidence.capture(rag, online, sources, trace):
            native = await rag.aquery_llm(q["question"], param=QueryParam(**c.QUERY, stream=False))
    except Exception as exc:
        online.failure = online.failure or type(exc).__name__
    status, raw, answer, error = outcome(online, native)
    seconds = time.monotonic() - start
    refs = [ref for attempts in online.calls.values() for ref in attempts]
    trace_ref = f"provenance/queries/{i}.json"
    row = dict(**q, task_id=c.TASK, status=status, answer=answer, raw_response=raw,
               answer_items=None, error=error, trace_ref=trace_ref,
               ledger_ref=refs[-1] if refs else f"ledger/local/{i}.json",
               requests=online.calls, latency_ms=round(seconds * 1000),
               usage=((online.last or {}).get("receipt") or {}).get("usage")
               if online.sent and isinstance(online.last.get("receipt"), dict) else None,
               **evidence.fields(online, trace))
    if not refs:
        log.write(job.root / row["ledger_ref"], dict(**q, error=error, sent=False))
    trace.update(native_metadata=native.get("metadata"), error=error, requests=online.calls)
    log.write(job.root / trace_ref, trace)
    log.write(job.path(f"record_{i}.json", "records"),
              dict(result=row, dependency=online.dep, checksum=log.digest(row),
                   receipts={ref: log.checksum(job.root / ref) for ref in refs}))
    job.elapsed += seconds
    job.ok += int(status in SUCCESS)
    job.failed += int(status not in SUCCESS)
    job.report(f"{q['query_id']} {status} {error or ''}，耗时 {seconds:.2f} 秒", "逐题问答")


async def process(job, qs, dep, graph):
    from .evidence import Sources
    if job.cached == TOTAL:
        return
    sources = Sources(graph)
    with tempfile.TemporaryDirectory(prefix="ect-qa-") as tmp, transport.httpx2.Client(
        transport=transport.httpx2.HTTPTransport(retries=0), timeout=600, follow_redirects=False
    ) as client:
        session = Online(job.root, dep, transport.credentials(True), client, c.tokenizer(), job.report)
        storage = shutil.copytree(graph / "storage", Path(tmp) / "storage")
        rag = engine(session, storage)
        await rag.initialize_storages()
        try:
            for i, q in enumerate(qs):
                if job.path(f"record_{i}.json", "records").exists():
                    continue
                await ask(job, rag, session, sources, q, i)
                if session.halt:
                    raise RuntimeError("Account or checkpoint error. See latest record.")
        finally:
            await rag.finalize_storages()


def export(job, state):
    root = job.root
    counts, failures = Counter(), []

    def rows():
        for i in range(TOTAL):
            row = log.read(job.path(f"record_{i}.json", "records"))["result"]
            counts[row["status"]] += 1
            if row["status"] not in SUCCESS:
                failures.append(dict(query_id=row["query_id"], error=row["error"]))
            yield row

    log.write(root / "results.jsonl", rows(), lines=True)
    log.write(job.path("failures.json"), failures)
    verifier = runpy.run_path(str(c.verified("verify.py")))
    docs, windows, questions = [verifier["keyed"](c.DATA / name, key) for name, key in (
        ("documents.jsonl", "document_id"), ("windows.jsonl", "chunk_id"), ("queries.jsonl", "query_id"))]
    verifier["validate"](state, (docs, windows, questions), root / "results.jsonl")
    ledger = root / "ledger"
    attempts = list(log.ledger(ledger, {}))
    log.write(ledger / "request_ledger.jsonl", attempts, lines=True)
    report = {s: log.summary([r for r in attempts if r["stage"] == s]) for s in PARAMS}
    report["this_run"] = log.summary([r for r in attempts if r["run_id"] == root.name])
    report["build"] = log.read(ledger / "build/construction_cost.json")
    report["build_recovery"] = log.read(root / "provenance/recovery_report.json")
    log.write(ledger / "usage.json", report)
    state.update(status="complete_with_failures" if failures else "complete",
                 counts=counts, reused=job.cached, ended=build.now(), validated=True)
    log.write(root / "run.json", state)


def run(job):
    qs, config = prepare(job)
    dep = log.digest(config)
    state = dict(**config, dependency=dep, started=job.started, run_id=job.root.name,
                 status="running", resumed_from=restore(job, qs, dep), checkpoint_ready=True)
    log.write(job.root / "run.json", state)
    try:
        job.report("保存构图账本及共享图副本", "准备问答")
        graph = shutil.copytree(c.GRAPH, job.root / "provenance/shared_graph")
        verify_graph(graph, config["build_dependency"])
        shutil.copytree(c.LEDGER, job.root / "ledger/build")
        shutil.copy2(c.RUN / "recovery_report.json", job.root / "provenance")
        shutil.copy2(c.RUN / "run.json", job.root / "provenance/build_run.json")
        asyncio.run(process(job, qs, dep, graph))
        job.report("按原题序导出并校验", "交付自检")
        export(job, state)
    except BaseException as exc:
        state.update(status="interrupted", reason=type(exc).__name__, ended=build.now())
        log.write(job.root / "run.json", state)
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--live", action="store_true", help="启动 656 题付费问答，每阶段最多重试 10 次")
    if not parser.parse_args().live:
        parser.print_help()
        return
    with log.FileLock(ROOT / ".ectqa.lock", timeout=0):
        with Job() as job:
            run(job)
        hashes = (f"{log.checksum(p)}  {p.relative_to(job.root).as_posix()}\n"
                  for p in sorted(job.root.rglob("*")) if p.is_file())
        log.write(job.root / "checksums.sha256", "".join(hashes), text=True)


if __name__ == "__main__":
    main()
