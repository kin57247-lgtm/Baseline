"""TH-RAG ECT-QA Local base, 656 questions. Default: read-only local preflight."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, FIRST_COMPLETED, wait
from datetime import datetime, timedelta
from importlib.metadata import version
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
from threading import BoundedSemaphore
import tempfile
import time

import faiss
from filelock import FileLock
import numpy as np

import build_ectqa as build
import complextr_api as api
import complextr_log as log
import ectqa as data
import ectqa_answer as qa
import ectqa_index as shared

BUILD = data.OUTPUT / "TH-RAG_ECT-QA_20261223_1605"
PREFIX = "QA_TH-RAG_ECT-QA_"
SCRIPT = "run_ectqa_qa.cmd"
PROMPTS = ["prompt/topic_choice.py", "prompt/subtopic_choice.py", "prompt/answer_short.py"]
FILES = [
    SCRIPT,
    "run_ectqa_qa.py",
    "ectqa_answer.py",
    "generate/graph_rag.py",
    "generate/graph_based_rag_short.py",
    "generate/Retriever.py",
    "index/topic_choice.py",
    "index/subtopic_choice.py",
    *PROMPTS,
    *build.SOURCE,
]


def check_tokenizer():
    # Resolve the pinned tiktoken 0.14.0 cache even when a launcher redirects TEMP.
    name = "fb374d419588a4632f3f557e76b4b70aebbca790"
    expected = "446a9538cb6c348e3516120d7c08b09f57c36495e2acfffe59a5bf8b0cfb1a2d"
    locations = [
        os.getenv("TIKTOKEN_CACHE_DIR"),
        os.getenv("DATA_GYM_CACHE_DIR"),
        Path(tempfile.gettempdir()) / "data-gym-cache",
        Path.home() / "AppData/Local/Temp/data-gym-cache",
    ]
    for folder in filter(None, locations):
        file = Path(folder) / name
        if file.is_file() and log.checksum(file) == expected:
            os.environ["TIKTOKEN_CACHE_DIR"] = str(file.parent)
            api.proxy_tokens("offline")
            return expected
    raise RuntimeError("Missing local o200k_base vocabulary. Check TIKTOKEN_CACHE_DIR.")


def preflight():
    docs, windows, settings = build.preflight()
    questions = data.load_queries()
    if [q["query_id"] for q in questions] != [f"ectqa:local:base:{i}" for i in range(656)]:
        raise ValueError("Unexpected ECT-QA question IDs")
    data.checked("verify.py", data.FILES["verify.py"])
    if build.git("diff", "--no-ext-diff", data.METHOD["commit"], "--", *PROMPTS):
        raise ValueError("Native QA templates were modified")
    m = log.read(BUILD / "run.json")
    if (
        m["phase"] != "ready"
        or m["settings"] != settings
        or m["dependency"] != log.digest(settings)
        or m["failed"]
        or m["pending"]
        or m["successful"] != len(windows)
    ):
        raise RuntimeError("Expected the completed ECT-QA build. No graph will be rebuilt.")
    directory = (BUILD / m["shared_graph"]).parent
    saved = build.restore(BUILD, windows, m["dependency"])
    graph_dep = log.digest([m["dependency"], [log.digest(saved[cid]) for cid in windows]])
    info = shared.verify(directory, graph_dep)
    if not info["complete"] or info["failed_windows"] or info["run_id"] != BUILD.name:
        raise ValueError("Shared graph is incomplete")
    graph, _, kv, vectors, payload, documents, _ = shared.paths(directory)
    if (
        log.read(documents) != docs
        or log.read(kv) != windows
        or log.read(graph) != [saved[c]["result"] for c in windows]
    ):
        raise ValueError("Graph inputs changed")
    sources = qa.source_table(directory, docs, windows, info["vectors"])
    idx = faiss.deserialize_index(np.fromfile(str(vectors), dtype=np.uint8))
    edges = np.load(str(payload), allow_pickle=True).tolist()
    if (
        idx.d != 1024
        or idx.ntotal != len(sources)
        or [e["chunk_id"] for e in edges] != [s["selected_chunk_id"] for s in sources]
    ):
        raise ValueError("Mismatched FAISS index, payloads or source table")
    env = {
        s.split("==")[0]: version(s.split("==")[0])
        for s in (log.ROOT / "requirements-complextr329.lock").read_text().splitlines()
        if "==" in s
    }
    dep = dict(
        protocol=data.CONFIG["protocol"],
        task_id=data.TASK,
        tokenizer_sha256=check_tokenizer(),
        method=data.METHOD,
        common=data.COMMON,
        inputs={
            **settings["input_hashes"],
            "data/ect384/queries.jsonl": data.FILES["data/ect384/queries.jsonl"],
        },
        manifest_sha256=data.MANIFEST_SHA,
        graph=info,
        build_run_sha256=log.checksum(BUILD / "run.json"),
        source_sha256={p: log.checksum(log.ROOT / p) for p in FILES},
        prompt_sha256={p: log.checksum(log.ROOT / p) for p in PROMPTS},
        parameters={s: api.payload(s, []) for s in ("topic", "subtopic", "answer")},
        model_config_sha256=log.digest(api.ROLES["online"]),
        python=platform.python_version(),
        environment=env,
    )
    print(f"ECT-QA | {len(questions)} 题 | {len(docs)} 篇 | {len(windows)} 窗口 | {idx.ntotal} 向量")
    print(f"已核对共享图 {directory.name} | K1=30 K2=5 | {api.ROLES['online']['model']}/low | 自动重试 0")
    return questions, windows, sources, directory, dep


def prepare(root, directory, dep):
    path = root / "run.json"
    dependency = log.digest(dep)
    if path.exists():
        run = log.read(path)
        if run["dependency"] != dependency or run["settings"] != dep or run["run_id"] != root.name:
            raise RuntimeError(
                "Different graph, inputs, code or environment. Existing predictions preserved."
            )
        return run
    if (root / "ledger" / "requests").exists():
        raise RuntimeError("Missing run metadata for saved QA calls")
    print("正在保存构图记录、共享图、代码和依赖版本")
    code = root / "code"
    for f in FILES:
        (code / f).parent.mkdir(exist_ok=True, parents=True)
        shutil.copyfile(log.ROOT / f, code / f)
    (code / "qa.diff").write_bytes(
        build.git(
            "diff", "--no-ext-diff", data.METHOD["commit"], "--", "generate", "index", "config.py", "prompt"
        )
    )
    log.write(
        code / "environment.lock", "".join(f"{k}=={v}\n" for k, v in dep["environment"].items()), text=True
    )
    for src, dest in [
        (directory, root / "provenance" / directory.name),
        (BUILD / "ledger", root / "ledger" / "construction"),
        (BUILD / "code", code / "construction"),
    ]:
        shutil.copytree(src, dest, dirs_exist_ok=True, ignore=shutil.ignore_patterns("*.tmp", "*.lock"))
    shutil.copyfile(BUILD / "run.json", root / "provenance" / "build_run.json")
    shared.verify(root / "provenance" / directory.name, dep["graph"]["dependency"])
    run = dict(
        task_id=data.TASK,
        run_id=root.name,
        started_at=time.time(),
        phase="prepared",
        settings=dep,
        dependency=dependency,
        sessions=[],
        seed=None,
        platform=platform.platform(),
        method="TH-RAG",
        dataset="ECT-QA Local base",
        build_run=BUILD.name,
        shared_graph=f"provenance/{directory.name}/shared_graph.json",
        construction_cost_ref="ledger/construction/construction_cost.json",
        online_cost_ref="ledger/online_cost.json",
        build_reused=True,
        qa_reads_labels=False,
        notes=[
            "Author short answer, fixed full corpus, native topic/subtopic and edge order.",
            "Shared mixed GLM/Terra graph. No construction charged to QA.",
            "Usage refers to final answer. Ledger includes all navigation calls.",
            "Latency covers the question worker. Explicit abstentions use a deterministic pattern.",
            "Delivered units describe the submitted request. Delivery confirmation is separate.",
            "No judge, external retrieval or blind answer extraction.",
        ],
    )
    log.write(path, run)
    return run


def restore(root, questions, dep):
    rows = {}
    for q in questions:
        qid = q["query_id"]
        path = root / "ledger" / "questions" / (log.digest(qid) + ".json")
        if not path.exists():
            continue
        rec = log.read(path)
        result = rec["result"]
        if (
            rec["dependency"] != dep
            or rec["query_id"] != qid
            or result["query_id"] != qid
            or result["question"] != q["query"]
            or rec["result_sha256"] != log.digest(result)
            or log.checksum(root / result["trace_ref"]) != rec["trace_sha256"]
        ):
            raise RuntimeError("Changed saved question: " + qid)
        for c in rec["calls"]:
            p = root / c["record"]
            if log.checksum(p) != c["file_sha256"]:
                raise RuntimeError("Changed saved receipt: " + qid)
            row = log.read(p)
            if row["fingerprint"] != log.digest([dep, row["request"]]) or row["item"] != qid:
                raise RuntimeError("Wrong saved request: " + qid)
        rows[qid] = result
    return rows


def collect(root, selected, rows, dep, retriever, windows, sources, workers):
    resumed = sum(q["query_id"] in rows for q in selected)
    todo = iter(q for q in selected if q["query_id"] not in rows)
    started = time.monotonic()
    jobs = set()
    stopped = False
    unknown = 0

    def report():
        stats = Counter(rows[q["query_id"]]["status"] for q in selected if q["query_id"] in rows)
        n = sum(stats.values())
        left = len(selected) - n
        elapsed = int(time.monotonic() - started)
        eta = round(elapsed * left / (n - resumed)) if n > resumed and not stopped else None
        now = datetime.now(build.TZ)
        log.write(
            root / "progress.json",
            dict(
                run_id=root.name,
                updated_at=now.isoformat(),
                selected=len(selected),
                processed=n,
                resumed=resumed,
                remaining=left,
                statuses=stats,
                elapsed_s=elapsed,
                eta_s=eta,
                phase="paused" if stopped else "qa",
            ),
        )
        print(
            f"[{now:%H:%M:%S}] {n}/{len(selected)} ({n/len(selected):.1%}) | 成功 {stats['OK']} "
            f"拒答 {stats['ABSTAIN']} 失败 {stats['FAILED']} 无回执 {stats['NO_RECEIPT']} "
            f"复用 {resumed} 剩余 {left} | 耗时 {timedelta(seconds=elapsed)} "
            f"预计剩余 {timedelta(seconds=eta) if eta is not None else '待估算'}",
            flush=True,
        )

    report()
    with ThreadPoolExecutor(max_workers=workers) as pool:
        while True:
            while not stopped and len(jobs) < workers:
                q = next(todo, None)
                if q is None:
                    break
                jobs.add(pool.submit(qa.process, root, q, dep, retriever, windows, sources))
            if not jobs:
                break
            done, jobs = wait(jobs, timeout=15, return_when=FIRST_COMPLETED)
            for future in done:
                row, halt = future.result()
                rows[row["query_id"]] = row
                if row["error"]:
                    print(row["query_id"], row["error"], flush=True)
                unknown = unknown + 1 if row["status"] == "NO_RECEIPT" else 0
                stopped = stopped or halt or unknown >= 3
            report()
    return stopped


def export(root, questions, run, rows):
    ledger = root / "ledger"
    calls = sorted(log.ledger(ledger, {}), key=lambda r: r["queued_at"])
    for c in calls:
        req = log.read(ledger / c["record"])["request"]
        c["request_sha256"] = log.digest(req)
        if c["stage"] not in run["settings"]["parameters"] or req != api.payload(
            c["stage"], req["messages"]
        ):
            raise ValueError("Unexpected online parameters")
    log.write(ledger / "request_ledger.jsonl", calls, lines=True)
    log.write(ledger / "failures.jsonl", (c for c in calls if c["status"] != "OK"), lines=True)
    report = dict(
        total=log.summary(calls),
        stages={
            s: log.summary([c for c in calls if c["stage"] == s]) for s in ("topic", "subtopic", "answer")
        },
    )
    log.write(ledger / "online_cost.json", report)
    ordered = [rows[q["query_id"]] for q in questions if q["query_id"] in rows]
    complete = len(ordered) == len(questions)
    filename = "results.jsonl" if complete else "provenance/partial_results.jsonl"
    path = root / filename
    log.write(path, ordered, lines=True)
    if complete:
        data.checked("verify.py", data.FILES["verify.py"])
        subprocess.run(
            [sys.executable, "-B", "-X", "utf8", str(data.PACKAGE / "verify.py"), data.TASK, str(path)],
            check=True,
        )
        shutil.copyfile(path, root / (root.name + "_results.jsonl"))
    counts = Counter(r["status"] for r in ordered)
    run.update(
        phase="verified" if complete else "partial",
        updated_at=time.time(),
        processed=len(ordered),
        remaining=len(questions) - len(ordered),
        statuses=dict(counts),
        result_file=filename,
        online_requests=report["total"]["requests"],
        returned_models=Counter(c["returned_model"] or "unknown" for c in calls),
        result_sha256=log.checksum(path),
    )
    if complete:
        run.setdefault("ended_at", time.time())
    log.write(root / "run.json", run)
    log.write(
        root / "progress.json",
        dict(
            run_id=root.name,
            updated_at=datetime.now(build.TZ).isoformat(),
            total=len(questions),
            processed=len(ordered),
            remaining=run["remaining"],
            statuses=counts,
            phase=run["phase"],
        ),
    )
    log.write(
        root / "checksums.sha256",
        "".join(
            f"{log.checksum(p)}  {p.relative_to(root).as_posix()}\n"
            for p in sorted(root.rglob("*"))
            if p.is_file()
            and p.name != "checksums.sha256"
            and p.suffix != ".tmp"
            and (p.suffix != ".lock" or "code" in p.parts)
        ),
        text=True,
    )
    print(f"{run['phase']} | {dict(counts)} | {path}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true", help="Validate inputs locally (default)")
    mode.add_argument("--run", action="store_true", help="Start or resume online QA")
    mode.add_argument("--export", action="store_true", help="Re-export saved records without model calls")
    parser.add_argument("--workers", type=int, choices=range(1, api.MAX_ACTIVE + 1), default=2)
    parser.add_argument("--limit", type=int, help="Select the first N questions including completed ones")
    args = parser.parse_args()
    if args.limit is not None and (not args.run or not 1 <= args.limit <= 656):
        parser.error("--limit requires --run and 1..656")
    os.environ["HF_HUB_OFFLINE"] = os.environ["TRANSFORMERS_OFFLINE"] = "1"
    questions, windows, sources, directory, dep = preflight()
    if not args.export:
        api.endpoint("online")
    if not args.run and not args.export:
        print("离线预检通过。未发起模型请求，未启动问答。")
        return 0
    api.SLOT_DIR = log.ROOT.parent / ".complextr-api-slots"
    api._SLOTS = BoundedSemaphore(args.workers)
    with FileLock(data.OUTPUT / "qa.lock", timeout=0):
        runs = [p for p in data.OUTPUT.glob(PREFIX + "*") if p.is_dir()]
        if len(runs) > 1 or (args.export and (not runs or not (runs[0] / "run.json").is_file())):
            parser.error("Expected one existing ECT-QA prediction directory")
        root = runs[0] if runs else data.OUTPUT / (PREFIX + datetime.now(build.TZ).strftime("%Y%m%d_%H%M"))
        print(f"输出目录 {root}", flush=True)
        run = prepare(root, directory, dep)
        dependency = run["dependency"]
        rows = restore(root, questions, dependency)
        selected = questions[: args.limit]
        stopped = False
        if args.run and any(q["query_id"] not in rows for q in selected):
            session = dict(
                started_at=time.time(),
                workers=args.workers,
                limit=args.limit,
                resumed=len(rows),
                command=SCRIPT + " " + subprocess.list2cmdline(sys.argv[1:]),
            )
            run["sessions"].append(session)
            run["phase"] = "qa"
            log.write(root / "run.json", run)
            try:
                print("正在加载已有共享图与向量索引", flush=True)
                retriever = qa.open_retriever(directory, args.workers, api.client_for("online"))
                stopped = collect(
                    root, selected, rows, dependency, retriever, windows, sources, args.workers
                )
            finally:
                session["ended_at"] = time.time()
                log.write(root / "run.json", run)
        export(root, questions, run, rows)
        if stopped:
            print("检测到鉴权、额度、限流或连续无回执问题，已停止派发新问题。请查看 ledger/failures.jsonl。")
            return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
