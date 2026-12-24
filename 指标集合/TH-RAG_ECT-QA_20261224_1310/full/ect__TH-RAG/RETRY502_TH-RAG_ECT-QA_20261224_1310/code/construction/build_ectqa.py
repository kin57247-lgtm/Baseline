"""Build ECT-QA Local base only. No live work unless --run or --index-only."""
import argparse
from collections import Counter
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from datetime import datetime, timedelta, timezone
from importlib.metadata import version
import os
import platform
import shutil
import subprocess
import sys
import time

from filelock import FileLock

import complextr_api as api
import complextr_log as log
import ectqa as data
import ectqa_index as shared
from index.graph_construction import EXTRACTION_PROMPT, call_model, parse_triples_response

ROOT = log.ROOT
PROMPT = "prompt/extract_graph.py"
SOURCE = [
    "build_ectqa.py",
    "run_ectqa_build.cmd",
    "ectqa.py",
    "ectqa_index.py",
    "complextr.py",
    "complextr_api.py",
    "complextr_log.py",
    "config.py",
    "index/graph_construction.py",
    "index/json_to_gexf.py",
    "index/edge_embedding.py",
    "index/bge_m3.py",
    PROMPT,
    "requirements-complextr329.lock",
]
TZ = timezone(timedelta(hours=8))


def git(*args):
    return subprocess.check_output(["git", "-c", f"safe.directory={ROOT.as_posix()}", *args], cwd=ROOT)


def preflight():
    # Reuse the existing client/encoder only while their full settings match this handoff.
    if api.COMMON != data.COMMON or api.METHOD != data.METHOD:
        raise RuntimeError("TH-RAG model or method configuration mismatch")
    commit = data.METHOD["commit"]
    if git("rev-parse", "HEAD").decode().strip() != commit:
        raise RuntimeError("Unexpected TH-RAG commit")
    if git("diff", "--no-ext-diff", commit, "--", PROMPT):
        raise RuntimeError("Native extraction prompt was modified")
    if version("tiktoken") != data.COMMON["tiktoken_version"]:
        raise RuntimeError("Use the pinned tiktoken version")
    shared.bge_m3.check_snapshot()
    docs, windows = data.load_corpus()
    inputs = {
        k: v
        for k, v in data.FILES.items()
        if k in {"config.json", "data/ect384/documents.jsonl", "data/ect384/windows.jsonl"}
    }
    settings = dict(
        input_hashes=inputs,
        manifest_sha256=data.MANIFEST_SHA,
        task_id=data.TASK,
        upstream=data.METHOD,
        protocol=data.CONFIG["protocol"],
        common=data.COMMON,
        source_sha256={s: log.checksum(ROOT / s) for s in SOURCE},
        prompt_sha256=log.checksum(ROOT / PROMPT),
        seed=None,
        build_parameters=api.payload("build", []),
        permitted_refusal_parameters=api.payload("answer", []),
    )
    return docs, windows, settings


def prepare(root, settings):
    path = root / "run.json"
    if path.exists():
        run = log.read(path)
        if run["settings"] != settings or run["run_id"] != root.name:
            raise RuntimeError("Changed run inputs, code or parameters. Existing records preserved.")
        return run
    if (root / "ledger").exists() or (root / "provenance").exists():
        raise RuntimeError("Missing run.json for existing results")
    code = root / "code"
    for s in SOURCE:
        (code / s).parent.mkdir(exist_ok=True, parents=True)
        shutil.copyfile(ROOT / s, code / s)
    shutil.copyfile(data.PACKAGE / "config.json", code / "handoff_config.json")
    # The pre-existing API and BGE adapters pin this reference configuration.
    shutil.copyfile(api.HANDOFF / "baseline_config.json", code / "reference_baseline_config.json")
    (code / "upstream.diff").write_bytes(
        git("diff", "--no-ext-diff", data.METHOD["commit"], "--", "config.py", "index", "prompt")
    )
    versions = {}
    for line in (ROOT / "requirements-complextr329.lock").read_text().splitlines():
        if "==" in line:
            name = line.split("==")[0]
            versions[name] = version(name)
    log.write(code / "environment.lock", "".join(f"{k}=={v}\n" for k, v in versions.items()), text=True)
    run = dict(
        task_id=data.TASK,
        run_id=root.name,
        settings=settings,
        dependency=log.digest(settings),
        started_at=time.time(),
        python=platform.python_version(),
        platform=platform.platform(),
        sessions=[],
        phase="build",
        reads_questions=False,
        differences=[
            "Fixed ECT windows without re-chunking",
            "Verified sentence-to-window mapping",
            "Role-specific transport and offline dense BGE-M3",
        ],
    )
    log.write(path, run)
    return run


def item_path(root, cid):
    return root / "ledger" / "build" / (log.digest(cid) + ".json")


def verify_call(row, item, dep, text, stage):
    req = row["request"]
    messages = req["messages"]
    if not (
        row["item"] == item
        and row["stage"] == "build"
        and row["request_id"] == log.digest([item, "build", None])
        and row["fingerprint"] == log.digest([dep, req])
        and req == api.payload(stage, messages)
        and messages[1]["content"] == EXTRACTION_PROMPT.replace("{{document}}", text)
    ):
        raise RuntimeError("Incompatible saved request: " + item)


def rejected(row):
    raw = row.get("receipt")
    error = raw.get("error") if isinstance(raw, dict) else None
    return row["status"] == "REFUSED" or (
        row.get("http_status") == 400 and isinstance(error, dict) and str(error.get("code")) == "1301"
    )


def extract(root, cid, text, dep, allow_terra):
    ledger = root / "ledger"
    attempts = []
    block = None
    row = None
    for stage in ("build", "answer"):
        supplement = stage == "answer"
        item = cid + ("/terra-1" if supplement else "")
        rid = log.digest([item, "build", None])
        path = ledger / "requests" / (rid + ".json")
        if supplement and (row is None or not rejected(row) or not (allow_terra or path.exists())):
            break
        model = api.ROLES["online" if supplement else "build"]["model"]
        if path.exists():
            verify_call(log.read(path), item, dep, text, stage)
        with log.scope(ledger, item, dep) as state:
            try:
                if supplement:
                    state["construction_refusal"] = row["request_id"]
                    raw = api.client_for("online").complete(
                        "answer", row["request"]["messages"], evidence=text
                    )
                    result = dict(
                        chunk_id=cid, content=text, triples=parse_triples_response(raw, strict=True)
                    )
                else:
                    result = call_model(api.client_for("build"), model, text, cid, preserve_window=True)
                error = None
            except (RuntimeError, ValueError, TypeError, KeyError, AttributeError, IndexError) as exc:
                if not path.exists():
                    raise
                error = type(exc).__name__
            row = log.read(path)
            verify_call(row, item, dep, text, stage)
            if error is None:
                if row["receipt"].get("model", model) != model:
                    error = "MODEL_MISMATCH"
                elif not result["triples"]:
                    error = "NO_TRIPLES"
                else:
                    for triple in result["triples"]:
                        s = triple.get("sentence")
                        sentences = s if isinstance(s, list) else [s]
                        if not sentences or not all(
                            isinstance(v, str) and v.strip() for v in triple["triple"] + sentences
                        ):
                            error = "INVALID_EDGE"
                            break
                        triple.pop("chunk_id", None)  # Source identity comes only from the fixed input.
            if error is None:
                block = result
            attempts.append(
                dict(
                    request_id=rid,
                    request_sha256=log.digest(row["request"]),
                    receipt_file_sha256=log.checksum(path),
                    model=model,
                    status=row["status"],
                    http_status=row.get("http_status"),
                    reason=row.get("reason") or error,
                    refusal=rejected(row),
                    format=state.get("format"),
                )
            )
        if block is not None:
            break
    record = dict(
        item=cid,
        model=attempts[-1]["model"],
        attempts=attempts,
        dependency=dep,
        calls={a["request_id"]: "build" for a in attempts},
        failed=block is None,
        result=block
        or dict(
            chunk_id=cid,
            content=text,
            triples=[],
            error=attempts[-1]["status"] if attempts[-1]["status"] != "OK" else attempts[-1]["reason"],
        ),
    )
    log.write(item_path(root, cid), record)
    return record


def restore(root, windows, dep):
    records = {}
    for cid, w in windows.items():
        p = item_path(root, cid)
        if not p.exists():
            continue
        r = log.read(p)
        if (
            r["item"] != cid
            or r["dependency"] != dep
            or r["result"]["chunk_id"] != cid
            or r["result"]["content"] != w["content"]
            or r["failed"] == bool(r["result"]["triples"])
        ):
            raise RuntimeError("Invalid saved window: " + cid)
        for i, a in enumerate(r["attempts"]):
            rp = root / "ledger" / "requests" / (a["request_id"] + ".json")
            if log.checksum(rp) != a["receipt_file_sha256"]:
                raise RuntimeError("Saved receipt changed: " + cid)
            verify_call(
                log.read(rp), cid + ("/terra-1" if i else ""), dep, w["content"], "answer" if i else "build"
            )
        records[cid] = r
    return records


def collect(root, windows, records, dep, args):
    selected = list(windows)[: args.limit]

    def needs_work(cid):
        record = records.get(cid)
        if not record:
            return True
        if not (record["failed"] and len(record["attempts"]) == 1 and record["attempts"][0]["refusal"]):
            return False
        # A previously authorized supplement may have been saved just before an interruption.
        rid = log.digest([cid + "/terra-1", "build", None])
        return args.terra_on_refusal or (root / "ledger" / "requests" / (rid + ".json")).is_file()

    start = time.monotonic()
    finished = 0
    stopped = False
    consecutive_unknown = 0
    jobs = {}
    queued = [cid for cid in selected if needs_work(cid)]
    todo = iter(queued)

    def progress():
        elapsed = time.monotonic() - start
        left = len(queued) - finished
        failed = sum(records[c]["failed"] for c in selected if c in records)
        done = sum(c in records for c in selected)
        eta = int(elapsed * left / finished) if finished and not stopped else None
        now = datetime.now(TZ)
        log.write(
            root / "progress.json",
            dict(
                run_id=root.name,
                updated_at=now.isoformat(),
                phase="paused" if stopped else "extraction",
                total=len(windows),
                selected=len(selected),
                processed=done,
                successful=done - failed,
                failed=failed,
                remaining_jobs=left,
                eta_s=eta,
            ),
        )
        print(
            f"[{now:%H:%M:%S}] 窗口 {done}/{len(selected)} ({done/len(selected):.1%}) "
            f"成功 {done-failed} 失败 {failed} 本次剩余 {left} 耗时 {timedelta(seconds=int(elapsed))} "
            f"预计剩余 {timedelta(seconds=eta) if eta is not None else '待估算'}",
            flush=True,
        )

    progress()
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        while True:
            while not stopped and len(jobs) < args.workers:
                cid = next(todo, None)
                if cid is None:
                    break
                future = pool.submit(
                    extract, root, cid, windows[cid]["content"], dep, args.terra_on_refusal
                )
                jobs[future] = cid
            if not jobs:
                break
            done, _ = wait(jobs, timeout=15, return_when=FIRST_COMPLETED)
            for future in done:
                cid = jobs.pop(future)
                r = records[cid] = future.result()
                finished += 1
                a = r["attempts"][-1]
                if r["failed"]:
                    print(cid, a["status"], a["http_status"], a["reason"], flush=True)
                consecutive_unknown = consecutive_unknown + 1 if a["status"] == "UNKNOWN" else 0
                if (
                    a["http_status"] in (401, 402, 403, 429)
                    or a["reason"] == "MODEL_MISMATCH"
                    or consecutive_unknown >= 3
                ):
                    stopped = True
            progress()
    if stopped:
        raise RuntimeError(
            "Paused after account, quota, model or repeated network errors. Check ledger before resuming."
        )


def finalize(root, run, windows, records):
    ledger = root / "ledger"
    report = log.export(ledger)
    attempts = [
        dict(chunk_id=cid, **a) for cid in windows if cid in records for a in records[cid]["attempts"]
    ]
    log.write(ledger / "attempts.jsonl", attempts, lines=True)
    failed = [
        dict(chunk_id=cid, document_id=windows[cid]["document_id"], attempts=records[cid]["attempts"])
        for cid in windows
        if cid in records and records[cid]["failed"]
    ]
    log.write(root / "failed_windows.jsonl", failed, lines=True)
    run.update(
        processed=len(records),
        successful=len(records) - len(failed),
        failed=len(failed),
        pending=len(windows) - len(records),
        refusal_count=sum(a["refusal"] for a in attempts),
        no_receipt=report["total"]["no_receipt"],
        mixed_build=any(len(r["attempts"]) > 1 for r in records.values()),
        success_by_model=Counter(r["model"] for r in records.values() if not r["failed"]),
        cost_ref="ledger/construction_cost.json",
        updated_at=time.time(),
        ended_at=run["sessions"][-1]["ended_at"],
    )
    log.write(root / "run.json", run)
    log.write(
        root / "progress.json",
        dict(
            run_id=root.name,
            updated_at=datetime.now(TZ).isoformat(),
            phase=run["phase"],
            total=len(windows),
            processed=len(records),
            successful=run["successful"],
            failed=len(failed),
            pending=run["pending"],
        ),
    )
    files = sorted(
        p
        for p in root.rglob("*")
        if p.is_file() and p.name != "checksums.sha256" and p.suffix not in (".lock", ".tmp")
    )
    log.write(
        root / "checksums.sha256",
        "".join(f"{log.checksum(p)}  {p.relative_to(root).as_posix()}\n" for p in files),
        text=True,
    )


def execute(root, docs, windows, settings, args):
    run = prepare(root, settings)
    dep = run["dependency"]
    records = restore(root, windows, dep)
    print(f"输出目录 {root}\n可复用窗口记录 {len(records)}，本次并发 {args.workers}", flush=True)
    session = dict(
        started_at=time.time(),
        workers=args.workers,
        batch_size=args.batch_size,
        limit=args.limit,
        terra_on_refusal=args.terra_on_refusal,
        command="run_ectqa_build.cmd " + subprocess.list2cmdline(sys.argv[1:]),
    )
    run["sessions"].append(session)
    run["phase"] = "extraction" if args.run else "index"
    run.pop("ended_at", None)
    if args.limit is None:
        run.pop("shared_graph", None)
    log.write(root / "run.json", run)
    try:
        if args.run:
            collect(root, windows, records, dep, args)
        if args.limit is not None and args.limit < len(windows):
            run["phase"] = "pilot"
            print("仅保存试跑记录。使用 --run 继续全量构图。")
            return
        if len(records) != len(windows):
            raise RuntimeError("Missing window records. Use --run to finish extraction first.")
        run["phase"] = "index"
        log.write(root / "progress.json", dict(phase="index", run_id=root.name, processed=len(records)))
        print("正在合并共享图并检查或生成 BGE-M3 向量索引…", flush=True)
        graph_dep = log.digest([dep, [log.digest(records[c]) for c in windows]])
        directory = root / "provenance" / ("index_" + graph_dep[:16])
        info = shared.publish(directory, docs, windows, records, graph_dep, args.batch_size)
        run["shared_graph"] = (directory / "shared_graph.json").relative_to(root).as_posix()
        run["phase"] = "ready" if info["complete"] else "partial"
        print(
            f"共享图 {run['phase']}，成功 {info['successful']}/{len(windows)}，"
            f"三元组 {info['triples']}，向量 {info['vectors']}\n{directory}",
            flush=True,
        )
    except BaseException:
        run["phase"] = "interrupted_" + run["phase"]
        records = restore(root, windows, dep)
        raise
    finally:
        session.update(ended_at=time.time(), phase=run["phase"])
        finalize(root, run, windows, records)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true", help="Offline input checks only (default)")
    mode.add_argument("--run", action="store_true", help="Send billable GLM calls for pending windows")
    mode.add_argument(
        "--index-only", action="store_true", help="Local merge/index from completed checkpoints"
    )
    parser.add_argument("--workers", type=int, default=2, choices=range(1, api.MAX_ACTIVE + 1))
    parser.add_argument("--batch-size", type=int, default=16, choices=range(1, 17))
    parser.add_argument("--limit", type=int, help="Process only the first N windows; reuse on full run")
    parser.add_argument(
        "--terra-on-refusal",
        action="store_true",
        help="Explicitly authorize one Terra attempt only for saved GLM provider refusals",
    )
    args = parser.parse_args()
    if args.terra_on_refusal and not args.run:
        parser.error("--terra-on-refusal requires --run")
    if args.limit is not None and (not args.run or not 1 <= args.limit <= 697):
        parser.error("--limit requires --run and a value from 1 to 697")
    os.environ["HF_HUB_OFFLINE"] = os.environ["TRANSFORMERS_OFFLINE"] = "1"
    api.SLOT_DIR = ROOT.parent / ".complextr-api-slots"
    docs, windows, settings = preflight()
    print(f"{data.TASK} | {len(docs)} 篇原文，{len(windows)} 个固定窗口 | GLM low | BGE-M3 1024 维")
    if not args.index_only:
        api.endpoint("build")
    if args.terra_on_refusal:
        api.endpoint("online")
    if not (args.run or args.index_only):
        print("预检通过。未读取问题，未调用模型，未生成实验结果。")
        return
    data.OUTPUT.mkdir(exist_ok=True, parents=True)
    with FileLock(data.OUTPUT / "build.lock", timeout=0):
        runs = sorted(p for p in data.OUTPUT.glob("TH-RAG_ECT-QA_*") if p.is_dir())
        if len(runs) > 1:
            raise RuntimeError("Multiple ECT-QA runs found. Cannot infer which to resume.")
        if args.index_only and not runs:
            parser.error("No saved run to index")
        root = runs[0] if runs else data.OUTPUT / datetime.now(TZ).strftime("TH-RAG_ECT-QA_%Y%m%d_%H%M")
        execute(root, docs, windows, settings, args)


if __name__ == "__main__":
    main()
