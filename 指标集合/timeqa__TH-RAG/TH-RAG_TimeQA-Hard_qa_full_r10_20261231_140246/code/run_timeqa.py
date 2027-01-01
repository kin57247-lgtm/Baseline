"""TH-RAG TimeQA-Hard. No model calls unless --run is explicitly specified."""
import argparse
from collections import Counter
from datetime import datetime
from importlib.metadata import version
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import tempfile
from threading import BoundedSemaphore
import time

STARTED = time.monotonic()
WALL_START = time.time()

from filelock import FileLock
import complextr_log as log
import timeqa_job as job
import timeqa_data as data
import timeqa_api as api
import timeqa_graph as graph
import timeqa_answer as qa
import timeqa_export as delivery

ROOT = log.ROOT
PROMPTS = [
    "prompt/" + p + ".py" for p in ("extract_graph", "topic_choice", "subtopic_choice", "answer_short")
]
FILES = [
    "TimeQA-Hard.md",
    "run_timeqa.cmd",
    "run_timeqa_build.cmd",
    "run_timeqa_qa.cmd",
    "run_timeqa.py",
    "timeqa_job.py",
    "run_timeqa_build_glm-5.3-flash.cmd",
    "run_timeqa_qa_gpt-6.1-terra.cmd",
    "run_timeqa_supplement_gpt-6.1-terra.cmd",
    "timeqa_data.py",
    "timeqa_graph.py",
    "timeqa_bge.py",
    "timeqa_answer.py",
    "timeqa_api.py",
    "timeqa_export.py",
    "complextr_log.py",
    "complextr.py",
    "config.py",
    "requirements-complextr329.lock",
    "generate/Retriever.py",
    "generate/graph_rag.py",
    "generate/graph_based_rag_short.py",
    "index/graph_construction.py",
    "index/json_to_gexf.py",
    "index/edge_embedding.py",
    "index/topic_choice.py",
    "index/subtopic_choice.py",
    *PROMPTS,
]


def git(*args):
    return subprocess.check_output(["git", "-c", f"safe.directory={ROOT.as_posix()}", *args], cwd=ROOT)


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
    commit = data.METHOD["commit"]
    if git("rev-parse", "HEAD").decode().strip() != commit or git(
        "diff", "--no-ext-diff", commit, "--", *PROMPTS
    ):
        raise RuntimeError("Unexpected repository version or altered author prompts")
    if version("tiktoken") != data.COMMON["tiktoken_version"]:
        raise RuntimeError("Requires pinned tiktoken")
    token_hash = check_tokenizer()
    graph.bge_m3.check_snapshot()
    docs, windows = data.load_corpus()
    env = {
        line.split("==")[0]: version(line.split("==")[0])
        for line in (ROOT / "requirements-complextr329.lock").read_text().splitlines()
        if "==" in line
    }
    settings = dict(
        sdk_retries=0,
        application_retries=api.RETRIES,
        retry_profile="experimental" if api.RETRIES else "handoff",
        protocol=data.CONFIG["protocol"],
        task_id=data.TASK,
        manifest_sha256=data.MANIFEST_SHA,
        inputs=data.FILES,
        method=data.METHOD,
        common=data.COMMON,
        tokenizer_sha256=token_hash,
        source_sha256={f: log.checksum(ROOT / f) for f in FILES},
        prompt_sha256={f: log.checksum(ROOT / f) for f in PROMPTS},
        parameters={s: api.payload(s, []) for s in ("build", "topic", "subtopic", "answer")},
        environment=env,
        python=platform.python_version(),
        seed=None,
    )
    message = f"{data.TASK} | {len(docs)} 篇 | {len(windows)} 固定窗口 | GLM temperature=0 | 在线 {api.ROLES['online']['model']} | 应用重试 {api.RETRIES}"
    if job.CURRENT:
        job.event(message)
    else:
        print(message)
    return docs, windows, settings


def check():
    delivery.verify()
    docs, windows, settings = preflight()
    queries = data.load_queries()
    # Check every actual extraction prompt locally, without creating any network client.
    prefix = {"role": "system", "content": "You extract factual triples from text and return valid JSON."}
    maximum = max(
        api.proxy_tokens(
            api.payload(
                "build",
                [
                    prefix,
                    {
                        "role": "user",
                        "content": graph.EXTRACTION_PROMPT.replace("{{document}}", w["content"]),
                    },
                ],
            )
        )
        for w in windows.values()
    )
    print(f"离线通过 | {len(queries)} 题 | {len({q['query'] for q in queries})} 种题面 | 构图请求最大代理词元 {maximum}")
    print("TimeQA-Hard | K1=30 K2=5 | 不检查密钥、不调用模型、不写入实验结果")


def prepare(root, settings):
    path = root / "run.json"
    dep = log.digest(settings)
    if path.exists():
        run = log.read(path)
        if run["dependency"] != dep or run["settings"] != settings or run["run_id"] != root.name:
            raise RuntimeError("Changed code, environment or inputs. Existing run preserved.")
        return run
    if (root / "ledger").exists() or (root / "provenance").exists():
        raise RuntimeError("Cannot recover without run.json")
    for f in FILES:
        dest = root / "code" / f
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / f, dest)
    for f in (
        "manifest.json",
        "config.json",
        "tasks.csv",
        "verify.py",
        "README_zh.md",
        "return_example.json",
    ):
        target = root / "code" / "protocol" / f
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data.checked(f, data.MANIFEST_SHA if f == "manifest.json" else data.FILES[f]))
    (root / "code" / "upstream.diff").write_bytes(
        git(
            "diff", "--no-ext-diff", data.METHOD["commit"], "--", "index", "generate", "config.py", "prompt"
        )
    )
    log.write(
        root / "code" / "environment.lock",
        "".join(f"{k}=={v}\n" for k, v in settings["environment"].items()),
        text=True,
    )
    run = dict(
        task_id=data.TASK,
        method="TH-RAG",
        dataset="TimeQA-Hard DyG",
        run_id=root.name,
        started_at=time.time(),
        settings=settings,
        dependency=dep,
        sessions=[],
        phase="created",
        platform=platform.platform(),
        seed=None,
        source_time=None,
        build_reads_questions=False,
        differences=[
            "Use original supplied windows and sparse query IDs; same-text questions are independent.",
            "Native TH-RAG short answer. No extra temporal module, unknown publication dates.",
            "GLM single window, explicit temperature=0. SDK retries disabled.",
            (
                "NONSTANDARD: up to 10 application retries per request."
                if api.RETRIES
                else "Application retries disabled."
            ),
            "Terra supplement requires explicit separate command and a saved provider refusal.",
            "Local BGE-M3 FP32. Actual returned answers retained. No judge or Doc F1.",
            "ABSTAIN is a local text flag, not a semantic judgment. Unconfirmed submissions are marked.",
        ],
    )
    log.write(path, run)
    return run


def graph_key(dep, windows, records):
    return log.digest([dep, [log.digest(records[cid]) for cid in windows]])


def build(root, run, docs, windows, args):
    if run.get("qa_dependency"):
        raise RuntimeError("Index is sealed for QA. Cannot change it.")
    dep = run.get("build_dependency", run["dependency"])
    job.event("核对窗口与抽取回执", "构图检查")
    records = graph.restore(root, windows, dep)
    previous = None
    if run.get("shared_graph"):
        manifest = root / run["shared_graph"]
        if log.checksum(manifest) != run["graph_manifest_sha256"]:
            raise ValueError("Changed base graph")
        previous = (manifest.parent, run["index_id"])
        graph.verify(*previous)
    if args.stage == "supplement" and len(records) != len(windows):
        raise RuntimeError("Finish the initial GLM pass before supplementing saved refusals")
    if args.stage in ("index", "supplement") and run.get("build_dependency"):
        if run.get("index_id","").startswith("005cdaae788c3667") and run.get("parent_run","").startswith("TH-RAG_TimeQA-Hard_build_") and graph_key(dep, windows, records) != run["index_id"]:
            raise ValueError("Base checkpoint mismatch")
        run["offline_empty"] = graph.recover_empty(root, records, windows)
        if args.stage == "supplement":
            run["supplement_retries"] = 0
            job.event("仅对明确拒绝的原始请求补建一次，关闭自动重试", "Terra 补建")
        log.write(root / "run.json", run)
    prior_retries = api.RETRIES
    try:
        if args.stage == "supplement" and "supplement_retries" in run:
            api.RETRIES = run["supplement_retries"]
        if args.stage != "index":
            graph.collect(root, windows, records, dep, args)
        elif job.CURRENT:
            for cid, record in records.items():
                job.CURRENT.record(cid, record)
            held = sum(r["failed"] for r in records.values())
            job.CURRENT.begin("索引检查", len(windows), len(records) - held, held)
    finally:
        api.RETRIES = prior_retries
        failed = [dict(chunk_id=k, attempts=v["attempts"]) for k, v in records.items() if v["failed"]]
        log.write(root / "failed_windows.jsonl", failed, lines=True)
        run["construction"] = dict(
            processed=len(records),
            pending=len(windows) - len(records),
            failed=len(failed),
            successful=len(records) - len(failed),
            mixed=any(len(v["attempts"]) > 1 for v in records.values()),
            by_model=Counter(v["model"] for v in records.values() if not v["failed"]),
        )
    if len(records) < len(windows) or (args.limit and args.limit < len(windows)):
        run["phase"] = "pilot"
        job.event("仅保留检查点。全部窗口处理后才能构建全库索引。")
        return
    if not run["construction"]["successful"]:
        run["phase"] = "partial_index"
        job.event("没有有效三元组，保留失败记录，未发布索引")
        return
    key = graph_key(run["dependency"], windows, records)
    folder = root / "provenance" / ("index_" + key[:16])
    job.event("合并已完成窗口，建立或复核共享索引…", "共享索引")
    info = graph.publish(folder, docs, windows, records, key, args.batch_size, previous)
    run.update(
        index_id=key,
        graph_owner=info["run_id"],
        shared_graph=(folder / "shared_graph.json").relative_to(root).as_posix(),
        graph_manifest_sha256=log.checksum(folder / "shared_graph.json"),
        phase="ready" if info["complete"] else "partial_index",
    )
    job.event(
        f"{run['phase']} | 三元组 {info['triples']} | 向量 {info['vectors']} | 窗口失败 {len(info['failed_windows'])}"
    )


def open_index(root, run, docs, windows):
    if not run.get("shared_graph"):
        raise RuntimeError("Complete the build first")
    meta = root / run["shared_graph"]
    if log.checksum(meta) != run["graph_manifest_sha256"]:
        raise ValueError("Changed graph manifest")
    records = graph.restore(root, windows, run.get("build_dependency", run["dependency"]))
    if len(records) != len(windows) or graph_key(run["dependency"], windows, records) != run["index_id"]:
        raise ValueError("Graph is stale. Re-seal the index before answering.")
    info = graph.verify(meta.parent, run["index_id"])
    if info["run_id"] != run.get("graph_owner", root.name) or info["task_id"] != data.TASK:
        raise ValueError("Incorrect graph identity")
    sources = qa.source_table(meta.parent, docs, windows, info["vectors"])
    return info, meta.parent, sources


def answer(root, run, docs, windows, questions, args):
    job.event("复核共享索引和来源映射", "问答检查")
    info, folder, sources = open_index(root, run, docs, windows)
    if not info["complete"] and not (args.allow_partial_index or run.get("partial_index_accepted")):
        raise RuntimeError("Incomplete graph. Review failed_windows.jsonl before QA.")
    dep = log.digest([run["dependency"], info, questions])
    if run.get("qa_dependency", dep) != dep:
        raise RuntimeError("Changed graph, config or question set")
    if args.stage == "export" and not run.get("qa_dependency"):
        raise RuntimeError("No QA run to export")
    run.update(qa_dependency=dep, partial_index_accepted=not info["complete"])
    selected = questions[: args.limit]
    rows = qa.restore(root, selected, dep)
    stopped = False
    if args.stage == "qa" and any(q["query_id"] not in rows for q in selected):
        log.write(root / "run.json", run)
        job.event("加载 BGE-M3 和共享图", "模型加载")
        retriever = qa.open_retriever(folder, args.workers, api.client_for("online"))
        if [e["chunk_id"] for e in retriever.embedder.payloads] != [
            s["selected_chunk_id"] for s in sources
        ] or retriever.embedder.index.ntotal != len(sources):
            raise RuntimeError("Vector mapping mismatch")
        stopped = qa.collect(root, selected, rows, dep, retriever, windows, sources, args.workers)
    elif all(q["query_id"] in rows for q in selected):
        qa.collect(root, selected, rows, dep, None, windows, sources, args.workers)
    job.event("按原题序保存并核验结果", "核验")
    delivery.results(root, run, questions, rows)
    if stopped:
        raise RuntimeError("Paused. Inspect request ledger before continuing.")


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument(
        "stage",
        nargs="?",
        default="check",
        choices=("check", "build", "supplement", "index", "qa", "export"),
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--run", action="store_true", help="Enable billable requests for this stage")
    mode.add_argument("--check", action="store_true", help="Offline checks only")
    parser.add_argument("--workers", type=int, choices=range(1, 9), default=2)
    parser.add_argument("--batch-size", type=int, choices=range(1, 17), default=16)
    parser.add_argument(
        "--limit", type=int, help="Only the first N windows/questions including saved records"
    )
    parser.add_argument(
        "--allow-partial-index", action="store_true", help="After reviewing all failed windows"
    )
    parser.add_argument(
        "--retries",
        type=int,
        choices=(0, 10),
        default=0,
        help="0 for handoff, 10 for a separate nonstandard run",
    )
    parser.add_argument(
        "--fresh", action="store_true", help="Start this build or QA stage without its prior checkpoints"
    )
    args = parser.parse_args()
    if args.fresh and args.stage not in ("build", "qa"):
        parser.error("--fresh is only for build and qa")
    api.RETRIES = args.retries
    args.terra_on_refusal = args.stage == "supplement"
    if args.limit is not None and (
        args.stage not in ("build", "qa")
        or not 1 <= args.limit <= (3324 if args.stage == "build" else 2613)
    ):
        parser.error("Invalid --limit for this stage")
    if args.allow_partial_index and args.stage != "qa":
        parser.error("--allow-partial-index is only for QA")
    online = args.stage in ("build", "supplement", "qa")
    os.environ["HF_HUB_OFFLINE"] = os.environ["TRANSFORMERS_OFFLINE"] = "1"
    if args.run and not online:
        parser.error("--run is only for billable stages")
    if args.check or args.stage == "check" or (online and not args.run):
        check()
        return 0
    return execute(args, online)


def execute(args, online):
    api._SLOTS = BoundedSemaphore(args.workers)
    data.OUTPUT.mkdir(exist_ok=True, parents=True)
    with FileLock(data.OUTPUT / "experiment.lock", timeout=0):
        stamp = datetime.fromtimestamp(WALL_START).strftime("%Y%m%d_%H%M%S")
        root = job.allocate(data.OUTPUT, args.stage, args.limit, args.retries, stamp)
        online_qa = args.stage in ("qa", "export")
        current = job.CURRENT = job.Job(root, STARTED, args.limit or (2613 if online_qa else 3324))
        session = dict(
            started_at=WALL_START,
            command="run_timeqa.cmd " + subprocess.list2cmdline(sys.argv[1:]),
            workers=args.workers,
            batch_size=args.batch_size,
            limit=args.limit,
            stage=args.stage,
            retries=args.retries,
            fresh=args.fresh,
        )
        run = None
        status = "interrupted_" + args.stage
        try:
            job.event("检查数据、模型版本与环境", "预检")
            docs, windows, settings = preflight()
            questions = data.load_queries() if online_qa else None
            samples = (
                questions
                if online_qa
                else [dict(chunk_id=k, document_id=w["document_id"]) for k, w in windows.items()]
            )
            samples = samples[: args.limit]
            current.total = len(samples)
            log.write(
                job.named(root, "config.json"), dict(run_id=root.name, session=session, settings=settings)
            )
            log.write(job.named(root, "samples.json"), samples)
            if online:
                api.endpoint("build" if args.stage == "build" else "online")
            run = prepare(root, settings)
            run.update(
                started_at=WALL_START,
                stage=args.stage,
                limit=args.limit,
                initialized=False,
                phase=args.stage,
            )
            run["sessions"].append(session)
            job.inherit(root, run, args)
            run["initialized"] = True
            log.write(root / "run.json", run)
            try:
                if online_qa:
                    answer(root, run, docs, windows, questions, args)
                else:
                    build(root, run, docs, windows, args)
            except BaseException:
                run["phase"] = status
                raise
            finally:
                job.event("保存记录并按阶段核算用量", "保存")
                current.summarize(run)
                delivery.finalize(root, run)
            if args.stage == "export":
                if run["phase"] not in ("verified", "incomplete"):
                    raise RuntimeError("All 2613 rows are required to package results")
                job.event("校验并导出两卷交付文件", "打包")
                delivery.pack(root, run)
            status = run["phase"]
            return 2 if status in ("incomplete", "partial_index") else 0
        except BaseException as exc:
            job.event(f"中断 {type(exc).__name__}，请检查终端和回执", "中断")
            raise
        finally:
            job.CURRENT = None
            current.finish(status)


if __name__ == "__main__":
    raise SystemExit(main())
