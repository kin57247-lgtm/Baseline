"""Online process. Never import the scorer or open evaluation labels."""
import argparse
import asyncio
import json
import os
import subprocess
import sys
import threading
import time
from dataclasses import asdict
from datetime import datetime
from pathlib import Path

from temporal583.materials import INPUTS, MANIFEST as PACKAGE_HASH, ROOT, RUN, check, digest, read, sha, sources


def no_labels(event, args):
    if event == "open" and isinstance(args[0], (str, bytes)):
        path = os.fsdecode(args[0]).replace("\\", "/").lower()
        if "_labels.jsonl" in path or "基线补实验交接_20261207/evaluation/" in path:
            raise PermissionError("Evaluation is isolated from QA")


if __name__ == "__main__":
    sys.addaudithook(no_labels)
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TEMPORAL_RAG_ENABLE_SEASONAL_MATCHING"] = "0"

import httpx
import tiktoken
from filelock import FileLock
from temporal583.corpus import load_corpus, questions, verify_storage
from temporal583.job_progress import duration
from temporal583.providers import resolve
from temporal583.runtime import TEMPLATES, QueryParam, create_graph, get_prompts, local_bge
from .online import ONLINE_RETRIES, Online, atomic
from .reports import BASE, BUILD, FREEZE, GRAPH, HANDOFF, MANIFEST, RESULTS, construction, export

GIT = ["git", "-c", f"safe.directory={ROOT.as_posix()}"]
PREFIX = "TG-RAG_Temporal583_QA_"
ADAPTERS = {
    "tgrag/src/core/building.py": "501df5c9450fd6c196129775c47dbae55daef8f9fe5f6d504e753ceabd5880ab",
    "tgrag/src/core/querying.py": "9527157849c690c9fdf1b9e5facfac39bb9dc7336ece2c012db7720721197cd7",
    "temporal583/ledger.py": "263e4c3982c756c4878c7613ed47a77a9ff735db65485cbd2cc15267c95d4077",
}


def prepare(device):
    lock = read(BASE / "freeze.json")
    check(digest(json.dumps(lock, sort_keys=True).encode())[:16] == FREEZE, "Build lock changed")
    check(sha(HANDOFF / "manifest.json") == PACKAGE_HASH, "Handoff changed")
    for name in INPUTS:
        check(sha(RUN / "input" / name) == lock["hashes"]["data/temporal305/"+name], name)
    check(sha(RUN / "baseline_config.json") == lock["hashes"]["baseline_config.json"], "Config drift")
    cfg = read(RUN / "baseline_config.json")
    method, common = cfg["methods"]["TG-RAG"], cfg["common"]
    handoff_retries = common["automatic_retries"]
    common["automatic_retries"] = ONLINE_RETRIES
    check(tiktoken.__version__ == common["tiktoken_version"], "Wrong tokenizer")
    commit = subprocess.check_output(GIT + ["rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    check(commit == lock["official_commit"] == method["commit"], "Commit drift")
    preflight = BASE / "offline_37998a958e/report.json"
    check(sha(preflight) == "6238ed69bb5469cd3be1e58a4c900c22df9e1e260f26a8871f1968713402c362", "Preflight changed")
    pre = read(preflight)
    params = asdict(QueryParam.from_config(method))
    check(pre["status"] == "PASS" and pre["query"]["query_param"] == params, "QueryParam drift")
    files = sources()
    for name, expected in (lock["source_sha256"] | ADAPTERS).items():
        if name != "temporal583/test_build.py":
            check(files.get(name) == expected, "Source drift: "+name)
    for path in [*(ROOT / "tgqa").glob("*.py"), ROOT / "qa_temporal583.ps1"]:
        files[path.relative_to(ROOT).as_posix()] = sha(path)
    build = read(MANIFEST)
    check(build["status"] == "COMPLETE" and build["freeze"] == FREEZE and
          Path(build["graph_path"]) == GRAPH and not build["failed_window_count"], "Incomplete graph")
    hashes = {p.name: sha(p) for p in GRAPH.iterdir() if p.suffix in (".json", ".graphml")}
    check(digest(json.dumps(hashes, sort_keys=True).encode()) ==
          "a9107547eedaf2d7d6bc5d0b7151764631fee213556077d900aa43a81241389e", "Graph changed")
    check(sha(BUILD) == "71d97b5acde53ce1c5b0b0fc147e39cf29b0a999752fceab1e70ac77acc46f5d",
          "Construction ledger changed")
    prompts = []
    for stage, names in TEMPLATES.items():
        for name in names:
            value = digest(get_prompts()[name].encode())
            check(value == pre["templates"][name], "Prompt drift")
            prompts.append(dict(role=name, stage=stage, official_template_path="tgrag/configs/prompts.yaml",
                                official_commit=commit, template_sha256=value,
                                native_response_type=method["response_type"] if name == "local_rag_response" else None,
                                expanded_system_and_user_messages_reference="request_ledger.jsonl: template -> body.messages",
                                allowed_adapter_diff="No template edits. See official_commit_and_patch.diff."))
    config = dict(dataset="Temporal583", method="TG-RAG", freeze=FREEZE, method_config=method,
                  query_param=params, common=common, source_sha256=files, input_sha256=lock["hashes"],
                  graph_sha256=hashes, build=build, embedding_device=device, embedding_batch_size=1,
                  online_concurrency=1, automatic_retries=ONLINE_RETRIES, hash_seed=0, entity_types=pre["entity_types"],
                  handoff_automatic_retries=handoff_retries, continue_after_failed_question=True,
                  retry_policy="User override per online request. Preserve all attempts. Skip exhausted questions.",
                  scope="Restricted global union of 305 articles, no per-query reference routing",
                  notes=["Financial entity types retained; non-finance coverage may be limited.",
                         "Local delivers original chunks only. Native ranking is pre-quota PPR top 50.",
                         "No extra short-answer instruction. Native prompt lengths and context vary.",
                         "Historical build retries=10, separate costs. Online planning 32768, answer 65536."],
                  proxy_basis="o200k_base JSON + 32; evidence=native context string; request=full HTTP body")
    return cfg, config, prompts, lock["expected"]


def patch_bytes(commit, files):
    data = [f"Official commit {commit}\n".encode(), subprocess.check_output(
        GIT + ["diff", "--no-ext-diff", "--binary", commit, "--", "tgrag", "query_graph.py",
               "build_graph.py", "requirements.txt", "temporal583", "tgqa", "qa_temporal583.ps1"], cwd=ROOT)]
    tracked = set(subprocess.check_output(GIT + ["ls-files"], cwd=ROOT, text=True, encoding="utf-8").splitlines())
    for name in sorted(set(files) - tracked):
        result = subprocess.run(GIT + ["diff", "--no-index", "--", "/dev/null", name],
                                cwd=ROOT, stdout=subprocess.PIPE)
        check(result.returncode in (0, 1), "Cannot produce patch: "+name)
        data.append(result.stdout)
    return b"".join(data)


class Progress:
    def __init__(self, folder, start):
        self.path = folder / (folder.name + "_progress.log")
        self.start, self.reused, self.ok, self.failed, self.seconds = start, 0, 0, 0, 0.
        self.stop = threading.Event()
        self.lock = threading.RLock()
        self.stage = "初始化"

    def log(self, message):
        with self.lock:
            n = self.ok+self.failed
            count = n+self.reused
            eta = duration(self.seconds/n*(583-count)) if n else "估算中"
            elapsed = time.monotonic()-self.start
            line = (f"{datetime.now():%Y-%m-%d %H:%M:%S} | {self.stage} | {message} | "
                    f"{count}/583 ({100*count/583:.2f}%) | 复用 {self.reused} | "
                    f"本次成功 {self.ok} 失败 {self.failed} | 已用 {duration(elapsed)} | 预计剩余 {eta}")
            with self.path.open("a", encoding="utf-8") as f:
                f.write(line+"\n")
            print(line, flush=True)

    def heartbeat(self):
        while not self.stop.wait(30):
            self.log("运行中")


async def query(folder, progress, cfg, config, expected, items):
    progress.stage = "加载模型与图"
    progress.log(str(folder))
    common = cfg["common"]
    url, key = resolve(common, "online")
    docs, chunks, _ = load_corpus(expected)
    embed, _ = local_bge(common["model_roles"]["embedding"], config["embedding_device"])
    transport = httpx.AsyncHTTPTransport(retries=0, trust_env=False)
    async with httpx.AsyncClient(transport=transport, trust_env=False, timeout=600) as client:
        api = Online(common, client, folder / "requests", url, key, log=progress.log)
        graph = create_graph(cfg, GRAPH, embed, api.call)
        await verify_storage(graph, docs, chunks)
        counts = config["build"]["graph_counts"]
        check(len(graph.relations_vdb._embeddings) == counts["relation_vectors"] and
              len(await graph.get_temporal_hierarchy()) == counts["time_nodes"] and
              len(graph.chunk_entity_relation_graph._graph) == counts["entities"], "Reload mismatch")
        progress.stage = "检索与回答"
        progress.log(f"开始 | 每个请求最多重试 {ONLINE_RETRIES} 次，失败记录后继续")
        for item in items:
            qid = item["query_id"]
            path = folder / "records" / (qid+".json")
            if path.exists():
                record = read(path)
                check(record["raw"]["question"] == item["question"], "Question changed")
                progress.reused += 1
                continue
            row = await api.ask(graph, config["method_config"], item, chunks)
            atomic(path, row)
            ok = row["raw"]["status"] == "SUCCESS"
            progress.ok += int(ok)
            progress.failed += int(not ok)
            progress.seconds += row["elapsed"]
            progress.log(f"样本 {qid} | {row['raw']['status']} {row['answer']['status']} | "
                         f"重试 {row['raw']['retry_count']} 次 | 单条耗时 {row['elapsed']:.2f} 秒")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--live", action="store_true")
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    args = parser.parse_args()
    start = time.monotonic()
    cfg, config, prompts, expected = prepare(args.device)
    items = questions()
    if not args.live:
        print(f"Offline configuration verified. Retries per request: {ONLINE_RETRIES}. "
              "Continue on failure. No API calls.")
        return
    check(os.getenv("PYTHONHASHSEED") == "0", "Use qa_temporal583.ps1")
    with FileLock(BASE / "qa.lock", timeout=0):
        existing = sorted(RESULTS.glob(PREFIX+"*"))
        folder = existing[-1] if existing else RESULTS / (PREFIX+datetime.now().strftime("%Y%m%d_%H%M%S"))
        if (folder / "predictions_frozen.json").exists():
            print(f"Already frozen. No requests. {folder}")
            return
        if folder.exists() and (any((folder / "requests").glob("*.json")) or
                                any((folder / "records").glob("*.json"))):
            check(config == read(folder / "resolved_config.json"), "Resume requires original code, config and device")
        folder.mkdir(exist_ok=True)
        for name in ("records", "requests"):
            (folder / name).mkdir(exist_ok=True)
        progress = Progress(folder, start)
        progress.log("启动或续跑 "+str(folder))
        thread = threading.Thread(target=progress.heartbeat, daemon=True)
        thread.start()
        state = folder / "run_manifest.json"
        started = read(state)["started"] if state.exists() else time.time()-(time.monotonic()-start)
        try:
            atomic(folder / "resolved_config.json", config)
            atomic(folder / "prompt_manifest.json", prompts)
            atomic(folder / (folder.name+"_samples.json"), items)
            patch = patch_bytes(config["method_config"]["commit"], config["source_sha256"])
            (folder / "official_commit_and_patch.diff").write_bytes(patch)
            atomic(state, dict(status="RUNNING", started=started, labels_read=False))
            construction()
            asyncio.run(query(folder, progress, cfg, config, expected, items))
            progress.stage = "汇总与冻结"
            progress.log("校验请求与逐题文件")
            check(prepare(args.device)[1] == config, "Dependencies changed during QA")
            counts = export(folder, items, started, start, config)
            progress.log(f"PREDICTIONS_FROZEN {dict(counts)} | 总耗时 {time.monotonic()-start:.2f} 秒")
        except BaseException as exc:
            progress.log(f"中断 {type(exc).__name__} | 总耗时 {time.monotonic()-start:.2f} 秒")
            if (folder / "run_manifest.json").exists() and not (folder / "predictions_frozen.json").exists():
                atomic(folder / "run_manifest.json", dict(status="INTERRUPTED", started=started,
                                                         labels_read=False, error=type(exc).__name__))
            raise
        finally:
            progress.stop.set()
            thread.join()


if __name__ == "__main__":
    main()
