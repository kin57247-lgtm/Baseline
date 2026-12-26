"""GraphRAG-L ECT-QA. No remote calls unless explicitly started with --run."""
from __future__ import annotations

import argparse
import asyncio
import os
import sys
import threading
import time
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

# Set local cache locations before importing torch or GraphRAG.
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / "cache" / "matplotlib"))
os.environ.setdefault("NUMBA_CACHE_DIR", str(ROOT / "cache" / "numba"))
os.environ.setdefault("CUDA_MODULE_LOADING", "LAZY")
os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")
os.environ.update(PYTHON_DOTENV_DISABLED="1", HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", LITELLM_LOCAL_MODEL_COST_MAP="True")

from filelock import FileLock
from adapters.hooks import native_ids
from adapters.common import CHECK, INPUT, read, rows, save, require, sha  # noqa: E402
from adapters.fixed_windows import load_tables  # noqa: E402
from adapters.settings import config, prepare, register  # noqa: E402
from adapters.transport import Gateway, jsonl, resolve_credentials, digest  # noqa: E402

ATTEMPTS = 10
METHOD = "GraphRAG-L"
DATASET = "ECTQA656"


def duration(seconds: float) -> str:
    seconds = max(0, int(seconds))
    return f"{seconds // 3600:02d}:{(seconds % 3600) // 60:02d}:{seconds % 60:02d}"


def make_run_dir():
    base = ROOT / "results"
    base.mkdir(parents=True, exist_ok=True)
    started = datetime.now().astimezone()
    stamp = started.strftime("%Y%m%d_%H%M%S")
    stem = f"{METHOD}_{DATASET}_full_{stamp}"
    candidate, suffix = base / stem, 0
    while candidate.exists():
        suffix += 1
        candidate = base / f"{stem}_{suffix:02d}"
    candidate.mkdir()
    return candidate, candidate.name, started.timestamp()


class Progress:
    def __init__(self, run_dir: Path, prefix: str, started: float, samples):
        self.run_dir, self.prefix, self.started = run_dir, prefix, started
        self.sample_total = len(samples)
        self.sample_ids = {x["chunk_id"] for x in samples}
        self.done = set()
        self.reused_ids = set()
        self.reused = 0
        self.success = 0
        self.failure = 0
        self.attempts = defaultdict(list)
        self._durations = []
        self.lock = threading.RLock()
        self.stage = "初始化"
        self.native = ""
        self.stage_start = started
        self.counts = Counter()
        self.skips = Counter()
        self.current = ""
        self.closed = threading.Event()
        self.log_path = run_dir / f"{prefix}_progress.log"

    def write(self, message):
        stamp = datetime.now().astimezone().strftime("%Y-%m-%d %H:%M:%S")
        line = f"{stamp} | {message}"
        with self.lock:
            print(line, flush=True)
            with self.log_path.open("a", encoding="utf-8", newline="\n") as f:
                f.write(line + "\n")

    def progress_line(self, detail="", sample_seconds=None):
        elapsed = time.monotonic() - self.started
        handled = self.reused + len(self.done)
        if self.done:
            avg = sum(self._durations) / len(self._durations)
            eta = duration(avg * max(0, self.sample_total - handled))
        else:
            eta = "估算中"
        if handled == self.sample_total:
            eta = "窗口完成，后续阶段估算中"
        if self.native:
            eta = self.native
        pct = 100 * handled / self.sample_total if self.sample_total else 100.0
        suffix = f" | {detail}" if detail else ""
        if sample_seconds is not None:
            suffix += f" | 单条耗时 {sample_seconds:.2f} 秒"
        return (f"{self.stage} | 抽取窗口 {handled}/{self.sample_total} ({pct:.2f}%)"
                f" | 复用 {self.reused} | 本次成功 {self.success} 失败 {self.failure}"
                f" | 已用 {duration(elapsed)} | 预计剩余 {eta}"
                f" | 摘要调用完成 {self.counts['summarize']} 社区报告完成 {self.counts['create_community_report']}"
                f" | 全阶段跳过 {sum(self.skips.values())} {self.current}{suffix}")

    def set_stage(self, name):
        with self.lock:
            self.stage = name
            self.native = self.current = ""
            self.stage_start = time.monotonic()
            self.write(self.progress_line("阶段开始"))

    def attempt(self, record):
        with self.lock:
            name = record["stage"]
            item = record["sample_id"]
            n = record["attempt"]
            ok = record["status"] == "OK" and record.get("validated")
            if name == "extract_graph":
                self.attempts[item].append(dict(attempt=n, status=record["status"],
                    elapsed_s=record.get("elapsed_s"), request_id=record["id"], reason=record.get("reason")))
            else:
                self.counts[name] += int(ok or n == ATTEMPTS)
            if not ok and n == ATTEMPTS:
                self.skips[name] += 1
            self.current = ""
            if name != "extract_graph" or not ok:
                self.write(self.progress_line(
                    f"{name} {item[:85]} 第 {n} 次 {record['status']}" +
                    (" 耗尽，跳过并继续" if not ok and n==ATTEMPTS else ""),
                    record.get("elapsed_s")))

    def sending(self, stage, item, n):
        with self.lock:
            self.current = f"处理中 {stage} {item[:85]} 尝试 {n}/{ATTEMPTS}"

    def sample(self, sample_id, status, elapsed, attempts, failure=None, reused=False):
        with self.lock:
            require(sample_id in self.sample_ids, "Window ID mismatch")
            if sample_id in self.done or sample_id in self.reused_ids:
                return
            if reused and status == "SUCCESS":
                self.reused_ids.add(sample_id)
                self.reused += 1
            else:
                self.done.add(sample_id)
                self._durations.append(elapsed)
                if status == "SUCCESS":
                    self.success += 1
                else:
                    self.failure += 1
            record = {
                "sample_id": sample_id, "status": status, "attempts": attempts,
                "elapsed_seconds": elapsed, "reused": reused,
                "request_attempts": self.attempts[sample_id],
                "failure": failure,
            }
            save(self.run_dir / "records" / f"{self.prefix}_record_{sample_id}.json", record)
            self.write(self.progress_line(
                f"窗口 {sample_id} {('复用成功记录' if reused and status == 'SUCCESS' else '成功' if status == 'SUCCESS' else '失败，跳过并继续')}",
                elapsed))

    def heartbeat(self):
        while not self.closed.wait(30):
            with self.lock:
                self.write(self.progress_line("等待中，30 秒心跳"))


class WorkflowLog:
    def __init__(self, progress: Progress):
        self.tracker = progress

    def pipeline_start(self, names):
        self.tracker.write(self.tracker.progress_line("GraphRAG 流程启动"))

    def pipeline_end(self, results):
        self.tracker.write(self.tracker.progress_line("GraphRAG pipeline 已返回"))

    def workflow_start(self, name, instance):
        self.tracker.set_stage(name)

    def workflow_end(self, name, instance):
        self.tracker.write(self.tracker.progress_line("阶段完成"))

    def progress(self, progress):
        done, total = progress.completed_items, progress.total_items
        if not done or not total or "extract graph" in (progress.description or "").lower():
            return
        p = self.tracker
        with p.lock:
            if done == 1:
                p.stage_start = time.monotonic()
            eta = duration((time.monotonic()-p.stage_start)*(total-done)/(done-1)) if done>1 else "估算中"
            p.native = f"{eta} | 当前子阶段 {progress.description or p.stage} {done}/{total}"
            if done in (1,total) or done % 100 == 0:
                p.write(p.progress_line())


def export_run(run_dir, prefix, gateway, progress, status, started_wall, binding,
               sample_hash, error=None):
    records = (read(file) for file in gateway.dir.glob("*.json"))
    ledger = []
    for r in records:
        ledger.append({"file":str(gateway.record_path(r["id"]).relative_to(run_dir)), **{k: v for k, v in r.items()
                       if k not in ("body", "receipt_raw", "content", "reasoning")}})
    ledger.sort(key=lambda r:r["start"])
    jsonl(run_dir / f"{prefix}_request_ledger.jsonl", ledger)
    failed_attempts = [r for r in ledger if r.get("status") != "OK"]
    save(run_dir / f"{prefix}_failures.json", {
        "api_attempt_failures": failed_attempts,
        "logical_items_skipped_after_ten_attempts": gateway.logical_failures,
        "pipeline_error": None if error is None else {
            "type": type(error).__name__, "message": str(error)[:1000]},
    })
    save(run_dir / f"{prefix}_predictions.json", {
        "kind": "construction_status_per_fixed_window",
        "records": sorted(progress.done | progress.reused_ids),
        "reused": sorted(progress.reused_ids),
        "success_count": progress.success, "failure_count": progress.failure,
        "items": [read(run_dir / "records" / f"{prefix}_record_{sample_id}.json")
                  for sample_id in sorted(progress.done | progress.reused_ids)],
    })
    totals = {}
    for stage in ("extract_graph","summarize","create_community_report"):
        calls = [r for r in ledger if r["stage"]==stage and not r.get("reused")]
        totals[stage] = dict(attempts=len(calls), missing_usage=sum(not r.get("usage") for r in calls),
            **{key:sum((r.get("usage") or {}).get(key) or 0 for r in calls)
               for key in ("prompt_tokens","completion_tokens")})
    save(run_dir/f"{prefix}_usage.json", dict(by_stage=totals, cost=None, reason="No verified tariff"))
    elapsed = time.time() - started_wall
    resolved = read(run_dir/f"{prefix}_resolved_config.json") if gateway.live else read(run_dir/"resolved_config.json")
    manifest = {
        "upstream":resolved["method"], "input_sha256":resolved["sources"],
        "code":resolved["code"],"prompt_hash":resolved["prompt_hash"],
        "actual_build_model":resolved["common"]["model_roles"]["build"],
        "environment":read(CHECK/"environment.json"), "sample_reused":progress.reused,
        "task_id":"ect__GraphRAG-L", "run_id":prefix, "phase":"build",
        "retry_source_runs":gateway.source_runs, "usage":totals,
        "prompt_config_ref":f"{prefix}_resolved_config.json",
        "method": METHOD, "dataset": DATASET, "scope": "full",
        "started_local": datetime.fromtimestamp(started_wall).astimezone().isoformat(),
        "ended_local": datetime.now().astimezone().isoformat(),
        "status": status, "elapsed_seconds": elapsed, "elapsed_hms": duration(elapsed),
        "sample_total": progress.sample_total,
        "sample_processed": len(progress.done) + len(progress.reused_ids),
        "sample_success": progress.success, "sample_failed": progress.failure,
        "run_binding": binding, "samples_sha256": sample_hash,
        "api_attempts": sum(not r.get("reused", False) for r in ledger),
        "reused_successful_api_receipts": sum(bool(r.get("reused", False)) for r in ledger),
        "logical_items_skipped": len(gateway.logical_failures),
        "build_attempt_limit": ATTEMPTS,
        "retry_protocol_change": "User-directed change from handoff zero retries to ten total build attempts per logical item",
        "live_requests": gateway.live, "credentials_in_config": False,
    }
    save(run_dir/f"{prefix}_run_manifest.json",manifest)
    save(run_dir/"run.json",manifest)


def restore(gateway, sample_hash):
    """Reconcile all matching jobs. A reserved attempt is never silently resent."""
    for folder in sorted(gateway.path.parent.glob(f"{METHOD}_{DATASET}_full_*")):
        if folder == gateway.path:
            continue
        config_file = folder/f"{folder.name}_config.json"
        if not config_file.exists() or read(config_file).get("run_binding") != gateway.binding:
            continue
        require(sha(folder/f"{folder.name}_samples.json")==sample_hash,"Prior sample hash mismatch")
        gateway.source_runs.append(folder.name)
        requests = folder/"requests"
        for file in requests.glob("*.intent"):
            receipt = requests/f"{folder.name}_request_{file.stem}.json"
            record = read(receipt if receipt.exists() else file)
            key, n = record["logical_id"], record["attempt"]
            if not receipt.exists():
                record.update(status="NO_RECEIPT",reason="interrupted_intent")
            if record.get("status") == "OK" and record.get("validated"):
                require(record["request_sha256"] == digest(record["body"]),"Receipt body mismatch")
                gateway.success_cache[key] = record
            else:
                if record["status"] == "OK":
                    record.update(status="UNVALIDATED",reason="interrupted_validation")
                gateway.history.setdefault(key,{})[n] = {
                    k:v for k,v in record.items() if k not in ("body","content","receipt_raw","reasoning")}


async def construct(run_dir, progress, gateway, docs):
    from graphrag.api import build_index
    register(gateway)
    cfg = config(run_dir, "build")
    require(cfg.extract_graph.max_gleanings == 0 and not cfg.extract_claims.enabled, "Graph config mismatch")
    with native_ids():
        outputs = await build_index(cfg, callbacks=[WorkflowLog(progress)], input_documents=docs)
    for out in outputs:
        if out.errors:
            raise out.errors[0]
    require([out.workflow for out in outputs] == cfg.workflows[1:], "Incomplete workflow")
    require(progress.done | progress.reused_ids == progress.sample_ids, "Missing extraction outcomes")
    return "COMPLETED_WITH_SKIPS" if gateway.logical_failures else "COMPLETED"


async def main():
    started = time.monotonic()
    run_dir, prefix, wall_start = make_run_dir()
    (run_dir/"records").mkdir()
    progress = Progress(run_dir, prefix, started, rows(INPUT/"windows.jsonl"))
    heartbeat = threading.Thread(target=progress.heartbeat, daemon=True)
    error = gateway = None
    status = "RUNNING"
    heartbeat.start()
    progress.write(progress.progress_line(f"启动 | 结果目录 {run_dir}"))
    try:
        resolve_credentials("build")
        proof = read(CHECK/"offline.json")
        require(proof["passed"], "Offline checks missing")
        docs, _, samples = load_tables()
        samples_path = run_dir/f"{prefix}_samples.json"
        save(samples_path, samples)
        sample_hash = sha(samples_path)
        binding = prepare(run_dir, mock=False, build_max_attempts=ATTEMPTS, file_prefix=prefix)
        frozen = read(run_dir/f"{prefix}_resolved_config.json")
        require(frozen["code"]==proof["code"], "Updated code: run 04_preflight.py again")
        save(run_dir/f"{prefix}_config.json",dict(resolved_config=frozen, run_binding=binding,
             build_max_attempts_per_logical_item=ATTEMPTS, online_calls_in_build=0,
             dataset=dict(documents=len(docs),fixed_windows=len(samples))))
        # Validate local weights and CUDA before sending any chargeable extraction request.
        from adapters.bge_m3 import LocalBGE
        progress.set_stage("本地 BGE-M3 检查")
        encoder = LocalBGE()
        encoder.embed("ECT offline readiness")
        gateway = Gateway(run_dir,binding,live=True,on_attempt=progress.attempt,file_prefix=prefix)
        gateway.encoder = encoder
        gateway.on_sample, gateway.on_send = progress.sample, progress.sending
        gateway.source_runs = []
        restore(gateway, sample_hash)
        progress.write(progress.progress_line(f"已载入历史成功回执 {len(gateway.success_cache)} 条"))
        status = await construct(run_dir, progress, gateway, docs)
        progress.set_stage("核验构图和向量索引")
        from adapters.search import check_graph
        _, report, _ = check_graph(run_dir)
        if report["communities_without_report"] or report["windows_without_entities"]:
            status = "COMPLETED_WITH_SKIPS"
    except (KeyboardInterrupt, asyncio.CancelledError) as exc:
        error, status = exc, "INTERRUPTED"
    except Exception as exc:
        error, status = exc, "FAILED_PIPELINE"
        progress.write(progress.progress_line(f"构图流程异常 {type(exc).__name__}"))
    finally:
        if gateway:
            gateway.client.close()
            export_run(run_dir,prefix,gateway,progress,status,wall_start,binding,sample_hash,error)
        else:
            save(run_dir/"run.json",dict(task_id="ect__GraphRAG-L",run_id=prefix,status=status,
                error=type(error).__name__,elapsed_seconds=time.monotonic()-started))
        progress.closed.set()
        heartbeat.join(timeout=2)
        progress.stage = "结束"
        progress.native = progress.current = ""
        progress.write(progress.progress_line(
            f"结束状态 {status} | 总耗时 {duration(time.monotonic()-started)}"
            f" | 总耗时秒 {time.monotonic()-started:.2f}"))
    if error:
        raise error


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run",action="store_true",help="启动正式 GLM 构图，会消耗 API 额度")
    args = parser.parse_args()
    if not args.run:
        print("仅预览。384 篇文档，697 个窗口，GLM 每项含首次最多 10 次。正式构图请加 --run。")
    else:
        with FileLock(ROOT/"results"/"build.lock",timeout=0):
            asyncio.run(main())
