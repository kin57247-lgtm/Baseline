"""Rebuild the full ECT-QA graph, replay validated GLM receipts, and use Terra once for recorded 1301 refusals."""
from __future__ import annotations

import asyncio
import hashlib
import json
import threading
import time
from datetime import datetime
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from filelock import FileLock

from adapters.common import CHECK, ROOT, read, rows, save, sha, require
from adapters.settings import prepare
from adapters.transport import Gateway, ROLES, digest, jsonl, resolve_credentials
from adapters.fixed_windows import load_tables
from build_graph import ATTEMPTS, Progress, construct, export_run, duration

OLD = ROOT / "results" / "GraphRAG-L_ECTQA656_full_20261226_005235"
OLD_FAIL = OLD / "GraphRAG-L_ECTQA656_full_20261226_005235_failures.json"
OLD_REQ = OLD / "requests"


def inputs():
    failures = read(OLD_FAIL)["logical_items_skipped_after_ten_attempts"]
    require(len(failures) == 15, "Expected 15 logged provider-refused items")
    targets = {(r["stage"], r["sample_id"]) for r in failures
               if r["stage"] in {"extract_graph", "create_community_report"}}
    require(len(targets) == 15 and sum(s == "extract_graph" for s, _ in targets) == 12,
            "Refusal inventory changed")
    failed_receipts = {}
    for path in OLD_REQ.glob("*.json"):
        record = read(path)
        key = (record.get("stage"), record.get("sample_id"))
        if key in targets and record.get("status") == "HTTP_ERROR" and record.get("http") == 400:
            require("1301" in record.get("receipt_raw", ""), "Not a 1301 refusal")
            failed_receipts[key] = record
    require(set(failed_receipts) == targets, "Missing the original refused prompt")
    return targets, failed_receipts


def run_dir():
    base = ROOT / "results"
    stamp = datetime.now().astimezone().strftime("%Y%m%d_%H%M%S")
    stem = f"GraphRAG-L_ECTQA656_shared_mixed_full_{stamp}"
    path, i = base / stem, 0
    while path.exists():
        i += 1
        path = base / f"{stem}_{i:02d}"
    path.mkdir()
    (path / "records").mkdir()
    return path, path.name


def preload_successes(gateway, binding):
    count = 0
    for path in OLD_REQ.glob("*.json"):
        record = read(path)
        if record.get("status") != "OK" or not record.get("validated"):
            continue
        require(record.get("role") == "build" and record.get("body"), "Bad historical receipt")
        require(record.get("request_sha256") == digest(record["body"]), "Historical request hash mismatch")
        key = digest([True, binding, None, None, record["stage"], record.get("sample_id"),
                      ROLES["build"]["chat_completions_url"], record["body"]])
        gateway.success_cache[key] = dict(record, logical_id=key, source_run=OLD.name)
        count += 1
    require(count >= 3500, f"Too few verified receipts to rebuild economically ({count})")
    return count


async def main():
    targets, refusals = inputs()
    resolve_credentials("online")
    require(read(CHECK / "offline.json")["passed"], "Offline preflight not passed")
    docs, _, samples = load_tables()
    path, prefix = run_dir()
    started_wall, started = time.time(), time.monotonic()
    progress = Progress(path, prefix, started, samples)
    heartbeat = threading.Thread(target=progress.heartbeat, daemon=True)
    heartbeat.start()
    gateway = None
    status, error = "RUNNING", None
    binding = None
    sample_hash = None
    try:
        progress.write(progress.progress_line(f"GPT 补跑启动 | 共享图目录 {path}"))
        sample_path = path / f"{prefix}_samples.json"
        sample_rows = [{"sample_id": w["chunk_id"], "document_id": w["document_id"],
                        "start": w["start"], "end": w["end"],
                        "text_sha256": hashlib.sha256(w["text"].encode()).hexdigest()}
                       for w in rows(ROOT / "input" / "windows.jsonl")]
        save(sample_path, sample_rows)
        sample_hash = sha(sample_path)
        binding = prepare(path, mock=False, build_max_attempts=ATTEMPTS, file_prefix=prefix)
        frozen = read(path / f"{prefix}_resolved_config.json")
        proof = read(CHECK / "offline.json")
        require(frozen["code"] == proof["code"], "Code changed after offline preflight")
        save(path / f"{prefix}_config.json", {
            "run_binding": binding, "resolved_config": frozen,
            "supplement": "single GPT-5.6-Terra compatible-channel call for each saved GLM 1301 refusal",
            "original_run": OLD.name, "target_items": [list(x) for x in sorted(targets)],
            "retry_limit_gpt_supplement": 1,
        })
        gateway = Gateway(path, binding, live=True, on_attempt=progress.attempt,
                          file_prefix=prefix)
        gateway.source_runs = [OLD.name]
        gateway.gpt_fallback_items = targets
        gateway.build_attempt_limit = ATTEMPTS
        gateway.on_sample, gateway.on_send = progress.sample, progress.sending
        reused = preload_successes(gateway, binding)
        progress.write(progress.progress_line(f"已校验可复用 GLM 成功回执 {reused} 条"))
        require(len(refusals) == 15, "Refusal list changed")
        status = await construct(path, progress, gateway, docs)
        progress.set_stage("核验补跑共享图")
        from adapters.search import check_graph
        _, report, _ = check_graph(path)
        unresolved = len(report["windows_without_entities"]) + len(report["communities_without_report"])
        if unresolved or gateway.logical_failures:
            status = "COMPLETED_WITH_SKIPS"
        else:
            status = "COMPLETED"
    except (KeyboardInterrupt, asyncio.CancelledError) as exc:
        error, status = exc, "INTERRUPTED"
    except Exception as exc:
        error, status = exc, "FAILED_PIPELINE"
        progress.write(progress.progress_line(f"补跑异常 {type(exc).__name__}: {str(exc)[:300]}"))
    finally:
        if gateway:
            gateway.client.close()
            export_run(path, prefix, gateway, progress, status, started_wall, binding,
                       sample_hash, error)
            manifest_path = path / "run.json"
            manifest = read(manifest_path)
            gpt = [r for r in gateway.records() if r.get("role") == "online" and r.get("supplement")]
            manifest.update({
                "phase": "build_with_gpt_supplement",
                "mixed_build": True,
                "original_run": OLD.name,
                "supplement_model": ROLES["online"]["model"],
                "supplement_backend_status": ROLES["online"]["identity_status"],
                "gpt_supplement_calls": len(gpt),
                "gpt_supplement_ok": sum(r.get("status") == "OK" and r.get("validated") for r in gpt),
                "gpt_supplement_failed": sum(not (r.get("status") == "OK" and r.get("validated")) for r in gpt),
                "gpt_targets": [dict(stage=s, sample_id=i) for s, i in sorted(targets)],
            })
            save(manifest_path, manifest)
            save(path / f"{prefix}_run_manifest.json", manifest)
            lines = []
            for r in gateway.records():
                lines.append({k: v for k, v in r.items()
                              if k not in ("body", "receipt_raw", "content", "reasoning")})
            jsonl(path / f"{prefix}_request_ledger.jsonl", sorted(lines, key=lambda r:r["start"]))
            if status == "COMPLETED":
                pointer = {
                    "task_id": "ect__GraphRAG-L", "shared_graph_run": path.name,
                    "graph_sha256": read(path / "graph_check.json")["graph"],
                    "status": status, "mixed_build": True, "source_run": OLD.name,
                }
                save(ROOT / "shared_graph.json", pointer)
        else:
            save(path / "run.json", {"task_id": "ect__GraphRAG-L", "run_id": prefix,
                 "status": status, "error": type(error).__name__ if error else None})
        progress.closed.set()
        heartbeat.join(timeout=2)
        progress.stage = "结束"
        progress.native = progress.current = ""
        progress.write(progress.progress_line(
            f"结束状态 {status} | 总耗时 {duration(time.monotonic()-started)}"))
    print(f"共享图目录：{path}")
    if error:
        raise error


if __name__ == "__main__":
    with FileLock(ROOT / "results" / "build.lock", timeout=0):
        asyncio.run(main())
