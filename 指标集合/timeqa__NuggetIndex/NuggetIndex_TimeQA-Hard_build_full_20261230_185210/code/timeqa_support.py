"""TimeQA-Hard run artifacts. No credentials or model traffic."""
import csv
import gzip
import json
from pathlib import Path
import shutil
import build_index as b


def finish(run, report, stage):
    for name in ("run_timeqa_glm_gpt.py", "timeqa.py", "timeqa_support.py", "build_index.py", "qa_temporal583.py"):
        src = Path(__file__).with_name(name)
        shutil.copyfile(src, run/"code"/name)
        report["code_hashes"][name] = b.sha(src.read_bytes())
    report["adapter_sha256"] = b.sha(b.encode(report["code_hashes"]))
    report["index_id"] = report.get("build_run", run.name)
    report["automatic_retries"] = report["max_retries"]
    report["protocol_deviations"] = (["application retries=10 instead of 0"]
                                     if report["max_retries"] else [])
    report["stage"] = stage
    ledger = run/"ledger"
    if stage == "qa":
        ledger /= "online"
        if (run/"results.jsonl").exists():
            with (run/"results.jsonl").open("rb") as src, gzip.open(run/"results.jsonl.gz","wb") as dest:
                shutil.copyfileobj(src, dest)
            shutil.copyfile(run/"results.jsonl.gz",run/f"{run.name}_predictions.jsonl.gz")
    else:
        index = run/f"{run.name}_index.sqlite"
        if index.exists():
            report["index_sha256"] = b.sha(index.read_bytes())
    with (run/"usage.csv").open("w",encoding="utf8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["stage","attempt_id","previous_attempt_id","unit_id","request_hash",
                         "model","status","http_status","latency_ms","prompt_tokens",
                         "completion_tokens","total_tokens","ledger_ref"])
        for file in sorted(ledger.glob("*.json")):
            row = json.loads(file.read_bytes())
            usage = row.get("usage") or {}
            writer.writerow([stage, row["attempt_id"], row["previous_attempt_id"],
                             row.get("source_id",row.get("query_id")), row["request_hash"],
                             row["request"]["body"]["model"], row["status"], row.get("http_status"),
                             row.get("latency_ms"), *(usage.get(k,"null") for k in
                             ("prompt_tokens","completion_tokens","total_tokens")),
                             file.relative_to(run).as_posix()])
    shutil.copyfile(run/"usage.csv", run/f"{run.name}_usage.csv")

def finalize(run, report, stage, p, thread, start):
    """Hash large immutable files while the progress heartbeat still runs."""
    p.stage = "整理用量与校验文件"
    p.emit("保存结果")
    lines = []
    try:
        finish(run, report, stage)
        for f in sorted(run.rglob("*")):
            if f.is_file() and f != p.log:
                lines.append(f"{b.sha(f.read_bytes())}  {f.relative_to(run).as_posix()}\n")
    finally:
        p.stop.set()
        thread.join()
    elapsed = b.time.monotonic() - start
    report.update(ended=b.now(), elapsed_seconds=elapsed)
    metrics = run/f"{run.name}_metrics.json"
    b.save(run/"run.json", report)
    b.save(metrics, report)
    p.stage = "结束"
    p.emit(f"{report['status']} 总耗时 {b.hms(elapsed)} ({elapsed:.2f} 秒)")
    for f in (p.log, metrics, run/"run.json"):
        lines.append(f"{b.sha(f.read_bytes())}  {f.name}\n")
    b.save(run/"checksums.sha256", "".join(lines))
