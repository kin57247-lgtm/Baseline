"""TimeQA receipt accounting, official verification and non-overlapping delivery volumes."""
from collections import Counter
from graphlib import TopologicalSorter
import csv
import io
import argparse
from pathlib import Path
import subprocess
import sys
import time
import zipfile

import complextr_log as log
import timeqa_api as api
import timeqa_job as job
import timeqa_data as data


def verify(path=None):
    data.checked("verify.py", data.FILES["verify.py"])
    cmd = [sys.executable, "-B", "-X", "utf8", str(data.PACKAGE / "verify.py")]
    if path is not None:
        cmd.extend([data.TASK, str(path)])
    proc = subprocess.run(cmd, capture_output=True, encoding="utf8")
    output = (proc.stdout + proc.stderr).strip()
    if job.CURRENT:
        job.event(" | ".join(output.splitlines()))
    else:
        print(output, flush=True)
    if proc.returncode and not (
        path and "INCOMPLETE: keep ledger" in proc.stderr and "ROW CHECK" in proc.stdout
    ):
        raise RuntimeError("TimeQA verification failed")
    return not proc.returncode, output


def results(root, run, questions, rows):
    ordered = [rows[q["query_id"]] for q in questions if q["query_id"] in rows]
    counts = Counter(r["status"] for r in ordered)
    done = len(ordered) == len(questions)
    name = "results.jsonl" if done else "partial_results.jsonl"
    path = root / name
    log.write(path, ordered, lines=True)
    log.write(
        root / "unresolved.jsonl",
        (
            dict(query_id=r["query_id"], status=r["status"], error=r["error"], ledger_ref=r["ledger_ref"])
            for r in ordered
            if r["status"] in ("FAILED", "NO_RECEIPT")
        ),
        lines=True,
    )
    run.update(
        processed=len(ordered),
        remaining=len(questions) - len(ordered),
        statuses=dict(counts),
        phase="partial_qa",
        result_file=name,
        result_sha256=log.checksum(path),
    )
    if done:
        ok, report = verify(path)
        run.update(phase="verified" if ok else "incomplete", verification=report)
        run.setdefault("ended_at", time.time())
    job.event(f"{run['phase']} | {dict(counts)} | {path}")


def accounting(root, run):
    ledger = root / "ledger"
    ledger.mkdir(exist_ok=True)
    # An interruption between archiving a receipt and replacing it can leave the
    # same physical attempt in both places. Count it once, prefer the active copy.
    physical = {}
    for folder in (ledger / "history", ledger):
        for c in log.ledger(folder, {}):
            c["record"] = (folder / c["record"]).relative_to(ledger).as_posix()
            aid = c["attempt_id"]
            if aid in physical and log.checksum(ledger / physical[aid]["record"]) != log.checksum(
                ledger / c["record"]
            ):
                raise ValueError("Conflicting physical attempt " + aid)
            physical[aid] = c
    # Wall clocks can have equal ticks, or move backwards between jobs.
    tips = {c["request_id"]: aid for aid, c in physical.items() if c["record"].startswith("requests/")}
    order = TopologicalSorter()
    for aid, c in sorted(physical.items(), key=lambda pair: pair[1]["queued_at"]):
        prev = c.get("previous_attempt_id") or tips.get(c.get("construction_refusal"))
        order.add(aid, *([prev] if prev else []))
    calls = [physical[aid] for aid in order.static_order()]
    fields = [
        "stage",
        "attempts",
        "sent",
        "this_run_sent",
        "prior_sent",
        "ok",
        "http_errors",
        "unknown",
        "input",
        "output",
        "reasoning",
        "cached",
        "missing_input",
        "missing_output",
        "latency_p50_s",
        "latency_p95_s",
        "unknown_costs",
    ]
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=fields, lineterminator="\n")
    writer.writeheader()
    latest = {}
    for c in calls:
        row = log.read(ledger / c["record"])
        req = row["request"]
        prev = row.get("construction_refusal")
        stage = c["stage"]
        dep = run.get("build_dependency", run["dependency"]) if stage == "build" else run["qa_dependency"]
        rid = c["request_id"]
        if (
            row.get("previous_attempt_id") != latest.get(rid)
            or rid != log.digest([c["item"], stage, c["branch"]])
            or c["fingerprint"] != log.digest([dep, req])
            or req != api.payload("answer" if prev else stage, req["messages"])
        ):
            raise ValueError("Unexpected receipt or payload: " + rid)
        if prev and (
            prev not in latest
            or log.read(ledger / "requests" / (prev + ".json"))["request"]["messages"] != req["messages"]
        ):
            raise ValueError("Incorrect supplement reference")
        previous = row.get("previous_attempt_id") or latest.get(prev)
        if row.get("previous_attempt_id") and physical[previous]["fingerprint"] != row["fingerprint"]:
            raise ValueError("Payload changed across retries")
        latest[rid] = c["attempt_id"]
        c.update(
            request_sha256=log.digest(req),
            previous_request_id=previous,
            logical_request_id=rid,
            request_id=c["attempt_id"],
            reused=c["run_id"] != root.name,
        )
    if latest != tips:
        raise ValueError("Missing or stale active receipt")
    for name, subset in (
        ("request_ledger", calls),
        ("failures", [c for c in calls if c["status"] != "OK"]),
    ):
        log.write(ledger / (name + ".jsonl"), subset, lines=True)
    summaries = {}
    for stage in ("build", "topic", "subtopic", "answer", "online_total"):
        group = [
            c for c in calls if (c["stage"] != "build" if stage == "online_total" else c["stage"] == stage)
        ]
        s = summaries[stage] = log.summary(group)
        tokens = s["tokens"]
        latency = s["latency_s"] or {}
        writer.writerow(
            dict(
                stage=stage,
                attempts=len(group),
                sent=s["requests"],
                this_run_sent=sum("started_at" in c and not c["reused"] for c in group),
                prior_sent=sum("started_at" in c and c["reused"] for c in group),
                ok=s["statuses"]["OK"],
                http_errors=s["statuses"]["HTTP_ERROR"],
                unknown=s["no_receipt"],
                **{k: v["known_sum"] if v["known_sum"] is not None else "null" for k, v in tokens.items()},
                missing_input=tokens["input"]["unknown"],
                missing_output=tokens["output"]["unknown"],
                latency_p50_s=latency.get("p50", "null"),
                latency_p95_s=latency.get("p95", "null"),
                unknown_costs=s["unknown_costs"],
            )
        )
    log.write(root / "usage.csv", buf.getvalue(), text=True)
    log.write(ledger / "cost_by_stage.json", summaries)
    run["requests_by_stage"] = {k: v["requests"] for k, v in summaries.items() if k != "online_total"}
    run["returned_models"] = dict(Counter(c["returned_model"] or "unknown" for c in calls))


def files(root):
    for p in sorted(root.rglob("*")):
        if (
            p.is_file()
            and p.name not in ("checksums.sha256", "progress.json")
            and p.relative_to(root).parts[0] != "records"
            and not (p.parent == root and p.name.startswith(root.name + "_"))
            and p.suffix != ".tmp"
            and (p.suffix != ".lock" or "code" in p.parts)
        ):
            yield p


def finalize(root, run):
    job.event("正在核对回执并导出分阶段用量…")
    accounting(root, run)
    run["updated_at"] = time.time()
    if run.get("sessions"):
        session = run["sessions"][-1]
        session.update(
            phase=run["phase"],
            ended_at=run["updated_at"],
            elapsed_s=round(run["updated_at"] - session["started_at"], 3),
        )
        run["ended_at"] = session["ended_at"]
    log.write(root / "run.json", run)
    log.write(
        root / "checksums.sha256",
        "".join(f"{log.checksum(p)}  {p.relative_to(root).as_posix()}\n" for p in files(root)),
        text=True,
    )


def pack(root, run):
    """The first zip holds the scores input. Extract the second alongside it. No extra corpus copies."""
    out = log.ROOT / "deliverables" / root.name
    out.mkdir(exist_ok=True, parents=True)
    prefix = f"{data.TASK}/{root.name}/"
    hashes = {
        name: h
        for h, name in (
            line.split("  ", 1)
            for line in (root / "checksums.sha256").read_text(encoding="utf8").splitlines()
        )
    }
    small = {
        "run.json",
        "results.jsonl",
        "usage.csv",
        "unresolved.jsonl",
        "failed_windows.jsonl",
        "ledger/cost_by_stage.json",
    }
    active = Path(run["shared_graph"]).parent.name

    def keep(name):
        parts = Path(name).parts
        if any(p.startswith(".") or p.lower().endswith((".env", ".pem", ".key")) for p in parts):
            return False
        if parts[0] == "provenance" and parts[1].startswith("index_"):
            return parts[1] == active and not name.endswith(("_documents.json", "_kv_store.json"))
        return name != "partial_results.jsonl"

    included = {k: v for k, v in hashes.items() if keep(k)}
    manifest = "".join(f"{h}  {name}\n" for name, h in included.items())
    volumes = []
    for part in ("summary", "artifacts"):
        dest = out / (root.name + "_" + part + ".zip")
        tmp = dest.with_suffix(".tmp")
        with zipfile.ZipFile(tmp, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=4) as z:
            if part == "summary":
                z.writestr(prefix + "checksums.sha256", manifest.encode())
            for name, h in included.items():
                if (name in small) != (part == "summary"):
                    continue
                if log.checksum(root / name) != h:
                    raise ValueError("Changed delivery file: " + name)
                z.write(root / name, prefix + name)
        with zipfile.ZipFile(tmp) as z:
            if z.testzip() is not None:
                raise ValueError("Corrupt package")
        tmp.replace(dest)
        volumes.append(dest)
    log.write(out / "SHA256SUMS.txt", "".join(f"{log.checksum(p)}  {p.name}\n" for p in volumes), text=True)
    job.event(f"交付目录 {out} | 解压两卷至同一目录，保留原相对路径。")


def restore_corpus(root):
    """Recreate only the two local caches intentionally omitted from the archives."""
    run = log.read(root / "run.json")
    if run["task_id"] != data.TASK or run["settings"]["manifest_sha256"] != data.MANIFEST_SHA:
        raise ValueError("Wrong input bundle")
    meta = root / run["shared_graph"]
    if (
        not meta.resolve().is_relative_to(root.resolve())
        or log.checksum(meta) != run["graph_manifest_sha256"]
    ):
        raise ValueError("Wrong graph manifest")
    info = log.read(meta)
    for suffix, obj in zip(("documents", "kv_store"), data.load_corpus(), strict=True):
        path = meta.parent / f"TH-RAG_TimeQA-Hard_{suffix}.json"
        if not path.exists():
            log.write(path, obj)
        if log.checksum(path) != info["files"][path.name]:
            raise ValueError("Corpus cache mismatch: " + path.name)
    print("TimeQA corpus caches verified")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Restore omitted TimeQA corpus caches from the official input"
    )
    parser.add_argument("run_directory", type=Path)
    restore_corpus(parser.parse_args().run_directory)
