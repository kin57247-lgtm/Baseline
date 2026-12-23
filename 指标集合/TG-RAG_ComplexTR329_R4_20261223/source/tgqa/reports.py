"""R4 handoff files. Export prior construction only once, outside online costs."""
import json
import math
import sqlite3
import statistics
import time
from collections import Counter
from contextlib import closing

from temporal583.materials import ROOT, RUN, check, read, sha
from .online import ONLINE_RETRIES, atomic, receipt_fields

FREEZE = "45123b6353a77354"
BASE = RUN / FREEZE
BUILD = BASE / "build/requests.sqlite3"
RESULTS = ROOT / "results"
STEM = "TG-RAG_Temporal583_full_20261220_134008"
MANIFEST = RESULTS / STEM / (STEM + "_resume_manifest.json")
GRAPH = RESULTS / "TG-RAG_Temporal583_full_20261219_214216/graph"
HANDOFF = ROOT.parent / "Temporal583_ComplexTR329_基线补实验交接_20261207"
ONLINE_FILES = dict(raw="raw_predictions.jsonl", answer="final_answers_with_spans.jsonl",
                    native="native_ranking.jsonl", delivered="delivered_evidence.jsonl",
                    capacity="capacity_drops.jsonl")


def lines(path, rows):
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
    tmp.replace(path)


def latency(xs):
    xs = sorted(x for x in xs if x is not None)
    return dict(n=len(xs), mean=statistics.mean(xs), p50=statistics.median(xs),
                p95=xs[math.ceil(.95*len(xs))-1]) if xs else dict(n=0, mean=None, p50=None, p95=None)


def summarize(rows):
    def count_tokens(*path):
        values = []
        for row in rows:
            obj = row.get("usage")
            for key in path:
                obj = obj.get(key) if isinstance(obj, dict) else None
            if isinstance(obj, int):
                values.append(obj)
        return dict(known_sum=sum(values) if values else None, unknown=len(rows)-len(values))

    n = len(rows)
    states = Counter(r["state"] for r in rows)
    return dict(requests=n, states=states, rates={s: v/n for s, v in states.items()},
                retries=sum(r.get("retry_number", 0) > 0 for r in rows),
                backoff_seconds=sum(r.get("backoff_seconds", 0) for r in rows),
                http_2xx=sum(200 <= (r.get("http_status") or 0) < 300 for r in rows),
                actual_models=Counter(r.get("actual_model") or "UNKNOWN" for r in rows),
                requested_models=Counter(r["body"]["model"] for r in rows),
                input_tokens=count_tokens("prompt_tokens"), output_tokens=count_tokens("completion_tokens"),
                reasoning_in_output=count_tokens("completion_tokens_details", "reasoning_tokens"),
                seconds=latency(r.get("elapsed") for r in rows),
                queue_seconds=latency(r.get("queue_seconds") for r in rows),
                charge="NA", charge_reason="No verified billing data")


def breakdown(rows):
    return dict(total=summarize(rows), by_template={
        t: summarize([r for r in rows if r["template"] == t])
        for t in sorted({r["template"] for r in rows})})


def construction():
    with closing(sqlite3.connect(BUILD.as_uri() + "?mode=ro", uri=True)) as db:
        db.row_factory = sqlite3.Row
        check(tuple(db.execute("SELECT freeze,mock FROM binding").fetchone()) == (FREEZE, 0),
              "Unrelated build ledger")
        rows = []
        for record in db.execute("SELECT * FROM attempts ORDER BY id"):
            row = dict(record)
            meta = json.loads(row.pop("request"))
            row.update(meta, attempt_id=row["id"], **receipt_fields(row))
            rows.append(row)
    runs = {r["run"] for r in rows}
    metrics = [read(p) for p in RESULTS.glob("TG-RAG_Temporal583_full_*/*_metrics.json")]
    times = {m["run_id"]: dict(elapsed_seconds=m["elapsed_seconds"],
                               peak=m["details"]["ledger"]["peak_this_run"])
             for m in metrics if m.get("run_id") in runs}
    check(set(times) == runs and read(MANIFEST)["run_id"] in runs, "Build accounting mismatch")
    return rows, dict(**breakdown(rows), runs=times, automatic_retries=10,
                      config_exception="User requested 10 build retries. Online retries accounted separately.",
                      reused_graph=True, graph_path=str(GRAPH), included_in_online_cost=False,
                      elapsed_seconds=sum(t["elapsed_seconds"] for t in times.values()))


def export(folder, items, started, session_start, config):
    records = [read(folder / "records" / f"{q['query_id']}.json") for q in items]
    check([r["query_id"] for r in records] == [q["query_id"] for q in items], "Question drift")
    for field, name in ONLINE_FILES.items():
        lines(folder / name, (r[field] for r in records))
    calls = [read(p) for p in (folder / "requests").glob("*.json")]
    order = [i for r in records for i in r["raw"]["request_ids"]]
    by_id = {c["id"]: c for c in calls}
    check(len(calls) == len(order) == len(by_id) and set(order) == by_id.keys(),
          "Missing or orphaned receipts")
    calls = [by_id[i] for i in order]
    prior, cost = construction()
    lines(folder / "request_ledger.jsonl", [*prior, *calls])
    atomic(folder / "construction_cost.json", cost)
    failures = [dict(query_id=r["query_id"], status=r["answer"]["status"],
                     reason=r["raw"].get("failure_reason") or r["answer"]["rule"],
                     stage=r["raw"].get("failure_stage"), retry_count=r["raw"].get("retry_count", 0),
                     requests=r["raw"]["request_ids"]) for r in records if r["answer"]["status"] != "PARSED"]
    lines(folder / "failures.jsonl", failures)
    counts = Counter(r["answer"]["status"] for r in records)
    report = dict(**breakdown(calls), status_counts=counts, automatic_retries=ONLINE_RETRIES,
                  retried_questions=sum(bool(r["raw"].get("retry_count")) for r in records),
                  failed_questions=sum(r["raw"]["status"] != "SUCCESS" for r in records),
                  status_rates={k: v/len(records) for k, v in counts.items()},
                  parse_rules=Counter(r["answer"]["rule"] for r in records),
                  graph_retrieval_seconds=latency(r["graph_retrieval_seconds"] for r in records),
                  per_question_seconds=latency(r["elapsed"] for r in records),
                  evidence_proxy=latency(r["capacity"]["evidence_proxy_tokens"] for r in records),
                  answer_request_proxy=latency(r["capacity"]["request_proxy_tokens"] for r in records),
                  actual_online_peak=int(bool(calls)), includes_construction=False,
                  wall_seconds_including_interruptions=time.time()-started,
                  final_session_seconds=time.monotonic()-session_start)
    atomic(folder / "provider_usage_and_latency.json", report)
    names = [*ONLINE_FILES.values(), "request_ledger.jsonl", "construction_cost.json",
             "provider_usage_and_latency.json", "failures.jsonl", "official_commit_and_patch.diff",
             "resolved_config.json", "prompt_manifest.json"]
    manifest = dict(dataset="Temporal583", method="TG-RAG", status="PREDICTIONS_FROZEN",
                    labels_read=False, questions=len(records), statuses=counts,
                    freeze=FREEZE, parser_sha256=config["source_sha256"]["tgqa/parser.py"],
                    sha256={name: sha(folder / name) for name in names}, frozen_at=time.time())
    atomic(folder / "predictions_frozen.json", manifest)
    atomic(folder / "run_manifest.json", manifest)
    return counts
