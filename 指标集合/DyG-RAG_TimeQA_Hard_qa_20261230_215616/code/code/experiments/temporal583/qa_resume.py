"""Read-only checkpoint validation and local replay for interrupted Temporal583 QA."""

import hashlib
import json
import os
import random
import shutil
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def inspect_run(run, queries, info, config, query_hash, parser_version):
    def path(suffix):
        return run / f"{run.name}_{suffix}"

    def read(suffix):
        return json.loads(path(suffix).read_text(encoding="utf8"))

    def rows(name):
        with path(name + ".jsonl").open("rb") as stream:
            for line in stream:
                if not line.endswith(b"\n"):
                    raise ValueError(f"Incomplete line in {name}, refusing to append")
                yield json.loads(line)

    if any(path(f"{name}.json").exists() for name in
           ("predictions_frozen", "parser_freeze", "run_manifest", "scores")):
        raise ValueError("This run is frozen or finished. Refusing to append.")
    meta = read("resolved_config.json")
    if (meta["run_name"] != run.name or meta["experiment_config"] != config
            or meta["labels_read"] is not False or meta["query_input_sha256"] != query_hash
            or meta["graph_info"] != info or meta["python_hash_seed"] != os.environ.get("PYTHONHASHSEED")
            or info["build_status"].get("operation") != "relationships_only"):
        raise ValueError("Run/config/input/index/seed mismatch")
    prompt = read("prompt_manifest.json")
    if (digest(Path(__file__).resolve().parents[2] / "graphrag/prompt.py") != prompt["prompt_source_sha256"]
            or prompt["parse_rule_version"] != parser_version):
        raise ValueError("Prompt or parser version mismatch")
    order = [str(q["query_id"]) for q in queries]
    predictions = list(rows("raw_predictions"))
    done = [p["query_id"] for p in predictions]
    if done != order[:len(done)]:
        raise ValueError("Saved predictions are not an exact ordered prefix")
    failed = []
    for p, q in zip(predictions, queries):
        qid = p["query_id"]
        record = json.loads((run / "records" / f"{run.name}_record_{qid}.json").read_text(encoding="utf8"))
        if (p["status"] not in {"FAILED", "PARSED", "UNPARSED", "REFUSAL"}
                or p["question_id"] != q["question_id"] or p["question"] != q["question"]
                or any(p[k] != record[k] for k in ("query_id", "question", "status"))
                or p["parse_rule_version"] != parser_version):
            raise ValueError(f"Checkpoint mismatch for {qid}")
        if p["status"] == "FAILED":
            failed.append(qid)
        elif any(record[k] != p[k] for k in ("raw_response", "final_answer", "start", "end")):
            raise ValueError(f"Response mismatch for {qid}")
    if [row["query_id"] for row in rows("failures")] != failed:
        raise ValueError("Failure ledger mismatch")
    successful = [qid for qid in done if qid not in failed]
    walks = []
    for name in ("native_ranking", "delivered_evidence", "capacity_drops", "expanded_prompts"):
        seen = []
        for item in rows(name):
            seen.append(item["query_id"])
            if name == "native_ranking":
                walks.append(([x["id"] for x in item["native_seed_ranking"] if x.get("id")],
                              item["graph_traversal_event_ids"]))
        if seen != successful:
            raise ValueError(f"Inconsistent query IDs in {name}")
    pending_id = order[len(done)] if len(done) < len(order) else None
    known = set(done)
    receipts = set()
    pending = None
    for call in rows("request_ledger"):
        rid = call["client_request_id"]
        if rid in receipts or call["model"] != config["models"]["online_llm"]["model"]:
            raise ValueError("Duplicate request ID or unexpected model")
        receipts.add(rid)
        if call["query_id"] in known:
            continue
        if (not pending_id or pending is not None or call["query_id"] != pending_id
                or call["online_subrole"] != "query_keywords" or call["status"] != "success"
                or not call.get("visible_content") or len(call["messages"]) != 1
                or queries[len(done)]["question"] not in call["messages"][0]["content"]):
            raise ValueError("Unmatched request receipt. Refusing to repeat a potentially paid request.")
        pending = call
    summary = {"run_dir": str(run), "completed": len(done), "failed": len(failed),
               "remaining": len(order)-len(done), "next_query_id": pending_id,
               "planning_receipt_reused_on_resume": bool(pending), "prior_requests": len(receipts)}
    return summary, walks, pending


async def restore_walk_state(rag, walks):
    # Restore the random stream consumed by the original calls without invoking an LLM.
    random.seed(rag.random_seed)
    for seeds, expected in walks:
        actual = await rag._random_walk_graph_traversal(
            rag.event_dynamic_graph, seeds, rag.walk_depth, rag.walk_nodes, rag.walk_n)
        if set(actual) != set(expected):
            raise RuntimeError("Prior graph traversal could not be reproduced, no API calls issued")


def resume_callback(pending, online):
    async def complete(prompt, *args, **kwargs):
        nonlocal pending
        if pending is None:
            return await online(prompt, *args, **kwargs)
        if (pending["messages"] != [{"role": "user", "content": prompt}]
                or not kwargs.get("response_format")
                or kwargs["response_format"] != pending["parameters"].get("response_format")):
            raise RuntimeError("Cannot match interrupted planning prompt to its receipt")
        replay, pending = pending, None
        return replay["visible_content"]
    return complete


@contextmanager
def exclusive_resume(run):
    # The OS releases this lock on exit, including Ctrl+C and process termination.
    import msvcrt
    with (run / ".resume.lock").open("a+b") as lock:
        lock.seek(0)
        try:
            msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        except OSError as exc:
            raise RuntimeError("Another resume is already running") from exc
        yield


def snapshot(run, summary):
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    backup = run.parent / "qa_resume_backups" / f"{run.name}_{stamp}"
    shutil.copytree(run, backup, ignore=shutil.ignore_patterns(".resume.lock"))
    print(f"Checkpoint backup: {backup}", flush=True)
    return {**summary, "backup": str(backup), "resumed_at": datetime.now().astimezone().isoformat(),
            "prior_ledger_sha256": digest(backup / f"{run.name}_request_ledger.jsonl"),
            "prior_predictions_sha256": digest(backup / f"{run.name}_raw_predictions.jsonl")}
