#!/usr/bin/env python3
"""Offline V3 scoring: verify frozen parsing first, then and only then open Gold."""
import argparse
from collections import Counter
import csv
import json
from pathlib import Path

import numpy as np

from graphrag_temporal.common import ROOT, V3_ROOT, now, sha256, write_json
from qa_support.answer_protocol import VERSION, extract_answer
from qa_support.metrics import aggregate, document_metrics, literal_metrics
from qa_support.scoring_reference import compute_metrics, normalize
from run_formal_qa import METHODS, RUN, verify_run


def metrics(answer, gold, status):
    if status != "OK" or not isinstance(answer, str):
        return dict(EM=0, token_precision=0, token_recall=0, token_F1=0, contains_gold_accuracy=0)
    em, f1, p, r = compute_metrics(answer, gold)
    return dict(EM=em, token_precision=p, token_recall=r, token_F1=f1,
                contains_gold_accuracy=int(normalize(gold) in normalize(answer)))


def percentile(values):
    values = [value for value in values if isinstance(value, (int, float))]
    return {"denominator": len(values), "P50_seconds": float(np.percentile(values, 50)) if values else None,
            "P95_seconds": float(np.percentile(values, 95)) if values else None, "quantile_method": "numpy linear"}


def score(method):
    manifest, queries = verify_run()
    output = RUN / method
    frozen = json.loads((output / "parse_manifest.json").read_text())
    if frozen["Gold_read_before_freeze"] or frozen["predictions_sha256"] != sha256(output / "predictions_frozen.jsonl"):
        raise RuntimeError("Prediction parsing was not frozen before scoring")
    if frozen["parser_sha256"] != sha256(Path(__file__).parent / "qa_support/answer_protocol.py"):
        raise RuntimeError("Answer parser changed after freezing")
    rows = [json.loads(line) for line in (output / "predictions_frozen.jsonl").read_text().splitlines()]
    if len(rows) != 583 or [row["question_id"] for row in rows] != [q["question_id"] for q in queries]:
        raise RuntimeError("Frozen predictions do not retain all 583 original IDs")
    for row, query in zip(rows, queries, strict=True):
        if row["query"] != query["query"] or row["parse_rule"] != VERSION:
            raise RuntimeError("Prediction query/protocol identity mismatch")
        for ref in row["call_records"]:
            if sha256(Path(ref["path"])) != ref["sha256"]:
                raise RuntimeError("An original model call record changed after freezing")
        if row["raw_response_ref"] and row["raw_sha256"]:
            if sha256(Path(row["raw_response_ref"])) != row["raw_sha256"]:
                raise RuntimeError("Original raw model response changed")
        parsed = extract_answer(row["raw_content"], row["question_protocol"], row["finish_reason"])
        if row.get("execution_status", "OK") == "OK" and not row.get("pipeline_error"):
            if row["final_answer"] != parsed["final_answer"] or row["prediction_status"] != parsed["prediction_status"]:
                raise RuntimeError("Frozen deterministic answer parse cannot be reproduced")
    write_json(output / "pre_gold_verification.json", {"status": "PASS", "verified_at": now(),
        "predictions_sha256": frozen["predictions_sha256"], "parser_version": VERSION, "Gold_opened": False})
    # Gold first enters this process after the verification and receipt above.
    gold_path = ROOT / "datasets/temporal583/evaluation/gold.jsonl"
    dataset = json.loads((ROOT / "datasets/temporal583/manifest.json").read_text())
    if sha256(gold_path) != dataset["generated_files"]["evaluation/gold.jsonl"]["sha256"]:
        raise RuntimeError("Official evaluation-only Gold fingerprint changed")
    gold_rows = [json.loads(line) for line in gold_path.read_text().splitlines() if line.strip()]
    gold = {row["question_id"]: row for row in gold_rows}
    if set(gold) != {row["question_id"] for row in rows} or len(gold) != 583:
        raise RuntimeError("Evaluation-only Gold IDs differ from the frozen predictions")
    write_json(output / "gold_open_receipt.json", {"opened_at": now(), "after_frozen_parse": True,
        "Gold_sha256": sha256(gold_path), "parse_manifest_sha256": sha256(output / "parse_manifest.json")})
    documents = {row["corpus_index"]: row for row in [json.loads(line) for line in
                  (ROOT / "datasets/temporal583/v3/corpus_305.jsonl").read_text().splitlines()]}
    by_url = {row["url"]: index for index, row in documents.items()}
    per, raw = [], []
    for row in rows:
        reference = gold[row["question_id"]]
        if reference["query"] != row["query"]:
            raise RuntimeError("Gold question text differs")
        answer = metrics(row["final_answer"], reference["answer"], row["prediction_status"])
        raw.append(metrics(row["raw_content"], reference["answer"], "OK" if row["raw_content"] else "MISSING"))
        facts = reference.get("evidence_list") or []
        gold_docs = {by_url[f["url"]] for f in facts if f.get("url") in by_url}
        labels_valid = bool(facts) and len([f for f in facts if f.get("url") not in by_url]) == 0
        sources = row["delivered_sources"] if row["raw_source_delivery_verified"] else None
        # Only source spans actually delivered to the final answer count here;
        # Global's map/reduce text is derived and intentionally has no raw spans.
        if sources is not None:
            for source in sources:
                doc = documents[source["corpus_index"]]
                import hashlib
                text = doc["body"][source["char_start"]:source["char_end"]]
                if hashlib.sha256(text.encode()).hexdigest() != source["body_sha256"]:
                    raise RuntimeError("Delivered source span hash does not match original article")
        literal = literal_metrics(sources, facts, documents)
        native = document_metrics(row["native_document_order"], gold_docs) if labels_valid else None
        delivered = document_metrics(row["delivered_document_order"], gold_docs) if labels_valid else None
        per.append({"question_id": row["question_id"], "prediction_status": row["prediction_status"],
            "final_answer": row["final_answer"], "gold": reference["answer"], **answer,
            "native": native, "delivered": delivered, **literal,
            "recovered_format": row["recovered_format"], "parse_reason": row["parse_reason"],
            "delivered_document_count": len(row["delivered_document_order"]) if row["delivered_document_order"] is not None else None})
    keys = ["EM", "token_precision", "token_recall", "token_F1", "contains_gold_accuracy"]
    states = Counter(row["prediction_status"] for row in rows)
    summary = {"method": method, "run_id": RUN.name, "corpus_profile": manifest["profile"], "scored_at": now(),
        "denominator": 583, "metrics": {key: sum(item[key] for item in per)/583 for key in keys},
        "EM_correct": sum(item["EM"] for item in per), "status_counts": dict(states),
        "original_response_content_count": sum(bool(row["raw_content"]) for row in rows),
        "parsed_count": states["OK"], "unparsed_count": states["UNPARSED"],
        "main_answer_format_pass_rate": states["OK"]/583,
        "recovered_format_count": sum(row["recovered_format"] for row in rows),
        "original_format_pass_count": sum(row["raw_format_accepted"] for row in rows),
        "refusal_count": sum(row["refusal"] for row in rows), "refusal_rate_583": sum(row["refusal"] for row in rows)/583,
        "all_abstention_count": sum(row["all_abstention"] for row in rows),
        "provider_or_unknown_question_failure_rate": (states["PROVIDER_ERROR"]+states["DISPATCH_UNKNOWN"])/583,
        "scored_field": "frozen final_answer only for status OK; all failed/unparsed positions contribute zero",
        "parse_rule": VERSION, "judge": False, "semantic_chain_and_temporal_constraint_metrics": None,
        "NA_reason": "No independent proposition/temporal labels; no inferred semantic scoring"}
    retrieval = {"method": method, "denominator": 583, "K_unit": "unique original document",
        "Native": {}, "Delivered": {}, "literal": {},
        "native_definition": rows[0].get("native_document_order_definition", rows[0].get("native_document_order_reason")),
        "delivered_definition": rows[0].get("delivered_document_order_definition"),
        "Global_associations_are_broad_derived_provenance_not_raw_retrieval": method == "GraphRAG-G",
        "literal_precision": None, "literal_F1": None, "semantic_evidence_chain_accuracy": None,
        "temporal_constraint_accuracy": None, "NA_reason": "No independent sentence relevance or semantic/temporal labels"}
    for phase, name in [("Native", "native"), ("Delivered", "delivered")]:
        for key in [f"{m}@{k}" for k in [5, 10, 20] for m in ["P", "R", "nDCG", "AllDoc"]]+["P_full", "R_full", "F1_full", "AllDoc_delivered"]:
            retrieval[phase][key] = aggregate([item[name].get(key) if item[name] is not None else None for item in per])
    for key in ["strict_literal_fact_recall", "AllLiteralFact_delivered", "whitespace_normalized_fact_recall_appendix", "AllWhitespaceNormalizedFact_appendix"]:
        retrieval["literal"][key] = aggregate([item[key] for item in per])
    attempts = [json.loads(p.read_text()) for p in (output / "runtime/attempts").glob("*/attempt-*/calls/*/record.json")]
    from graphrag_temporal.llm import make_body, check_capacity, CallError
    attempts_paths = list((output / "runtime/attempts").glob("*/attempt-*/calls/*/record.json"))
    by_hash = {}
    payload_audits = []
    for path in attempts_paths:
        call = json.loads(path.read_text())
        body = json.loads((path.parent / "request.json").read_text())
        if body != make_body(call["role"], body["messages"], "response_format" in body):
            raise RuntimeError("Actual ONLINE payload fields differ from the frozen role rules")
        if sha256(path.parent / "request.json") != call["request_sha256"]:
            raise RuntimeError("Actual request bytes changed")
        if call.get("response_sha256") and sha256(path.parent / "response.txt") != call["response_sha256"]:
            raise RuntimeError("Actual response bytes changed")
        capacity = call["capacity"]
        try:
            recomputed = check_capacity(call["role"], body, {"CONTEXT_TOKENS": capacity["provider_context_tokens"],
                "MAX_OUTPUT_TOKENS": capacity["provider_output_limit"], "CAPACITY_SOURCE": capacity["capacity_source"]}, call["context"].get("evidence"))
        except CallError as exc:
            if call["status"] != exc.status:
                raise
            recomputed = exc.record
        if recomputed != capacity:
            raise RuntimeError("Actual request/evidence token counters changed")
        by_hash.setdefault(call["request_hash"], []).append(call)
        payload_audits.append({"record": str(path), "request_fields_and_capacity_verified": True, "status": call["status"]})
    for values in by_hash.values():
        values.sort(key=lambda item: item["dispatched_at"] if item.get("dispatched_at") else item["created_at"])
        if len(values) > 6 or any(item["status"] == "OK" for item in values[:-1]):
            raise RuntimeError("A request exceeded five retries or resent a successful exact request")
    write_json(output / "request_payload_audit.json", {"status": "PASS", "audited_at": now(), "requests": payload_audits})
    roles = {}
    for call in attempts:
        role = roles.setdefault(call["role"], {"physical_sends": 0, "successful": 0, "failed": 0,
            "prompt_tokens": 0, "completion_tokens": 0, "reasoning_tokens_subset": 0, "unknown_usage_requests": 0})
        role["physical_sends"] += call.get("dispatch_count", 0)
        role["successful" if call["status"] == "OK" else "failed"] += 1
        usage = call.get("usage") or {}
        role["unknown_usage_requests"] += not bool(usage)
        for key in ["prompt_tokens", "completion_tokens"]:
            role[key] += usage.get(key, 0) or 0
        role["reasoning_tokens_subset"] += (usage.get("completion_tokens_details") or {}).get("reasoning_tokens", 0) or 0
    from finalize_shared_build import observed_peak
    physical = [call for call in attempts if call.get("dispatch_count")]
    efficiency = {"roles": roles, "physical_sends": sum(c.get("dispatch_count", 0) for c in attempts),
        "actual_peak_dispatch_concurrency": observed_peak(physical), "explicit_retries_maximum": 5,
        "automatic_http_transport_retries": 0, "request_latency": percentile([call.get("latency_seconds") for call in physical]),
        "question_wall_latency_including_queue_backoff_and_native_retrieval": percentile([row["latency"]["question_wall_seconds"] for row in rows]),
        "reasoning_tokens_are_completion_subset": True, "fee": None, "fee_reason": "No verified tariff",
        "shared_build_counted_once": str(V3_ROOT / "provenance/shared_build_cost.json")}
    events = (output / "runtime/events.jsonl").read_text().splitlines()
    reuse_count = sum(json.loads(line)["kind"] == "cache_reuse" for line in events)
    efficiency.update(successful_cache_reuses=reuse_count, logical_call_events=len(physical)+reuse_count,
        cache_hit_rate=reuse_count/(len(physical)+reuse_count) if physical or reuse_count else None)
    capacities = [row["capacity_accounting"] for row in rows if row["capacity_accounting"]]
    retrieval["capacity"] = {"final_evidence_proxy_limit": 65536, "final_request_proxy_limit": 81920,
        "counting": "tiktoken0.14.0/o200k_base sorted JSON default separators +32",
        "questions_with_final_capacity_log": len(capacities), "capacity_failed_questions": states["CAPACITY_ERROR"],
        "request_proxy_tokens": [value["request_proxy_tokens"] for value in capacities],
        "evidence_proxy_tokens": [value["evidence_proxy_tokens"] for value in capacities],
        "native_selection_and_drop_records": str(output / "runtime/events.jsonl")}
    selection = [item for row in rows for item in row.get("native_selection_records", [])]
    retrieval["capacity"].update(native_candidate_objects=len(selection),
        native_undelivered_objects=sum(not item["delivered"] for item in selection),
        native_undelivered_object_rate=sum(not item["delivered"] for item in selection)/len(selection) if selection else None,
        native_undelivered_proxy_tokens_sum=sum(item["original_proxy_tokens"]-item["retained_proxy_tokens"] for item in selection),
        selection_reason="Native candidate/category quotas and selection; not all omissions are provider capacity failures",
        global_reduce_drops=[{"question_id": row["question_id"], "selection": event} for row in rows
            for event in row.get("native_context_events", []) if event["kind"] == "global_reduce_selection"])
    retrieval["efficiency"] = efficiency
    write_json(output / "scores_583.json", summary)
    write_json(output / "retrieval_delivery_metrics.json", retrieval)
    write_json(output / "per_question_metrics.json", per)
    write_json(output / "results_raw.json", {"scope": "Native raw-response diagnostic, full583 denominator",
        "denominator": 583, "metrics": {key: sum(item[key] for item in raw)/583 for key in keys}})
    fields = ["question_id", "prediction_status", "final_answer", "gold", *keys, "parse_reason", "recovered_format",
        "delivered_document_count", "strict_literal_fact_recall", "AllLiteralFact_delivered"]
    with (output / "per_question_scores.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(per)
    write_json(output / "review_and_disputes.json", {"manual_relabels_applied": 0,
        "items": [{"question_id": row["question_id"], "status": row["prediction_status"],
                   "parse_reason": row["parse_reason"], "recovered_format": row["recovered_format"]}
                   for row in rows if row["prediction_status"] != "OK" or row["recovered_format"] or row["question_protocol"]["kind"] == "compound"]})
    artifact_names = ["scores_583.json", "per_question_scores.csv", "per_question_metrics.json", "retrieval_delivery_metrics.json",
                      "results_raw.json", "predictions_frozen.jsonl", "parse_manifest.json", "review_and_disputes.json"]
    write_json(output / "score_manifest.json", {"status": "COMPLETE", "scored_at": now(), "denominator": 583,
        "method": method, "artifacts": {name: sha256(output / name) for name in artifact_names},
        "Gold_read_after_parse_freeze": True, "official_reference_commit": "6543fc2a8f5aadecd3032352d7d31dcd5791ec73"})
    write_json(output / "QA_STATUS.json", {"status": "QA_AND_SCORING_COMPLETE", "completed_at": now(),
        "questions": 583, "parsed_answers": states["OK"], "states": dict(states), "scores": str(output / "scores_583.json")})
    print(json.dumps(summary, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--method", choices=METHODS, required=True)
    parser.add_argument("--if-ready", action="store_true")
    args = parser.parse_args()
    if args.if_ready and not (RUN / args.method / "parse_manifest.json").exists():
        print("Scoring waits until all583 question checkpoints and frozen parsing are present.", flush=True)
    else:
        score(args.method)
