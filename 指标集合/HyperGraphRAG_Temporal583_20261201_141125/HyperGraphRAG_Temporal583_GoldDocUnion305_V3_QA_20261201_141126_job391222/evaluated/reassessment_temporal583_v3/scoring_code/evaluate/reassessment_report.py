"""Complete protocol report from finished, verified offline evaluation artifacts."""
from __future__ import annotations

from collections import Counter
import csv
from datetime import datetime
import json
from pathlib import Path
from zoneinfo import ZoneInfo


def distribution(values, unit):
    values = sorted(v for v in values if isinstance(v, (int, float)))
    def quantile(q):
        if not values:
            return "NA"
        at = (len(values) - 1) * q
        lo = int(at)
        return values[lo] + (values[min(lo + 1, len(values) - 1)] - values[lo]) * (at - lo)
    return {"observed_questions": len(values), "unit": unit,
            "mean": sum(values) / len(values) if values else "NA",
            "min": min(values) if values else "NA", "max": max(values) if values else "NA",
            "P50": quantile(.5), "P95": quantile(.95),
            "quantile_method": "linear interpolation at (n-1)*q"}


def metric_rows(value, prefix="", denominator="", reason=""):
    """Keep NA reasons and denominator alongside each scalar in the report."""
    if isinstance(value, dict):
        denominator = value.get("valid_denominator", value.get("denominator", denominator))
        reason = value.get("reason", reason)
        for key, item in value.items():
            yield from metric_rows(item, f"{prefix}.{key}" if prefix else key, denominator, reason)
    else:
        yield {"metric": prefix, "value": value, "denominator": denominator, "reason": reason}


def write_report(run_dir, out):
    # Import lazily to avoid a circular import when the scorer snapshots this file.
    from evaluate.reassess_temporal583 import read_jsonl, sha, write_json
    run_dir = Path(run_dir)
    out = Path(out)
    read = lambda name: json.loads((out / name).read_text(encoding="utf-8"))
    manifest = read("reassessment_manifest.json")
    for name, digest in manifest["outputs"].items():
        if sha(out / name) != digest:
            raise ValueError("Evaluation artifact changed before reporting: " + name)
    scores = read("scores_583.json")
    frozen = read_jsonl(out / "predictions_frozen.jsonl")
    retrieval = read("retrieval_delivery_metrics.json")
    if len(frozen) != scores["denominator"] or len({p["question_id"] for p in frozen}) != len(frozen):
        raise ValueError("Report needs the full fixed unique question set")
    n = len(frozen)
    statuses = Counter(p["prediction_status"] for p in frozen)
    status_names = sorted(set(statuses) | {"OK", "UNPARSED", "TRUNCATED", "EMPTY", "MISSING",
                          "MISSING_RECORD", "PROVIDER_ERROR", "DISPATCH_UNKNOWN",
                          "CAPACITY_ERROR", "BUDGET_EXCEEDED"})
    status_table = {name: {"count": statuses[name], "rate": statuses[name] / n}
                    for name in status_names}
    # Only final-stage errors enter Answer failure counts. Earlier navigation
    # errors remain pipeline statuses and in retrieval-intermediate request logs.
    answer_events = [e for p in frozen for e in p.get("requests") or [] if e.get("stage") == "final_answer"]
    provider_inputs = [e.get("usage", {}).get("prompt_tokens", e.get("usage", {}).get("input_tokens"))
                       for e in answer_events if isinstance(e.get("usage"), dict)]
    cap = retrieval["efficiency"]["capacity"]
    capacity_rows = cap["per_question"]
    delivery_rows = retrieval["per_question"]
    extra = {
        "denominator": n, "mutually_exclusive_pipeline_statuses": status_table,
        "timeout_final_answer_questions": scores["counts"]["answer_timeouts"],
        "timeout_policy": "Timeout is a subtype of final Answer error/unknown, not an additional mutually exclusive status",
        "pipeline_unknown_before_answer_questions": sum(
            p["prediction_status"] == "DISPATCH_UNKNOWN" and not any(
                e.get("stage") == "final_answer" for e in p.get("requests") or []) for p in frozen),
        "full_auxiliary_output_contract_pass_rate": {
            "value": "NA", "reason": "Native TH short-answer protocol declares no auxiliary output contract"},
        "delivered_unique_document_count": distribution([
            len(r["delivered_doc_order"]) if isinstance(r.get("delivered_doc_order"), list) else None
            for r in delivery_rows], "documents"),
        "native_unique_document_count": distribution([
            len(r["native_doc_order"]) if isinstance(r.get("native_doc_order"), list) else None
            for r in delivery_rows], "documents"),
        "capacity_measurements": {
            key: distribution([r.get(key) for r in capacity_rows], unit)
            for key, unit in (("returned_K1_edges", "edges"),
                              ("pre_filter_faiss_candidates_across_logged_searches", "FAISS candidate entries"),
                              ("delivered_raw_fragment_count", "fragments"),
                              ("evidence_proxy_tokens", "o200k_base proxy tokens"),
                              ("request_body_proxy_tokens", "o200k_base JSON proxy tokens"))},
        "answer_provider_input_tokens_per_observed_logical_position": distribution(provider_inputs, "provider tokens"),
        "source_document_deduplication": "First occurrence per exact URL/original corpus index; no capacity-drop charge",
        "broad_graph_neighbor_association_coverage": {
            "value": "NA", "reason": "No separately audited ranking of unrendered graph-neighbor document associations"},
        "new_build_model_sends": 0 if (run_dir / "shared_graph_source.json").is_file() else "NA",
        "evaluation_model_api_calls": 0,
    }
    efficiency = retrieval["efficiency"]
    report = {
        "protocol": manifest.get("protocol_text", "thrag_reassessment_protocol_zh.txt"),
        "created_at": datetime.now(ZoneInfo("Asia/Shanghai")).isoformat(),
        "source_run": str(run_dir), "denominator": n,
        "native_raw_scores": {k: v for k, v in read("results_raw.json").items() if k != "per_question"},
        "answer_scores": scores,
        "retrieval_and_literal_evidence": {k: v for k, v in retrieval.items() if k not in {"per_question", "efficiency"}},
        "capacity_and_efficiency": {
            k: ({a: b for a, b in v.items() if a != "per_question"} if k == "capacity" else v)
            for k, v in efficiency.items() if k != "observed_request_record_sha256"},
        "additional_protocol_accounting": extra,
        "scope": {
            "semantic_chain_TCA_sentence_precision_f1": "NA without independent labels; see each metric reason",
            "fees": "Provider-observed only; missing price/cost receipts remain NA",
            "build_cost": "Historical shared build counted separately from newly sent online requests",
            "failed_answers": "Retained in 583 denominator; retrieval metrics use stated valid denominators",
            "full_run_walltime": "protocol_timings.json and run.out; final Slurm walltime is available after job exit",
        },
    }
    timings = run_dir / "protocol_timings.json"
    if timings.is_file():
        report["phase_wall_times_observed_before_report"] = json.loads(timings.read_text())
    plan = run_dir / "experiment_plan.json"
    if plan.is_file():
        report["experiment_plan"] = json.loads(plan.read_text())
    write_json(out / "protocol_report.json", report)
    rows = list(metric_rows(report))
    with (out / "protocol_metrics.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=["metric", "value", "denominator", "reason"])
        writer.writeheader()
        for row in rows:
            writer.writerow({k: json.dumps(v, ensure_ascii=False) if isinstance(v, (dict, list)) else v for k, v in row.items()})
    def cell(value):
        text = json.dumps(value, ensure_ascii=False) if isinstance(value, (dict, list)) else str(value)
        return text.replace("|", r"\|").replace("\n", "<br>")
    lines = ["# TH-RAG Temporal583 全量试验指标报告", "",
             "固定583题；问题与最终答案解析在Gold读取前冻结。数值是原生纯函数评分与可核验日志统计。", "",
             "缺独立标签的语义证据链、TCA、句级Precision/F1及不可观察费用按协议记NA，原因随指标保存。", "",
             "指标路径中 answer_scores 为答案指标，retrieval_and_literal_evidence 为检索与字面证据，",
             "capacity_and_efficiency 为容量/请求/缓存/token/时延/费用，additional_protocol_accounting 为补充计数。", "",
             "| 指标 | 值 | 分母 | 原因/备注 |", "| --- | --- | --- | --- |"]
    lines.extend("| " + " | ".join(cell(row[k]) for k in ("metric", "value", "denominator", "reason")) + " |" for row in rows)
    lines.extend(["", "逐题数据：per_question_scores.csv、predictions_frozen.jsonl、retrieval_delivery_metrics.json。",
                  "解析争议及修复：review_cases.csv。原生分数：results_raw.json。",
                  "评分代码与协议：scoring_code/。完整阶段时长：运行目录 protocol_timings.json。",
                  "本报告与全部评估产物的哈希见 protocol_report_manifest.json。"])
    (out / "protocol_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    files = ["protocol_report.json", "protocol_report.md", "protocol_metrics.csv", "reassessment_manifest.json"]
    write_json(out / "protocol_report_manifest.json", {
        "status": "COMPLETE_PROTOCOL_REPORT", "evaluation_outputs_verified": manifest["outputs"],
        "report_outputs": {name: sha(out / name) for name in files}})
    return report
