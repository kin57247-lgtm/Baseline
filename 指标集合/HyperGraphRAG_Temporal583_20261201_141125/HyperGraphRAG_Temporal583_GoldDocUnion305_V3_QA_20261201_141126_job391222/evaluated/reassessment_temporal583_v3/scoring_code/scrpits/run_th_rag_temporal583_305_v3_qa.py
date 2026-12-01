#!/usr/bin/env python3
"""Run fresh V3 TH-RAG answers and offline scoring against the verified 305-document graph."""
from __future__ import annotations

import argparse
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import subprocess
import shutil
import sys
import tempfile
import time
from types import SimpleNamespace
from unittest.mock import patch
from zoneinfo import ZoneInfo

REPO = Path(__file__).resolve().parents[1]
WORKSPACE = REPO.parent
sys.path.insert(0, str(REPO))

PROFILE = "Temporal583-GoldDocUnion305-v3"
SHARED = REPO / "output/TH-RAG_Temporal583_GoldDocUnion305_v3_shared_graph_source_mapped"
REQUIRED_ARTIFACTS = (
    "index/temporal583_graph.json", "index/temporal583_kv_store.json",
    "index/temporal583_graph.gexf", "index/temporal583_edge_index.faiss",
    "index/temporal583_edge_payloads.npy",
    "build_source_windows.jsonl", "indexed_source_windows.jsonl",
    "build_scope_receipt.json", "indexed_source_windows.jsonl.receipt.json",
    "build_summary.json", "gpt_00247_fallback.json", "source_graph_manifest.json",
)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def read_jsonl(path):
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]


def verify_predictions(path, queries):
    predictions=read_json(path)
    if not isinstance(predictions,list) or len(predictions)!=583:
        raise ValueError("V3 answer generation must preserve all 583 prediction positions")
    by_id={row.get("question_id"):row for row in predictions}
    if len(by_id)!=583 or set(by_id)!={row["question_id"] for row in queries}:
        raise ValueError("Prediction IDs do not match the V3 Temporal583 query set")
    for query in queries:
        row=by_id[query["question_id"]]
        if row.get("query")!=query["query"]:
            raise ValueError(f"Prediction query mismatch for question {query['question_id']}")
        if not isinstance(row.get("prediction_status"),str):
            raise ValueError(f"Missing prediction status for question {query['question_id']}")
        if row["prediction_status"]=="OK" and not isinstance(row.get("final_answer"),str):
            raise ValueError(f"Successful prediction has no final answer for question {query['question_id']}")
        for reference in row.get("request_reference") or []:
            if not Path(reference).is_file():
                raise ValueError(f"Missing raw request/response receipt for question {query['question_id']}")
    print("V3 prediction contract: 583 unique IDs and query texts verified.",flush=True)


def preflight_inputs():
    from scrpits import build_th_rag_temporal583_305_v3 as v3
    from runtime.api_environment import read_api_environment
    from runtime.client import capacity_check, wire_body

    manifest_path = SHARED / "shared_graph_manifest.json"
    manifest = read_json(manifest_path)
    if (manifest.get("status") != "COMPLETE" or manifest.get("profile") != PROFILE
            or manifest.get("successful_chunks") != 381 or manifest.get("total_chunks") != 381
            or manifest.get("missing_chunks")):
        raise ValueError("The selected V3 graph must be COMPLETE with 381 successful windows")
    if set(manifest["files"]) != set(REQUIRED_ARTIFACTS):
        raise ValueError("V3 shared graph manifest does not declare the exact required artifacts")
    for name, expected in manifest["files"].items():
        path = SHARED / name
        if not path.is_file() or sha(path) != expected:
            raise ValueError(f"V3 shared graph artifact hash mismatch: {name}")

    manifest_scope = read_json(v3.SCOPE)
    docs_path = WORKSPACE / "datasets/temporal583/v3/corpus_305.jsonl"
    queries_path = WORKSPACE / "datasets/temporal583/v3/questions_583.jsonl"
    docs, queries = read_jsonl(docs_path), read_jsonl(queries_path)
    if (len(docs) != 305 or len({row["corpus_index"] for row in docs}) != 305
            or len(queries) != 583 or [row["question_id"] for row in queries] != manifest_scope["question_ids"]
            or any(set(row) != {"question_id", "query"} for row in queries)):
        raise ValueError("V3 documents or Gold-blind query inputs do not match the frozen scope")
    prepared = read_json(v3.PREPARED)
    if (prepared["profile"] != PROFILE or prepared["sha256"]["corpus_305.jsonl"] != sha(docs_path)
            or prepared["sha256"]["questions_583.jsonl"] != sha(queries_path)):
        raise ValueError("Prepared V3 inputs differ from their receipt")
    with tempfile.TemporaryDirectory(prefix="thrag-v3-input-check-") as temp:
        generated=Path(temp)
        subprocess.run([
            sys.executable,str(v3.GUARD),"prepare",
            "--corpus",str(WORKSPACE/"datasets/temporal583/raw/corpus.json"),
            "--questions",str(WORKSPACE/"datasets/temporal583/raw/MultiHopRAG.json"),
            "--out",str(generated),
        ],check=True,capture_output=True,text=True)
        for name in ("corpus_305.jsonl","windows_381.jsonl","questions_583.jsonl"):
            if sha(generated/name)!=prepared["sha256"][name]:
                raise ValueError(f"Prepared V3 source differs from official pinned files: {name}")
    input_receipt = json.loads(subprocess_check_scope(v3, SHARED / "build_source_windows.jsonl"))
    index_receipt = json.loads(subprocess_check_scope(v3, SHARED / "indexed_source_windows.jsonl"))
    if input_receipt != index_receipt or input_receipt["status"] != "PASS":
        raise ValueError("V3 build and indexed source windows do not match")

    summary = read_json(SHARED / "build_summary.json")
    fallback = read_json(SHARED / "gpt_00247_fallback.json")
    if (summary["gpt_fallback_windows"] != ["chunk-00247"]
            or fallback["model"] != "gpt-5.6-terra"
            or fallback["source_sentence_validation"] != "PASS"):
        raise ValueError("V3 graph fallback provenance is missing or invalid")
    api = read_api_environment()
    if not api["TH_RAG_ONLINE_URL"] or not api["TH_RAG_ONLINE_API_KEY"]:
        raise ValueError("ONLINE URL and key are required in api.env")
    capacity_config = SimpleNamespace(
        chat_model="gpt-5.6-terra", online_context_tokens=int(api["TH_RAG_ONLINE_CONTEXT_TOKENS"] or 0),
        online_max_output_tokens=int(api["TH_RAG_ONLINE_MAX_OUTPUT_TOKENS"] or 0),
        online_capacity_source=api["TH_RAG_ONLINE_CAPACITY_SOURCE"],
        max_context_length=65536, request_proxy_limit=81920,
    )
    answer_body = wire_body(capacity_config, "final_answer", [{"role": "user", "content": "Configuration check"}])
    capacity_check(capacity_config, "final_answer", answer_body, evidence="")

    return {
        "profile": PROFILE, "manifest_sha256": sha(manifest_path),
        "scope_manifest_sha256": sha(v3.SCOPE), "prepared_input_receipt": prepared,
        "documents": len(docs), "windows": 381, "questions": len(queries),
        "question_ids_sha256": sha(queries_path),
        "successful_chunks": 381, "shared_graph_status": "COMPLETE",
        "build_scope_receipt": input_receipt, "index_scope_receipt": index_receipt,
        "graph_and_index_rebuilt_for_qa": False, "answer_cache_from_prior_runs_imported": False,
        "build_model_mix": {"glm-5.3-flash": 721, "gpt-5.6-terra": 1,
                            "reused_historical_flash_windows": 31},
        "scoring_rules_sha256": sha(REPO/"evaluate/reassessment_rules_temporal583_v3.json"),
        "scoring_reference_sha256": sha(WORKSPACE/"最新要求/scoring_rules_zh.txt"),
        "online_capacity_check": "PASS_LOCAL_CONFIGURATION_ONLY",
    }


def subprocess_check_scope(v3, actual):
    import subprocess
    return subprocess.check_output([sys.executable, v3.GUARD, "verify-index",
                                    "--actual", str(actual)], text=True)


def import_verified_shared_graph(config, manifest):
    from scrpits.recover_th_rag_temporal583 import GRAPH_STEPS
    from pipeline import expected_outputs
    from runtime.provenance import write_json

    targets = {path.relative_to(config.results_dir).as_posix(): path
               for step in GRAPH_STEPS for path in expected_outputs(config)[step]}
    for name, expected in manifest["files"].items():
        if not name.startswith("index/"):
            continue
        if name not in targets:
            raise ValueError(f"Unexpected V3 graph artifact: {name}")
        source = SHARED / name
        if sha(source) != expected:
            raise ValueError(f"V3 graph changed before import: {name}")
        shutil.copyfile(source, targets[name])

    v3_manifest = {
        **manifest,
        "shared_directory": str(SHARED),
        "source_directories": [
            str(SHARED),
            str(REPO / "output/TH-RAG_Temporal583_GoldDocUnion305_v3_shared_graph_r3"),
            str(REPO / "output/TH-RAG_Temporal583_GoldDocUnion305_v3_shared_graph_r2"),
            str(REPO / "output/TH-RAG_Temporal583_GoldDocUnion305_v3_shared_graph"),
            str(REPO / "output/TH-RAG_Temporal583_20261121_125616_job382194"),
        ],
    }
    write_json(config.results_dir / "shared_graph_source.json", v3_manifest)
    for step in GRAPH_STEPS:
        config.mark_step_completed(step, shared_graph=str(SHARED), graph_status="COMPLETE",
                                   corpus_profile=PROFILE)
    print(f"Imported verified V3 graph and index: {SHARED}", flush=True)


def execute():
    audit = preflight_inputs()
    if not os.environ.get("SLURM_JOB_ID") or os.getenv("TH_RAG_CORPUS_PROFILE") != PROFILE:
        raise ValueError("Submit run_th_rag_temporal583_305_v3_qa.sbatch")

    from config import get_config
    from evaluate.reassess_temporal583 import freeze, score, write_json
    from evaluate.reassessment_report import write_report
    from pipeline import run_pipeline
    from runtime.client import http_metrics, reset_http_metrics
    from scrpits import build_th_rag_temporal583_305_v3 as v3

    config = get_config("temporal583")
    run_dir = config.results_dir.resolve()
    out = run_dir / "evaluated/reassessment_temporal583_v3"
    if config.corpus_profile != PROFILE:
        raise ValueError("The active configuration did not load the V3 corpus profile")
    if config.get_answer_file().exists() or config.get_pipeline_state_file().exists() or out.exists():
        raise ValueError("Select a fresh run directory for V3 QA")
    submitted = run_dir / "shared_graph_manifest_at_submission.json"
    if not submitted.is_file() or sha(submitted) != audit["manifest_sha256"]:
        raise ValueError("The submitted V3 graph manifest snapshot is missing or changed")

    started = time.perf_counter()
    phases = []
    plan = {
        **audit, "run_id": config.run_id, "slurm_job_id": os.environ["SLURM_JOB_ID"],
        "started_at": datetime.now(ZoneInfo("Asia/Shanghai")).isoformat(),
        "phase_order": ["import_v3_graph", "answer_generation_short", "answer_generation_contract",
                        "freeze_without_gold", "native_evaluation_f1", "v3_protocol_score", "report"],
        "answer_model": config.chat_model, "answer_model_role": "ONLINE",
        "question_input": str(config.get_questions_file()),
        "document_input": str(config.get_contexts_file()),
        "protocol_score_api_calls": 0,
    }
    write_json(run_dir / "experiment_plan.json", plan)

    def phase(name, action):
        print(f"[phase {len(phases)+1}/7] {name}", flush=True)
        begin = time.perf_counter()
        result = action()
        phases.append({"stage": name, "wall_seconds": time.perf_counter()-begin, "includes_waiting": True})
        write_json(run_dir / "protocol_timings.json", {
            "stages": phases, "driver_elapsed_seconds": time.perf_counter()-started})
        return result

    try:
        phase("import_v3_graph", lambda: import_verified_shared_graph(config, read_json(submitted)))
        if sha(SHARED / "shared_graph_manifest.json") != audit["manifest_sha256"]:
            raise ValueError("V3 shared graph changed during import")
        reset_http_metrics()
        phase("answer_generation_short", lambda: run_pipeline("temporal583", ["answer_generation_short"]))
        queries=read_jsonl(config.get_questions_file())
        phase("answer_generation_contract", lambda: verify_predictions(
            run_dir/"generated/temporal583_answers_short.json",queries))
        runtime_metrics = http_metrics()
        write_json(run_dir / "api_runtime_metrics.json", runtime_metrics)
        with patch("socket.socket.connect", side_effect=RuntimeError("Offline evaluation")), \
             patch("socket.create_connection", side_effect=RuntimeError("Offline evaluation")):
            phase("freeze_without_gold", lambda: freeze(
                run_dir, out, WORKSPACE, REPO/"evaluate/reassessment_rules_temporal583_v3.json",
                online_questions_path=config.get_questions_file(),
                protocol_text_path=WORKSPACE/"最新要求/scoring_rules_zh.txt",
                defer_native_score=True))
            phase("native_evaluation_f1", lambda: run_pipeline("temporal583", ["evaluation_f1"]))
            phase("v3_protocol_score", lambda: score(
                out,
                gold_path=WORKSPACE / "datasets/temporal583/evaluation/gold.jsonl",
                official_questions=WORKSPACE / "datasets/temporal583/raw/MultiHopRAG.json",
                documents_path=config.get_contexts_file(),
                protocol_text_path=WORKSPACE/"最新要求/scoring_rules_zh.txt"))
            phase("report", lambda: write_report(run_dir, out))
        write_json(run_dir / "experiment_status.json", {
            "status": "COMPLETE", "report": str(out / "protocol_report.md"),
            "profile": PROFILE, "question_count": 583, "full_new_online_run": True,
            "reused_complete_v3_graph": True, "graph_and_index_rebuilt": False,
            "api_runtime_metrics": runtime_metrics, "driver_elapsed_seconds": time.perf_counter()-started,
            "completed_at": datetime.now(ZoneInfo("Asia/Shanghai")).isoformat(),
        })
        print(f"Final V3 report: {out / 'protocol_report.md'}", flush=True)
    except BaseException as error:
        write_json(run_dir / "experiment_status.json", {
            "status": "FAILED", "completed_phases": phases,
            "error_type": type(error).__name__, "error": str(error),
            "driver_elapsed_seconds": time.perf_counter()-started})
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    if args.check:
        print(json.dumps(preflight_inputs(), ensure_ascii=False, indent=2))
    else:
        execute()


if __name__ == "__main__":
    main()
