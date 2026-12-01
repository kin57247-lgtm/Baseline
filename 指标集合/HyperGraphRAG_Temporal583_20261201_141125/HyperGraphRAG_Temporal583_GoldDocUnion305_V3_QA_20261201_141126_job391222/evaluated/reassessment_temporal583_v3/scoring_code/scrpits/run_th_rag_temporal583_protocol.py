#!/usr/bin/env python3
"""Full fresh Temporal583 answers using the shared graph, then protocol scoring."""
from __future__ import annotations

import argparse
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import sys
import time
from unittest.mock import patch
from zoneinfo import ZoneInfo

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
SHARED = REPO / "output/TH-RAG_Temporal583_shared_graph"
PINNED_MANIFEST = "12bdbfd8e1125c1a8857a87dec37d4bd50c44d5a60f30e2e60d0b9d7f4382a91"


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def preflight_inputs():
    """Read local inputs only; no configuration/client/model initialization."""
    manifest_path = SHARED / "shared_graph_manifest.json"
    expected = os.getenv("TH_RAG_EXPECT_SHARED_MANIFEST_SHA256", PINNED_MANIFEST)
    if sha(manifest_path) != expected:
        raise ValueError("Shared manifest differs from the graph selected for this run")
    manifest = json.loads(manifest_path.read_text())
    if manifest.get("status") != "COMPLETE" or manifest.get("successful_chunks") != 1533:
        raise ValueError("The pinned shared graph must be complete with all 1,533 chunks")
    for name, digest in manifest["files"].items():
        if sha(SHARED / name) != digest:
            raise ValueError("Shared graph/index hash mismatch: " + name)
    queries_path = REPO.parent / "datasets/temporal583/online/queries.jsonl"
    queries = [json.loads(line) for line in queries_path.read_text().splitlines() if line.strip()]
    if len(queries) != 583 or len({q["question_id"] for q in queries}) != 583:
        raise ValueError("Expected all 583 unique online question IDs")
    if any(set(q) != {"question_id", "query"} for q in queries):
        raise ValueError("Online input must not contain Gold fields")
    for name in ("evaluate/reassess_temporal583.py", "evaluate/reassessment_report.py",
                 "evaluate/reassessment_rules_v1.json", "tests/test_reassessment.py",
                 "thrag_reassessment_protocol_zh.txt"):
        if not (REPO / name).is_file():
            raise FileNotFoundError(name)
    return {
        "question_count": 583, "queries_sha256": sha(queries_path),
        "shared_manifest_sha256": expected, "shared_graph_status": manifest["status"],
        "successful_chunks": manifest["successful_chunks"], "total_chunks": manifest["total_chunks"],
        "graph_and_index_rebuilt": False, "answer_cache_from_prior_runs_imported": False,
        "evaluation_protocol_sha256": sha(REPO / "thrag_reassessment_protocol_zh.txt"),
        "parse_rules_sha256": sha(REPO / "evaluate/reassessment_rules_v1.json"),
    }


def execute():
    audit = preflight_inputs()
    if not os.environ.get("SLURM_JOB_ID") or os.getenv("TH_RAG_REUSE_SHARED_GRAPH") != "1":
        raise ValueError("Submit run_th_rag_temporal583_protocol.sbatch")
    from config import get_config
    from evaluate.reassess_temporal583 import freeze, score, write_json
    from evaluate.reassessment_report import write_report
    from pipeline import run_pipeline
    from scrpits.recover_th_rag_temporal583 import import_shared

    config = get_config("temporal583")
    run_dir = config.results_dir.resolve()
    out = run_dir / "evaluated/reassessment_v1"
    if config.get_answer_file().exists() or config.get_pipeline_state_file().exists() or out.exists():
        raise ValueError("Select a fresh run directory for the full new experiment")
    submitted = run_dir / "shared_graph_manifest_at_submission.json"
    if not submitted.is_file() or sha(submitted) != audit["shared_manifest_sha256"]:
        raise ValueError("Submitted shared-graph snapshot is missing or changed")
    started = time.perf_counter()
    phases = []
    plan = {**audit, "run_id": config.run_id, "slurm_job_id": os.environ["SLURM_JOB_ID"],
            "started_at": datetime.now(ZoneInfo("Asia/Shanghai")).isoformat(),
        "phase_order": ["import_shared", "answer_generation_short", "freeze_without_gold",
                            "native_evaluation_f1", "protocol_score", "report"],
            "native_scoring_command": [sys.executable, str(REPO / "pipeline.py"),
                                       "--dataset", "temporal583", "--steps", "evaluation_f1"],
            "native_scoring_invocation": "pipeline.run_pipeline('temporal583', ['evaluation_f1'])",
            "evaluation_only_model_api_calls": 0}
    write_json(run_dir / "experiment_plan.json", plan)

    def phase(name, action):
        print(f"[phase {len(phases)+1}/6] {name}", flush=True)
        begin = time.perf_counter()
        result = action()
        phases.append({"stage": name, "wall_seconds": time.perf_counter() - begin,
                       "includes_waiting": True})
        write_json(run_dir / "protocol_timings.json", {"stages": phases,
                   "driver_elapsed_seconds": time.perf_counter() - started})
        return result

    try:
        phase("import_shared", lambda: import_shared(config, allow_incomplete=False))
        if sha(SHARED / "shared_graph_manifest.json") != audit["shared_manifest_sha256"]:
            raise ValueError("Shared graph changed during import")
        phase("answer_generation_short", lambda: run_pipeline("temporal583", ["answer_generation_short"]))
        # After generation no network is permitted, including during native scoring.
        with patch("socket.socket.connect", side_effect=RuntimeError("Offline evaluation")), \
             patch("socket.create_connection", side_effect=RuntimeError("Offline evaluation")):
            phase("freeze_without_gold", lambda: freeze(
                run_dir, out, REPO.parent, REPO / "evaluate/reassessment_rules_v1.json",
                defer_native_score=True))
            phase("native_evaluation_f1", lambda: run_pipeline("temporal583", ["evaluation_f1"]))
            elapsed = time.perf_counter() - started
            print(f"[online] Driver elapsed before offline score={elapsed:.3f}s", flush=True)
            phase("protocol_score", lambda: score(out))
            phase("report", lambda: write_report(run_dir, out))
        write_json(run_dir / "experiment_status.json", {
            "status": "COMPLETE", "report": str(out / "protocol_report.md"),
            "full_new_online_run": True, "reused_existing_graph": True,
            "evaluation_model_api_calls": 0, "driver_elapsed_seconds": time.perf_counter() - started,
            "completed_at": datetime.now(ZoneInfo("Asia/Shanghai")).isoformat()})
        print(f"Final report: {out / 'protocol_report.md'}", flush=True)
    except BaseException as error:
        write_json(run_dir / "experiment_status.json", {
            "status": "FAILED", "completed_phases": phases,
            "error_type": type(error).__name__, "error": str(error),
            "driver_elapsed_seconds": time.perf_counter() - started})
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true",
                        help="Validate query and shared graph hashes locally; no API, GPU or Gold access")
    args = parser.parse_args()
    if args.check:
        print(json.dumps(preflight_inputs(), ensure_ascii=False, indent=2))
    else:
        execute()


if __name__ == "__main__":
    main()
