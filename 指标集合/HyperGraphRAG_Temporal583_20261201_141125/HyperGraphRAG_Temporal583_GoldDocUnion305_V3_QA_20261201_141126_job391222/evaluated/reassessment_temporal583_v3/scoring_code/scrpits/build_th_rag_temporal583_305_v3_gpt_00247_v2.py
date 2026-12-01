#!/usr/bin/env python3
"""Recover V3 window chunk-00247 with the configured GPT API and publish the complete index."""

import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import sys
from time import monotonic

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

import build_th_rag_temporal583_305_v3 as v3
from config import get_config
from index.edge_embedding import EdgeEmbedderFAISS
from index.graph_construction import parse_triples_response
from index.json_to_gexf import convert_json_to_gexf
from pipeline import expected_outputs
from runtime.client import RuntimeClient, StageError, capacity_check, wire_body
from runtime.network import proxy_url
from runtime.provenance import dependencies, digest, file_hash, write_json

TARGET = "chunk-00247"
SOURCE_RUN = v3.RUN_ID + "_r3"
FINAL_RUN = v3.RUN_ID + "_complete_gpt00247"
FALLBACK_ID = "temporal583-305-v3-gpt-00247-v1"


def target_directory():
    return REPO / "output" / FINAL_RUN


def build_messages(body):
    return v3.extraction_messages(body)


def verify_source_graph(source_store, source_rows, summary, source_summary_path):
    if (summary.get("profile") != v3.PROFILE or summary.get("slurm_job_id") != "390677"
            or summary.get("status") != "INCOMPLETE" or summary.get("successful_chunks") != 380
            or summary.get("missing_chunks") != {TARGET: "PROVIDER_ERROR"}
            or len(source_store) != 381 or len(source_rows) != 381
            or [row["chunk_id"] for row in source_rows] != list(source_store)):
        raise ValueError("Expected the audited 380/381 V3 extraction from job 390677")
    if file_hash(source_summary_path) == "":
        raise ValueError("Missing source build summary")
    for row in source_rows:
        cid = row["chunk_id"]
        if {**row.get("provenance", {}), "content": row["content"]} != source_store[cid]:
            raise ValueError(f"Source window mismatch for {cid}")
        if cid == TARGET:
            if row["status"] != "PROVIDER_ERROR":
                raise ValueError("The pinned target window is not the recorded provider error")
        elif row["status"] != "OK" or not row.get("triples"):
            raise ValueError(f"Another source window is not a successful extraction: {cid}")


def verify_source_sentences(chunk, triples):
    if not triples:
        raise ValueError("GPT returned no triples for the fixed V3 source window")
    for triple in triples:
        value = triple["sentence"]
        sentences = value if isinstance(value, list) else [value]
        if any(not isinstance(sentence, str) or not sentence.strip() or sentence.strip() not in chunk["content"]
               for sentence in sentences):
            raise ValueError("GPT extraction contains a source sentence outside the original window")


def verify_fallback_response(client, chunk, triples):
    event = next(row for row in reversed(client.records) if row["stage"] == "final_answer")
    request_path = Path(event["reference"])
    record = v3.read_json(request_path)
    if record["status"] != "OK" or record.get("finish_reason") != "stop":
        raise ValueError("GPT extraction did not return a normally completed response")
    verify_source_sentences(chunk, triples)
    return {
        "method": "single_window_gpt_fallback",
        "fallback_id": FALLBACK_ID,
        "model": client.config.chat_model,
        "api_environment_role": "ONLINE",
        "request_stage": "final_answer",
        "request_reference": str(request_path),
        "request_sha256": file_hash(request_path),
        "dependency_sha256": digest(client.dependencies),
        "source_window_id": chunk["window_id"],
        "source_window_sha256": v3.sha_text(chunk["content"]),
        "source_sentence_validation": "PASS",
        "reason": "The required GLM BUILD endpoint rejected this fixed window with HTTP 400 code 1301 after ten attempts.",
    }


def construct(config, store, rows, gpt_row):
    output = config.results_dir
    graph_json = config.get_graph_json_file()
    kv_path = config.get_kv_store_file()
    write_json(kv_path, store)
    write_json(graph_json, rows)
    if len(rows) != 381 or len({row["chunk_id"] for row in rows}) != 381:
        raise ValueError("The merged graph does not contain exactly 381 unique V3 windows")
    if any(row["status"] != "OK" for row in rows):
        raise ValueError("Cannot publish a complete V3 graph with failed windows")

    build_summary = {
        "status": "EXTRACTED", "profile": v3.PROFILE, "successful_chunks": 381,
        "total_chunks": 381, "missing_chunks": {},
        "chunk_status_counts": {"OK": 381},
        "historical_flash_cache_windows": 31,
        "prior_v3_successes_reused": 349,
        "new_glm_requests": 721,
        "glm_requests_by_job": {"390669": 350, "390670": 335, "390677": 36},
        "new_gpt_requests": 1,
        "new_build_model_requests_total": 722,
        "gpt_fallback_windows": [TARGET],
        "slurm_job_id": os.environ["SLURM_JOB_ID"],
        "gpt_fallback": gpt_row["recovery"],
    }
    write_json(output / "build_summary.json", build_summary)
    config.mark_step_completed("graph_construction", chunks=381, corpus_profile=v3.PROFILE)

    gexf = config.get_graph_gexf_file()
    convert_json_to_gexf(str(graph_json), str(gexf))
    config.mark_step_completed("json_to_gexf", output_file=str(gexf))

    embedder = EdgeEmbedderFAISS(
        str(gexf), str(graph_json), config.embed_model, None,
        str(config.get_edge_index_file()), str(config.get_edge_payload_file()),
    )
    index_started = monotonic()
    embedder.build_index(batch_size=config.batch_size)
    config.mark_step_completed("edge_embedding", index_file=str(config.get_edge_index_file()),
                               payload_file=str(config.get_edge_payload_file()))
    scope_receipt, index_info = v3.validate_saved_graph(config, embedder)
    write_json(output / "indexed_source_windows.jsonl.receipt.json", scope_receipt)
    build_summary.update(status="COMPLETE", index=index_info, index_wall_seconds=monotonic() - index_started)
    write_json(output / "build_summary.json", build_summary)

    artifacts = [path for step in ("graph_construction", "json_to_gexf", "edge_embedding")
                 for path in expected_outputs(config)[step]]
    artifacts.extend(output / name for name in (
        "build_source_windows.jsonl", "build_scope_receipt.json",
        "indexed_source_windows.jsonl", "indexed_source_windows.jsonl.receipt.json",
        "build_summary.json", "gpt_00247_fallback.json", "source_graph_manifest.json",
    ))
    manifest = {
        **build_summary,
        "shared_directory": str(output),
        "dependencies": v3.build_dependencies(config),
        "scope_manifest_sha256": file_hash(v3.SCOPE),
        "prepared_inputs": v3.read_json(v3.PREPARED),
        "source_build_run": SOURCE_RUN,
        "source_build_summary_sha256": file_hash(v3.REPO / "output" / SOURCE_RUN / "build_summary.json"),
        "files": {path.relative_to(output).as_posix(): file_hash(path) for path in artifacts},
    }
    write_json(output / "shared_graph_manifest.json", manifest)
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Verify the 380-window source checkpoint without model calls")
    args = parser.parse_args()
    if not os.environ.get("TH_RAG_OUTPUT_ROOT"):
        os.environ["TH_RAG_OUTPUT_ROOT"] = str(REPO / "output")
    if not os.environ.get("TH_RAG_RUN_ID"):
        os.environ["TH_RAG_RUN_ID"] = FINAL_RUN
    os.environ.setdefault("TH_RAG_MAX_WORKERS", "1")
    os.environ.setdefault("TH_RAG_EMBEDDING_DEVICE", "cuda")
    os.environ.setdefault("TH_RAG_EMBEDDING_BATCH_SIZE", "16")

    if args.check:
        config = v3.V3Config("temporal583")
        store = v3.load_windows()
        source = REPO / "output" / SOURCE_RUN
        rows = v3.read_json(source / "index/temporal583_graph.json")
        summary_path = source / "build_summary.json"
        verify_source_graph(store, rows, v3.read_json(summary_path), summary_path)
        receipt = v3.verify_scope(store, config.results_dir / "build_source_windows.jsonl")
        print(json.dumps({"profile": v3.PROFILE, "target": TARGET, "successful_source_windows": 380,
                          "scope_receipt": receipt}, ensure_ascii=False, indent=2), flush=True)
        return

    if not os.environ.get("SLURM_JOB_ID") or proxy_url() is None:
        parser.error("Submit via run_th_rag_temporal583_305_v3_gpt_00247.sbatch")
    print(f"V3 GPT fallback build script SHA256: {file_hash(Path(__file__))}", flush=True)

    config = v3.V3Config("temporal583")
    output = config.results_dir
    output.mkdir(parents=True, exist_ok=True)
    with (output / ".build.lock").open("a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        store = v3.load_windows()
        source = REPO / "output" / SOURCE_RUN
        source_summary_path = source / "build_summary.json"
        source_rows = v3.read_json(source / "index/temporal583_graph.json")
        verify_source_graph(store, source_rows, v3.read_json(source_summary_path), source_summary_path)
        v3.verify_scope(store, output / "build_source_windows.jsonl")
        v3.write_json(output / "build_scope_receipt.json", v3.verify_scope(
            store, output / "build_source_windows.jsonl",
        ))

        rows = [dict(row) for row in source_rows]
        row_by_id = {row["chunk_id"]: row for row in rows}
        chunk = store[TARGET]
        if row_by_id[TARGET]["status"] != "PROVIDER_ERROR":
            raise ValueError("The only unresolved V3 window is not chunk-00247")
        if not config.online_api_key or not config.online_url:
            raise ValueError("Configured ONLINE/GPT credentials are required")
        if config.online_max_output_tokens < 65536 or not config.online_capacity_source:
            raise ValueError("ONLINE capacity settings must allow the configured 65,536 output tokens")

        messages = build_messages(chunk["content"])
        body = wire_body(config, "final_answer", messages)
        capacity_check(config, "final_answer", body, evidence=messages)
        fallback_path = output / "gpt_00247_fallback.json"
        if fallback_path.is_file():
            record = v3.read_json(fallback_path)
            request_path = Path(record["request_reference"])
            if file_hash(request_path) != record["request_sha256"]:
                raise ValueError("Recorded GPT fallback response has changed")
            receipt = v3.read_json(request_path)
            if (receipt.get("stage") != "final_answer" or receipt.get("status") != "OK"
                    or receipt.get("finish_reason") != "stop" or receipt.get("endpoint") != config.online_url
                    or receipt.get("request") != body
                    or digest(v3.read_json(Path(receipt["dependency_reference"]))) != receipt["dependency_hash"]):
                raise ValueError("Saved GPT request is not the exact successful extraction call")
            triples = parse_triples_response(receipt["content"])
            verify_source_sentences(chunk, triples)
        else:
            client = RuntimeClient(config, online=True)
            write_json(output / "gpt_00247_v3_dependencies.json", client.dependencies)
            started = monotonic()
            with client.http:
                response = client.complete("final_answer", messages, object_id=FALLBACK_ID, evidence=messages)
            try:
                triples = parse_triples_response(response)
            except (ValueError, TypeError) as exc:
                client.reject_parse("final_answer", FALLBACK_ID, str(exc))
                raise
            record = verify_fallback_response(client, chunk, triples)
            record.update(elapsed_seconds=monotonic() - started, triple_count=len(triples))
            write_json(fallback_path, record)
        row_by_id[TARGET] = {
            "chunk_id": TARGET, "content": chunk["content"],
            "provenance": {key: value for key, value in chunk.items() if key != "content"},
            "dependency_hash": record["dependency_sha256"], "triples": triples, "status": "OK",
            "request_reference": [],
            "recovery": record,
        }
        prior = next(row for row in source_rows if row["chunk_id"] == TARGET)
        row_by_id[TARGET]["request_reference"] = [*prior["request_reference"], record["request_reference"]]
        rows = [row_by_id[row["chunk_id"]] for row in source_rows]
        v3.write_json(output / "source_graph_manifest.json", {
            "source_run": SOURCE_RUN,
            "source_build_summary": json.loads(source_summary_path.read_text()),
            "source_graph_sha256": file_hash(source / "index/temporal583_graph.json"),
            "source_kv_store_sha256": file_hash(source / "index/temporal583_kv_store.json"),
        })
        manifest = construct(config, store, rows, row_by_id[TARGET])
        print(json.dumps({"status": manifest["status"], "successful_chunks": manifest["successful_chunks"],
                          "total_chunks": manifest["total_chunks"], "missing_chunks": manifest["missing_chunks"],
                          "index": manifest["index"], "shared_graph_manifest": str(output / "shared_graph_manifest.json")},
                         ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
