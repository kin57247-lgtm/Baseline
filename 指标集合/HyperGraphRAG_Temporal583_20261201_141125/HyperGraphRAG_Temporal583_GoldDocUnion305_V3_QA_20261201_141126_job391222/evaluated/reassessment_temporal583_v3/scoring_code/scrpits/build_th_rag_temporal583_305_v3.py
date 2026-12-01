#!/usr/bin/env python3
"""Prepare, build and verify the isolated Temporal583 V3 shared graph."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from threading import Lock
from time import monotonic, sleep

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from config import THRAGConfig
from index.graph_construction import parse_triples_response
from prompt.extract_graph import EXTRACTION_PROMPT
from runtime.client import RuntimeClient, StageError, capacity_check, wire_body
from runtime.data import jsonl
from runtime.network import proxy_url
from runtime.progress import track_progress
from runtime.provenance import dependencies, digest, file_hash, write_json

WORKSPACE = REPO.parent
REQUIREMENTS = WORKSPACE / "最新要求"
GUARD = REQUIREMENTS / "scope_guard.py"
SCOPE = REQUIREMENTS / "scope_manifest.json"
SPEC = REQUIREMENTS / "baseline_config.json"
INPUTS = WORKSPACE / "datasets/temporal583/v3"
WINDOWS = INPUTS / "windows_381.jsonl"
PREPARED = INPUTS / "prepare_receipt.json"
HISTORICAL = REPO / "output/TH-RAG_Temporal583_Protocol_20261125_112118_job385886"
PROFILE = "Temporal583-GoldDocUnion305-v3"
RUN_ID = "TH-RAG_Temporal583_GoldDocUnion305_v3_shared_graph"
RETRY_JOB = "390670"
RETRY_LIMIT = 10


class V3Config(THRAGConfig):
    def get_input_file(self, dataset_name=None):
        return WINDOWS

    def get_public_metadata_file(self):
        return WINDOWS

    def get_qa_file(self, dataset_name=None):
        return INPUTS / "questions_583.jsonl"


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def sha_text(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def run_guard(*args):
    return json.loads(subprocess.check_output([sys.executable, GUARD, *args], text=True))


def prepare():
    raw = INPUTS.parent / "raw"
    receipt = run_guard("prepare", "--corpus", raw / "corpus.json",
                        "--questions", raw / "MultiHopRAG.json", "--out", INPUTS)
    manifest = read_json(SCOPE)
    queries = jsonl(INPUTS / "questions_583.jsonl")
    if [row["question_id"] for row in queries] != manifest["question_ids"] or any(
        row.keys() != {"question_id", "query"} for row in queries
    ):
        raise ValueError("The prepared queries do not match the V3 question manifest")
    receipt["scope_manifest_sha256"] = file_hash(SCOPE)
    write_json(PREPARED, receipt)
    print(json.dumps(receipt, ensure_ascii=False, indent=2), flush=True)


def load_windows():
    receipt = read_json(PREPARED)
    manifest = read_json(SCOPE)
    if (receipt["profile"] != PROFILE or manifest["profile"] != PROFILE
            or (receipt["documents"], receipt["windows"], receipt["questions"]) != (305, 381, 583)
            or file_hash(SCOPE) != receipt["scope_manifest_sha256"]
            or file_hash(WINDOWS) != receipt["sha256"][WINDOWS.name]):
        raise ValueError("The prepared windows or V3 scope changed after preparation")
    docs = {row["corpus_index"]: row for row in manifest["documents"]}
    store = {}
    for row in jsonl(WINDOWS):
        cid = row["chunk_id"]
        doc = docs[row["corpus_index"]]
        if (cid in store or row["document_id"] != doc["document_id"]
                or sha_text(row["url"]) != doc["url_sha256"]
                or sha_text(row["body"]) != row["body_sha256"]
                or len(row["body"]) != row["end"] - row["start"]):
            raise ValueError(f"Invalid source window {cid}")
        public = {key: row[key] for key in ("title", "source", "published_at", "url", "corpus_index")}
        store[cid] = {
            "chunk_id": cid, "window_id": cid, "doc_id": row["document_id"],
            "corpus_index": row["corpus_index"], "url": row["url"], "content": row["body"],
            "char_start": row["start"], "char_end": row["end"],
            "body_sha256": doc["body_sha256"], "window_sha256": row["body_sha256"],
            "span_unit": "unicode_codepoint_half_open", "public_metadata": public,
        }
    return store


def verify_scope(store, export):
    manifest = read_json(SCOPE)
    if list(store) != [row["chunk_id"] for row in manifest["windows"]]:
        raise ValueError("Actual window order or IDs differ from the frozen V3 manifest")
    with export.open("w", encoding="utf-8") as out:
        for cid, chunk in store.items():
            body = chunk["content"]
            row = dict(chunk_id=cid, corpus_index=chunk["corpus_index"], start=chunk["char_start"],
                       end=chunk["char_end"], body=body, body_sha256=sha_text(body))
            out.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
    receipt = run_guard("verify-index", "--actual", export)
    if (receipt["status"], receipt["profile"], receipt["documents"], receipt["windows"]) != ("PASS", PROFILE, 305, 381):
        raise ValueError("The actual input did not pass V3 scope verification")
    print(f"{export.name}: {json.dumps(receipt)}", flush=True)
    return receipt


def extraction_messages(body):
    return [
        {"role": "system", "content": "You extract factual triples from text and return valid JSON."},
        {"role": "user", "content": EXTRACTION_PROMPT.replace("{{document}}", body.strip())},
    ]


def build_dependencies(config):
    value = dependencies(config)
    value["config"].update(corpus_profile=PROFILE, chunking="frozen_original_windows",
                           max_tokens=None, overlap=None, documents=305, windows=381,
                           build_dispatch_interval_seconds=1, rate_limit_cooldown_seconds=20,
                           rate_limit_recovery_job=os.getenv("TH_RAG_V3_RECOVER_429"))
    if os.getenv("TH_RAG_V3_RETRY_JOB"):
        value["config"].update(retry_recovery_job=RETRY_JOB, max_additional_attempts_per_window=RETRY_LIMIT)
    value["files"].update({str(path): file_hash(path) for path in (SCOPE, GUARD, SPEC, Path(__file__))})
    return value


def validate_build_config(config, store):
    spec = read_json(SPEC)
    required = spec["model_roles"]["build"]
    if (config.default_model != required["model"] or config.build_url != required["chat_completions_url"]
            or not config.build_api_key or config.max_retries != 0
            or config.embed_model != "BAAI/bge-m3@" + spec["model_roles"]["embedding"]["revision"]):
        raise ValueError("BUILD model, endpoint, credentials, retry policy or embedding snapshot differs from V3")
    for chunk in store.values():
        capacity_check(config, "build", wire_body(config, "build", extraction_messages(chunk["content"])))


def window_key(chunk):
    return chunk["corpus_index"], chunk["char_start"], chunk["char_end"], sha_text(chunk["content"])


def choose_cache(config, store, current_deps):
    """Audit prior window-local replies separately from the build job."""
    graph = HISTORICAL / "index/temporal583_graph.json"
    old_manifest = read_json(HISTORICAL / "shared_graph_source.json")
    if old_manifest["files"]["index/temporal583_graph.json"] != file_hash(graph):
        raise ValueError("Historical graph differs from its frozen manifest")
    archive_metrics = HISTORICAL / "evaluated/reassessment_v1/retrieval_delivery_metrics.json"
    archived_hashes = read_json(archive_metrics)["efficiency"]["observed_request_record_sha256"]
    old_windows = {window_key({**row["provenance"], "content": row["content"]}): row for row in read_json(graph)}
    # Only dependencies used by a window-local extraction. Global scope and IDs are reprojected.
    relative_files = ("config.py", "runtime/client.py", "runtime/network.py",
                      "index/graph_construction.py", "prompt/extract_graph.py")
    checked_files = [str(REPO / name) for name in relative_files]
    checked_files.append(str(WORKSPACE / "environment/requirements-gpu.lock.txt"))
    checked_config = ("default_model", "build_url", "build_context_tokens", "build_max_output_tokens",
                      "build_capacity_source", "tokenizer", "proxy_overhead", "reasoning_effort",
                      "build_thinking", "n", "stream", "transport", "transport_retries")
    approved, incompatible = {}, []
    for cid, window in store.items():
        old = old_windows.get(window_key(window))
        if old is None:
            continue
        ref = Path(old["request_reference"][-1])
        if archived_hashes.get(str(ref)) != file_hash(ref):
            incompatible.append(cid)
            continue
        record = read_json(ref)
        dep = read_json(Path(record["dependency_reference"]))
        expected_window = old["provenance"]
        compatible = (
            old["status"] == record["status"] == "OK" and record["stage"] == "build"
            and record["endpoint"] == config.build_url and record["http_status"] == 200
            and record["finish_reason"] == "stop" and record["dispatch_count"] == 1
            and record["request"] == wire_body(config, "build", extraction_messages(window["content"]))
            and digest(dep) == record["dependency_hash"]
            and all(dep["files"].get(k) == current_deps["files"][k] for k in checked_files)
            and all(dep["config"].get(k) == current_deps["config"][k] for k in checked_config)
            and expected_window["url"] == window["url"] and expected_window["body_sha256"] == window["body_sha256"]
            and parse_triples_response(record["content"]) == old["triples"]
        )
        if compatible:
            approved[cid] = {
                "source_run": HISTORICAL.name, "source_profile": "Temporal583-FullCorpus609",
                "source_chunk_id": old["chunk_id"], "request_reference": str(ref),
                "response_sha256": archived_hashes[str(ref)], "source_dependency_hash": record["dependency_hash"],
                "exact_window_and_full_request": True, "checked_code_and_lock": checked_files,
                "checked_configuration_fields": list(checked_config),
                "original_usage": record.get("usage"), "original_cost": record.get("cost"),
            }
        else:
            incompatible.append(cid)
    return {
        "profile": PROFILE, "dependencies_sha256": digest(current_deps),
        "exact_window_candidates": len(approved) + len(incompatible), "incompatible": incompatible,
        "approved": approved, "max_new_model_requests": len(store) - len(approved),
    }


def recovery_cache(config, store, value):
    """Audit one completed predecessor and schedule only its acknowledged rate limits."""
    predecessor = REPO / "output" / RUN_ID
    summary = read_json(predecessor / "build_summary.json")
    graph = read_json(predecessor / "index/temporal583_graph.json")
    job = os.environ["TH_RAG_V3_RECOVER_429"]
    if (summary["slurm_job_id"] != job or summary["profile"] != PROFILE or summary["status"] != "INCOMPLETE"
            or list(store) != [row["chunk_id"] for row in graph]
            or read_json(predecessor / "build_scope_receipt.json")["export_sha256"]
            != read_json(config.results_dir / "build_scope_receipt.json")["export_sha256"]):
        raise ValueError("The preceding job does not match the same frozen V3 scope")
    limited, carried, first_attempts = [], [], []
    for row in graph:
        cid = row["chunk_id"]
        if cid in value["approved"]:
            continue
        window = store[cid]
        ref = Path(row["request_reference"][0])
        record = read_json(ref)
        if ({**row["provenance"], "content": row["content"]} != window
                or record["stage"] != "build" or record["object_id"] != cid
                or record["request"] != wire_body(config, "build", extraction_messages(window["content"]))
                or record["endpoint"] != config.build_url or record["dispatch_count"] != 1):
            raise ValueError(f"Predecessor request differs for {cid}")
        previous_dependencies = read_json(Path(record["dependency_reference"]))
        old_plan = read_json(predecessor / "build_plan.json")
        if digest(previous_dependencies) != record["dependency_hash"] or record["dependency_hash"] != old_plan["dependencies_sha256"]:
            raise ValueError(f"Predecessor dependency snapshot differs for {cid}")
        first_attempts.append({"chunk_id": cid, "request_reference": str(ref), "sha256": file_hash(ref)})
        if row["status"] == record["status"] == "OK":
            if record["finish_reason"] != "stop" or parse_triples_response(record["content"]) != row["triples"]:
                raise ValueError(f"Invalid predecessor extraction for {cid}")
            value["approved"][cid] = {
                "source_run": predecessor.name, "source_profile": PROFILE, "source_chunk_id": cid,
                "request_reference": str(ref), "response_sha256": file_hash(ref),
                "source_dependency_hash": record["dependency_hash"], "exact_window_and_full_request": True,
                "original_usage": record.get("usage"), "original_cost": record.get("cost"),
            }
            carried.append(cid)
        else:
            error = (record.get("response") or {}).get("error") or {}
            if record["http_status"] != 429 or str(error.get("code")) != "1302":
                raise ValueError(f"Predecessor failure for {cid} is outside the scheduled HTTP 429 recovery")
            limited.append(cid)
    if set(limited) != set(summary["missing_chunks"]) or set(store) - value["approved"].keys() != set(limited):
        raise ValueError("Recovery plan does not cover the frozen failure set exactly")
    value.update(
        max_new_model_requests=len(limited),
        rate_limit_recovery={
            "predecessor_job": job, "predecessor_summary": str(predecessor / "build_summary.json"),
            "policy": "A separate Slurm build sends once per explicitly acknowledged HTTP 429/1302 window.",
            "carried_successes": carried, "target_windows": limited, "prior_requests": first_attempts,
        },
    )
    return value


def remaining_retry_cache(config, store, current_deps, input_receipt):
    predecessor = REPO / "output" / (RUN_ID + "_r2")
    summary_path = predecessor / "build_summary.json"
    summary = read_json(summary_path)
    if (summary["slurm_job_id"] != RETRY_JOB or summary["profile"] != PROFILE
            or summary["status"] != "INCOMPLETE" or summary["successful_chunks"] != 356
            or summary["chunk_status_counts"] != {"OK": 356, "UNPARSED": 23, "PROVIDER_ERROR": 2}
            or read_json(predecessor / "build_scope_receipt.json") != input_receipt):
        raise ValueError("The previous build does not match the approved 356/381 checkpoint")
    graph_path = predecessor / "index/temporal583_graph.json"
    rows = read_json(graph_path)
    failures = {row["chunk_id"]: row["status"] for row in rows if row["status"] != "OK"}
    if list(store) != [row["chunk_id"] for row in rows] or failures != summary["missing_chunks"]:
        raise ValueError("The previous graph and its failure inventory do not agree")
    prior_cache = read_json(predecessor / "cache_plan.json")
    prior_plan = read_json(predecessor / "build_plan.json")
    if file_hash(predecessor / "cache_plan.json") != prior_plan["cache_plan_sha256"]:
        raise ValueError("The previous cache verification changed")

    approved, targets = {}, {}
    for row in rows:
        cid = row["chunk_id"]
        chunk = store[cid]
        if {**row["provenance"], "content": row["content"]} != chunk:
            raise ValueError(f"Previous source window changed for {cid}")
        ref = Path(row["request_reference"][-1])
        record = read_json(ref)
        record_hash = file_hash(ref)
        if (record["stage"] != "build" or record["endpoint"] != config.build_url
                or record["dispatch_count"] != 1 or record["status"] != row["status"]
                or record["request"] != wire_body(config, "build", extraction_messages(chunk["content"]))):
            raise ValueError(f"Previous request differs for {cid}")
        if cid in prior_cache["approved"]:
            reused = prior_cache["approved"][cid]
            if str(ref) != reused["request_reference"] or record_hash != reused["response_sha256"]:
                raise ValueError(f"Previously verified cache changed for {cid}")
        else:
            previous_deps = read_json(Path(record["dependency_reference"]))
            if (record["object_id"] != cid or digest(previous_deps) != record["dependency_hash"]
                    or record["dependency_hash"] != prior_plan["dependencies_sha256"]
                    or any(previous_deps["files"].get(path) != expected
                           for path, expected in current_deps["files"].items() if path != str(Path(__file__)))):
                raise ValueError(f"Previous dependency snapshot differs for {cid}")
            reused = {
                "source_run": predecessor.name, "source_profile": PROFILE, "source_chunk_id": cid,
                "request_reference": str(ref), "response_sha256": record_hash,
                "source_dependency_hash": record["dependency_hash"], "exact_window_and_full_request": True,
                "original_usage": record.get("usage"), "original_cost": record.get("cost"),
            }
        if row["status"] == "OK":
            if (record["http_status"] != 200 or record["finish_reason"] != "stop"
                    or parse_triples_response(record["content"]) != row["triples"]):
                raise ValueError(f"Previous successful triples differ from the response for {cid}")
            approved[cid] = reused
        else:
            error = (record.get("response") or {}).get("error") or {}
            allowed = (record["http_status"] == 200 and record["status"] == "UNPARSED"
                       and record.get("parse_error") == "Invalid triple tuple"
                       or record["http_status"] == 400 and str(error.get("code")) == "1301")
            if not allowed:
                raise ValueError(f"Previous failure is outside the 25-window retry scope for {cid}")
            targets[cid] = {"status": row["status"], "request_reference": str(ref), "sha256": record_hash}
    if len(approved) != 356 or len(targets) != 25:
        raise ValueError("Expected 356 verified successes and exactly 25 retry targets")
    return {
        "profile": PROFILE, "dependencies_sha256": digest(current_deps), "approved": approved,
        "max_new_model_requests": len(targets) * RETRY_LIMIT,
        "retry_recovery": {
            "predecessor_job": RETRY_JOB, "source_graph_sha256": file_hash(graph_path),
            "source_build_summary": str(summary_path), "targets": targets, "attempt_limit": RETRY_LIMIT,
            "request_policy": "Same frozen window, prompt, Flash endpoint and wire parameters. Stop on success or unknown dispatch.",
        },
    }


class V3BuildClient(RuntimeClient):
    def __init__(self, config, scoped_dependencies):
        super().__init__(config)
        self.dependencies = scoped_dependencies
        dep_hash = digest(scoped_dependencies)
        runtime = config.get_runtime_dir()
        reference = runtime / "dependencies" / f"{dep_hash}.json"
        self.dependency_reference = str(reference)
        write_json(reference, scoped_dependencies)
        write_json(runtime / "resolved_config.json", {
            **scoped_dependencies["config"], "dependency_hash": dep_hash,
            "dependencies": scoped_dependencies, "prompt_sha256": {
                "prompt/extract_graph.py": file_hash(REPO / "prompt/extract_graph.py"),
            },
        })
        self.dispatch_lock = Lock()
        self.pace_lock = Lock()
        self.next_dispatch = 0.0
        self.in_flight = 0
        self.peak_in_flight = 0

    def _dispatch(self, endpoint, key, body, path, record):
        with self.pace_lock:
            sleep(max(0.0, self.next_dispatch - monotonic()))
            self.next_dispatch = monotonic() + self.dependencies["config"]["build_dispatch_interval_seconds"]
        with self.dispatch_lock:
            self.in_flight += 1
            self.peak_in_flight = max(self.peak_in_flight, self.in_flight)
        try:
            return super()._dispatch(endpoint, key, body, path, record)
        finally:
            if record.get("http_status") == 429:
                with self.pace_lock:
                    self.next_dispatch = max(
                        self.next_dispatch, monotonic() + self.dependencies["config"]["rate_limit_cooldown_seconds"],
                    )
            with self.dispatch_lock:
                self.in_flight -= 1


def extract_window(client, cid, chunk):
    response = client.complete("build", extraction_messages(chunk["content"]), object_id=cid)
    # RuntimeClient preserves the raw finish reason but only classifies length/content_filter.
    record = next(row for row in reversed(client.records) if row["object_id"] == cid)
    ref = Path(record["reference"])
    reason = read_json(ref).get("finish_reason")
    if reason in ("repeat", "repetition"):
        raise StageError("TRUNCATED", f"Unexpected finish_reason: {reason}", reference=str(ref))
    if reason != "stop":
        client.reject_parse("build", cid, f"Unexpected finish_reason: {reason}")
    try:
        triples = parse_triples_response(response)
    except (ValueError, TypeError) as exc:
        client.reject_parse("build", cid, str(exc))
    return triples, str(ref)


def graph_row(chunk, dependency_hash, **payload):
    return {
        "chunk_id": chunk["chunk_id"], "content": chunk["content"],
        "provenance": {key: value for key, value in chunk.items() if key != "content"},
        "dependency_hash": dependency_hash, **payload,
    }


def retry_window(client, cid, chunk, previous):
    prior_ref = Path(previous["request_reference"])
    if file_hash(prior_ref) != previous["sha256"]:
        raise ValueError(f"Previous failure receipt changed for {cid}")
    refs = [str(prior_ref)]
    for attempt in range(1, RETRY_LIMIT + 1):
        object_id = f"{cid}:retry-390670:{attempt:02d}"
        try:
            triples, ref = extract_window(client, object_id, chunk)
        except StageError as exc:
            if not exc.reference:
                raise
            refs.append(exc.reference)
            record = read_json(Path(exc.reference))
            code = record.get("http_status")
            provider_error = (record.get("response") or {}).get("error") or {}
            print(f"[V3 retry] {cid} {attempt}/{RETRY_LIMIT} {exc.status} HTTP={code} "
                  f"provider_code={provider_error.get('code')}", flush=True)
            can_retry = (exc.status in ("UNPARSED", "EMPTY", "TRUNCATED")
                         or code == 429 or (code is not None and 500 <= code < 600)
                         or (code == 400 and str(provider_error.get("code")) == "1301"))
            if not can_retry or attempt == RETRY_LIMIT:
                return {"status": exc.status, "triples": [], "error": str(exc), "request_reference": refs,
                        "recovery_attempts": attempt}
            if not any(event["reference"] == exc.reference and event["cache_reuse"] for event in client.records):
                sleep(min(3 * attempt, 12))
        else:
            print(f"[V3 retry] {cid} {attempt}/{RETRY_LIMIT} OK", flush=True)
            return {"status": "OK", "triples": triples, "request_reference": [*refs, ref],
                    "recovery_attempts": attempt}


def extract(config, store, cache, scoped_dependencies):
    rows, pending = {}, {}
    dep_hash = digest(scoped_dependencies)
    client = V3BuildClient(config, scoped_dependencies)
    with client.http:
        for cid, approved in cache["approved"].items():
            ref = Path(approved["request_reference"])
            if file_hash(ref) != approved["response_sha256"]:
                raise ValueError(f"Historical cache record changed for {cid}")
            record = read_json(ref)
            if record["request"] != wire_body(config, "build", extraction_messages(store[cid]["content"])):
                raise ValueError(f"Historical request changed for {cid}")
            rows[cid] = graph_row(store[cid], dep_hash, status="OK", triples=parse_triples_response(record["content"]),
                                  request_reference=[str(ref)], cache_reuse=approved)

        recovery = cache.get("retry_recovery")
        with ThreadPoolExecutor(max_workers=config.max_workers) as executor:
            for cid, chunk in store.items():
                if cid not in rows:
                    future = (executor.submit(retry_window, client, cid, chunk, recovery["targets"][cid]) if recovery
                              else executor.submit(extract_window, client, cid, chunk))
                    pending[future] = cid
            completed = track_progress(as_completed(pending), label="V3 BUILD source windows",
                                       total=len(store), initial=len(rows))
            for i, future in enumerate(completed, 1):
                cid = pending[future]
                try:
                    result = future.result()
                except StageError as exc:
                    rows[cid] = graph_row(store[cid], dep_hash, status=exc.status, triples=[],
                                          error=str(exc), request_reference=[exc.reference] if exc.reference else [])
                else:
                    if recovery:
                        rows[cid] = graph_row(store[cid], dep_hash, **result)
                    else:
                        triples, ref = result
                        rows[cid] = graph_row(store[cid], dep_hash, status="OK", triples=triples, request_reference=[ref])
                if i % 10 == 0 or i == len(pending):
                    write_json(config.get_graph_json_file(), [rows[key] for key in store if key in rows])
    return [rows[cid] for cid in store], client


def validate_saved_graph(config, embedder):
    store = read_json(config.get_kv_store_file())
    blocks = read_json(config.get_graph_json_file())
    if list(store) != [b["chunk_id"] for b in blocks] or any(
        b["status"] != "OK" or {**b["provenance"], "content": b["content"]} != store[b["chunk_id"]]
        for b in blocks
    ):
        raise ValueError("Persisted graph and its original source store are inconsistent")
    embedder.load_index()
    if not embedder.index.ntotal or embedder.payloads != embedder.edge_records:
        raise ValueError("Persisted FAISS payloads differ from the graph's native source-sentence records")
    unmapped = 0
    for payload in embedder.payloads:
        sources = payload["source_mappings"]
        if not sources:
            unmapped += 1
        for source in sources:
            chunk = store[source["chunk_id"]]
            if any(source[key] != chunk[key] for key in ("url", "doc_id", "corpus_index", "body_sha256")):
                raise ValueError("Index payload source differs from its frozen window")
        for edge in payload["graph_edge_occurrences"]:
            if any(cid not in store for cid in edge["native_chunk_ids"]):
                raise ValueError("A native graph edge points outside the frozen windows")
    receipt = verify_scope(store, config.results_dir / "indexed_source_windows.jsonl")
    return receipt, {"dimensions": embedder.index.d, "vectors": embedder.index.ntotal,
                     "payloads": len(embedder.payloads), "sentences_without_exact_source_mapping": unmapped}


def build(config, store, scoped_dependencies, cache, input_receipt):
    from index.edge_embedding import EdgeEmbedderFAISS
    from index.json_to_gexf import convert_json_to_gexf
    from pipeline import expected_outputs

    output = config.results_dir
    manifest = output / "shared_graph_manifest.json"
    if manifest.exists():
        data = read_json(manifest)
        if data["dependencies"] != scoped_dependencies or any(
            file_hash(output / name) != expected for name, expected in data["files"].items()
        ):
            raise ValueError("Published V3 graph or its dependencies changed")
        print(f"V3 shared graph already published: {manifest}", flush=True)
        return
    plan_path = output / "build_plan.json"
    plan = {"dependencies_sha256": digest(scoped_dependencies), "cache_plan_sha256": file_hash(output / "cache_plan.json"),
            "source_windows_sha256": input_receipt["export_sha256"], "max_new_model_requests": cache["max_new_model_requests"]}
    if plan_path.exists() and read_json(plan_path) != plan:
        raise ValueError("A build was started with different dependencies or cache plan")
    write_json(plan_path, plan)

    started = monotonic()
    write_json(config.get_kv_store_file(), store)
    rows, client = extract(config, store, cache, scoped_dependencies)
    write_json(config.get_graph_json_file(), rows)
    failures = {row["chunk_id"]: row["status"] for row in rows if row["status"] != "OK"}
    from evaluate.reassessment_efficiency import _requests
    # Include earlier receipts from this same V3 build if the Slurm job resumed.
    accounting = _requests(client.records, history=True)
    summary = {
        "status": "INCOMPLETE" if failures else "EXTRACTED",
        "profile": PROFILE, "successful_chunks": len(rows) - len(failures), "total_chunks": len(rows),
        "missing_chunks": failures, "chunk_status_counts": dict(Counter(row["status"] for row in rows)),
        "historical_flash_cache_windows": sum(
            item["source_profile"] != PROFILE for item in cache["approved"].values()),
        "prior_v3_successes_reused": sum(item["source_profile"] == PROFILE for item in cache["approved"].values()),
        "new_model_requests": sum(
            event["dispatch_count"] for event in client.records if not event["cache_reuse"]),
        "request_accounting": accounting, "peak_build_request_concurrency_this_job": client.peak_in_flight,
        "successful_windows_without_triples": sum(row["status"] == "OK" and not row["triples"] for row in rows),
        "extraction_wall_seconds": monotonic() - started, "slurm_job_id": os.environ["SLURM_JOB_ID"],
    }
    if "retry_recovery" in cache:
        summary["retry_recovery"] = {
            "predecessor_job": RETRY_JOB, "maximum_additional_attempts_per_window": RETRY_LIMIT,
            "attempt_counts": {row["chunk_id"]: row.get("recovery_attempts", 0)
                               for row in rows if row["chunk_id"] in cache["retry_recovery"]["targets"]},
        }
    write_json(output / "build_summary.json", summary)
    if failures:
        raise RuntimeError(f"{len(failures)} V3 extraction windows failed. See build_summary.json and request receipts.")
    config.mark_step_completed("graph_construction", chunks=len(rows), corpus_profile=PROFILE)

    index_started = monotonic()
    graph_json = str(config.get_graph_json_file())
    graph_gexf = str(config.get_graph_gexf_file())
    convert_json_to_gexf(graph_json, graph_gexf)
    config.mark_step_completed("json_to_gexf")
    embedder = EdgeEmbedderFAISS(graph_gexf, graph_json, config.embed_model, None,
                                str(config.get_edge_index_file()), str(config.get_edge_payload_file()))
    embedder.build_index(batch_size=config.batch_size)
    config.mark_step_completed("edge_embedding")
    index_receipt, index_info = validate_saved_graph(config, embedder)
    write_json(output / "index_scope_receipt.json", index_receipt)
    summary.update(status="COMPLETE", index=index_info, index_wall_seconds=monotonic() - index_started,
                   build_wall_seconds=monotonic() - started)
    write_json(output / "build_summary.json", summary)
    outputs = expected_outputs(config)
    artifacts = [path for step in ("graph_construction", "json_to_gexf", "edge_embedding") for path in outputs[step]]
    artifacts.extend(output / name for name in (
        "build_source_windows.jsonl", "build_scope_receipt.json", "indexed_source_windows.jsonl",
        "index_scope_receipt.json", "build_summary.json", "build_plan.json", "cache_plan.json",
    ))
    write_json(manifest, {
        **summary, "shared_directory": str(output), "dependencies": scoped_dependencies,
        "scope_manifest_sha256": file_hash(SCOPE), "prepared_inputs": read_json(PREPARED),
        "files": {path.relative_to(output).as_posix(): file_hash(path) for path in artifacts},
    })
    print(f"Published complete V3 shared graph and index: {manifest}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("prepare", "check", "build"))
    args = parser.parse_args()
    if args.mode == "prepare":
        prepare()
        return
    recovery = bool(os.getenv("TH_RAG_V3_RECOVER_429"))
    retry_job = os.getenv("TH_RAG_V3_RETRY_JOB")
    if retry_job and (retry_job != RETRY_JOB or recovery):
        parser.error(f"Use only the pinned retry source {RETRY_JOB}")
    suffix = "_r3" if retry_job else ("_r2" if recovery else "")
    os.environ.update(TH_RAG_OUTPUT_ROOT=str(REPO / "output"), TH_RAG_RUN_ID=RUN_ID + suffix)
    os.environ.setdefault("TH_RAG_EMBEDDING_BATCH_SIZE", "16")
    os.environ.setdefault("TH_RAG_MAX_WORKERS", "3" if retry_job else "5")
    if args.mode == "build" and (not os.environ.get("SLURM_JOB_ID") or not proxy_url()):
        parser.error("Submit the V3 BUILD sbatch with the configured tunnel")
    config = V3Config("temporal583")
    with (config.results_dir / ".build.lock").open("a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        store = load_windows()
        deps = build_dependencies(config)
        validate_build_config(config, store)
        output = config.results_dir
        cache_path = output / "cache_plan.json"
        input_receipt = verify_scope(store, output / "build_source_windows.jsonl")
        write_json(output / "build_scope_receipt.json", input_receipt)
        if args.mode == "check":
            if not (output / "build_plan.json").exists():
                if retry_job:
                    cache = remaining_retry_cache(config, store, deps, input_receipt)
                else:
                    cache = choose_cache(config, store, deps)
                    if recovery:
                        cache = recovery_cache(config, store, cache)
                write_json(cache_path, cache)
            cache = read_json(cache_path)
            print(f"Verified cache: {len(cache['approved'])} reusable Flash windows. "
                  f"Maximum new BUILD requests: {cache['max_new_model_requests']}.", flush=True)
            return
        cache = read_json(cache_path)
        if cache["dependencies_sha256"] != digest(deps):
            raise ValueError("Input or dependency changed after cache verification")
        build(config, store, deps, cache, input_receipt)


if __name__ == "__main__":
    main()
