#!/usr/bin/env python3
"""Freeze and run native GraphRAG-L/G on all 583 public queries, without Gold."""
import argparse
import asyncio
from collections import Counter
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import time

import pandas as pd

import graphrag_temporal.llm as llm
from graphrag_temporal.common import PROFILE, ROOT, V3_ROOT, now, sha256, write_json
from graphrag_temporal.data import export_persisted_sources
from graphrag_temporal.experiment import SHORT_RESPONSE, dependencies, experiment_config
from graphrag_temporal.pipeline import load_tables, local_engine
from graphrag_temporal.queries import read_queries
from qa_support.answer_protocol import VERSION, extract_answer, question_protocol
from qa_support.runtime import OnlineRuntime


RUN = V3_ROOT / "qa/official-583-v2"
METHODS = ["GraphRAG-L", "GraphRAG-G"]


def write_jsonl(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix+".part")
    temp.write_text("".join(json.dumps(row, ensure_ascii=False, default=llm.json_default)+"\n" for row in rows), encoding="utf-8")
    temp.replace(path)


def code_files():
    paths = [Path(__file__), Path(__file__).with_name("score_formal_qa.py"),
             Path(__file__).with_name("run_formal_qa.sbatch")]
    paths.extend(sorted(Path(__file__).with_name("qa_support").glob("*.py")))
    return {str(path.relative_to(ROOT)): sha256(path) for path in paths}


def graph_identity():
    status = json.loads((V3_ROOT / "STATUS.json").read_text())
    if not status.get("shared_build_complete") or status.get("skipped_community_reports"):
        raise RuntimeError("Formal QA requires the complete accepted shared graph")
    build = json.loads((V3_ROOT / "BUILD_STATUS.json").read_text())
    paths = {str(V3_ROOT / "shared/output" / name): value for name, value in build["graph_artifact_sha256"].items()}
    vector = json.loads((V3_ROOT / "provenance/entity_vector_audit.json").read_text())
    paths[vector["index"]] = vector["index_sha256"]
    paths[vector["records"]] = vector["records_sha256"]
    for name, value in paths.items():
        if sha256(Path(name)) != value:
            raise RuntimeError(f"A shared build artifact changed: {Path(name).name}")
    return paths


def global_engine(config, tables, level):
    from graphrag.query.factory import get_global_search_engine
    from graphrag.query.indexer_adapters import read_indexer_reports, read_indexer_entities
    from graphrag.query.input.loaders.dfs import read_communities
    return get_global_search_engine(config,
        reports=read_indexer_reports(tables["community_reports"].copy(), tables["communities"].copy(), level),
        entities=read_indexer_entities(tables["entities"].copy(), tables["communities"].copy(), level),
        communities=read_communities(tables["communities"].copy()), response_type=SHORT_RESPONSE,
        dynamic_community_selection=False)


async def prepare():
    if (RUN / "manifest.json").exists():
        raise RuntimeError("Formal run already frozen; preserve it and use the queued job/resume")
    config = experiment_config()
    build_deps = dependencies(config, "V3_SHARED_FORMAL_GRAPH_BUILD")
    if build_deps != json.loads((V3_ROOT / "runtime/build/dependencies.json").read_text()):
        raise RuntimeError("Original model/encoder/native configuration dependencies changed")
    graph = graph_identity()
    scope = export_persisted_sources(Path(config.output.base_dir))
    queries = read_queries()
    for method in METHODS:
        (RUN / method / "questions").mkdir(parents=True, exist_ok=True)
    write_jsonl(RUN / "queries.jsonl", queries)
    write_jsonl(RUN / "question_protocols.jsonl", [{"question_id": row["question_id"],
        "query": row["query"], "protocol": question_protocol(row["query"])} for row in queries])
    tables = load_tables(config)
    scratch = llm.configure_runtime(RUN / "preflight", {"purpose": "GOLD_FREE_BATCH_PLAN_NO_DISPATCH"})
    engine = global_engine(config, tables, 2)
    contexts = await engine.context_builder.build_context(query="SYNTHETIC STRUCTURAL PREFLIGHT ONLY", **engine.context_builder_params)
    if not isinstance(contexts.context_chunks, list) or len(contexts.context_chunks) < 2:
        raise RuntimeError("The native Global multi-batch report plan is invalid")
    write_json(RUN / "global_batch_plan.json", {"status": "PASS", "native_report_batch_tokens": 12000,
        "batches_per_question": len(contexts.context_chunks), "selected_reports": len(engine.context_builder.community_reports),
        "batch_sha256": [llm.fingerprint(text) for text in contexts.context_chunks],
        "batch_proxy_tokens": [llm.proxy_tokens(text) for text in contexts.context_chunks],
        "native_context": contexts.context_records["reports"].to_dict("records"),
        "random_state": 86, "shuffle_data": True, "dynamic_selection": False, "allow_general_knowledge": False,
        "actual_community_level": 2, "new_model_api_calls": 0})
    scratch.http.close()
    snapshot = RUN / "source"
    snapshot.mkdir(exist_ok=True)
    code = code_files()
    for name in code:
        path = ROOT / name
        target = snapshot / path.relative_to(ROOT / "experiments/graphrag/scripts")
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, target)
    for name in ["baseline_requirements_zh.md", "scoring_rules_zh.txt", "baseline_config.json"]:
        shutil.copy2(ROOT / "最新要求" / name, snapshot / name)
    manifest = {"status": "FROZEN_READY_TO_SUBMIT", "prepared_at": now(), "run_id": RUN.name,
        "profile": PROFILE, "methods": METHODS, "questions_per_method": 583, "total_answer_positions": 1166,
        "graph_artifact_hashes": graph, "original_build_dependencies": build_deps,
        "query_sha256": sha256(RUN / "queries.jsonl"), "protocol_sha256": sha256(RUN / "question_protocols.jsonl"),
        "global_batch_plan_sha256": sha256(RUN / "global_batch_plan.json"),
        "scope_receipt": scope, "scripts_sha256": code, "parser_version": VERSION,
        "parser_origin": "Validated Gold-free V3 deterministic short-answer parser; no label folding",
        "models": {"online": "gpt-5.6-terra", "embedding": "BAAI/bge-m3@5617a9f61b028005a4858fdac845db406aefb181"},
        "native_configuration": config.model_dump(mode="json"), "actual_community_level": 2,
        "short_response_type": SHORT_RESPONSE, "effective_dispatch_concurrency": 1, "shared_concurrency_ceiling": 8,
        "minimum_gap_after_response_seconds": 10, "maximum_explicit_retries_per_request": 5,
        "http400_retry_then_record_failure_and_continue": True, "automatic_http_transport_retries": 0,
        "map_output_tokens": 8192, "answer_reduce_output_tokens": 65536, "nonstreaming_http": True,
        "final_evidence_proxy_limit": 65536, "final_request_proxy_limit": 81920,
        "formal_queries_read_Gold": False, "Gold_read_only_after_predictions_frozen": True,
        "scoring_denominator": 583, "judge": False,
        "slurm_schedule": {"partition": "4090", "array": "0-30%1", "gpus_per_task": 1,
            "cpus_per_task": 8, "memory_per_task": "32G", "time_limit_per_task": "48:00:00",
            "local_task": 0, "global_shards": 30, "questions_per_global_shard": 20},
        "restart_of_array_job": "392443",
        "restart_diagnosis": str(V3_ROOT / "provenance/qa_restart_diagnosis_20261204.json"),
        "local_sources_validation": "exact native ID and full original unescaped text before answer dispatch",
        "ssh_startup": {"maximum_additional_retries": 5, "handshake_timeout_seconds": 90,
            "no_api_dispatch_before_ready": True},
        "global_batches_per_question": len(contexts.context_chunks),
        "global_nominal_calls_no_retries": 583*(len(contexts.context_chunks)+1),
        "local_nominal_calls_no_retries": 583,
        "online_service_capacity": {k: v for k, v in llm.read_settings()["online"].items() if k != "API_KEY"}}
    write_json(RUN / "manifest.json", manifest)
    print(json.dumps({k: manifest[k] for k in ["run_id", "questions_per_method", "global_batches_per_question", "global_nominal_calls_no_retries", "local_nominal_calls_no_retries"]}), flush=True)


def verify_run():
    manifest = json.loads((RUN / "manifest.json").read_text())
    if code_files() != manifest["scripts_sha256"]:
        raise RuntimeError("QA scripts changed after run freeze")
    if graph_identity() != manifest["graph_artifact_hashes"]:
        raise RuntimeError("Shared graph/index identity changed")
    if sha256(RUN / "queries.jsonl") != manifest["query_sha256"] or sha256(RUN / "question_protocols.jsonl") != manifest["protocol_sha256"]:
        raise RuntimeError("Frozen queries or Gold-free answer protocols changed")
    if sha256(RUN / "global_batch_plan.json") != manifest["global_batch_plan_sha256"]:
        raise RuntimeError("Frozen Global map report batch plan changed")
    queries = read_queries()
    if queries != [json.loads(line) for line in (RUN / "queries.jsonl").read_text().splitlines()]:
        raise RuntimeError("Public online queries differ from the frozen run")
    return manifest, queries


def plain_tables(value):
    return {name: table.to_dict("records") for name, table in value.items()} if isinstance(value, dict) else value


def local_evidence(query_evidence, tables, mapping):
    """Consume the native unescaped id|verbatim-text rows using exact text lengths.

    v2.7.0 joins source fields without CSV quoting.  Newlines, quotes, pipes and
    strings resembling table headers inside a source are part of its body.
    The native loader uses the dataframe index as short_id (not its data column).
    """
    from graphrag.query.indexer_adapters import read_indexer_text_units
    evidence = query_evidence.get("evidence", "")
    candidates = query_evidence.get("native_candidates", {})
    units_by_short = {str(unit.short_id): unit for unit in read_indexer_text_units(tables["text_units"].copy())}
    sources, objects = [], []
    marker = "-----Sources-----\nid|text\n"
    if "-----Sources-----\n" in evidence and marker not in evidence:
        raise RuntimeError("Native Sources header differs from the frozen source format")
    if marker in evidence:
        # Sources is the final section in the pinned native Local builder.
        block = evidence.split(marker, 1)[1]
        cursor, seen = 0, set()
        while cursor < len(block):
            match = re.match(r"(\d+)\|", block[cursor:])
            unit = units_by_short.get(match.group(1)) if match else None
            if unit is None:
                raise RuntimeError("An injected Sources row has an unknown native text-unit ID")
            native_row = f"{unit.short_id}|{unit.text}\n"
            if unit.id in seen or not block.startswith(native_row, cursor):
                raise RuntimeError("An actually injected Local source cannot backtrack to the frozen original window")
            source = mapping[unit.id]
            if hashlib.sha256(unit.text.encode()).hexdigest() != source["body_sha256"] or len(unit.text) != source["end"]-source["start"]:
                raise RuntimeError("An injected source body/span does not match its frozen sidecar")
            cursor += len(native_row)
            seen.add(unit.id)
            item = {"text_unit_id": unit.id, "corpus_index": source["corpus_index"], "url": source["url"],
                "char_start": source["start"], "char_end": source["end"], "body_sha256": source["body_sha256"]}
            sources.append(item)
            objects.append({"kind": "verbatim_source_window", "source": item, "text": unit.text})
    ranking = []
    for row in candidates.get("sources", []):
        unit = units_by_short.get(str(row["id"]))
        if unit is not None:
            ranking.append(mapping[unit.id]["corpus_index"])
    return {"ordered_delivered_evidence": objects, "delivered_sources": sources,
        "native_document_order": list(dict.fromkeys(ranking)),
        "delivered_document_order": list(dict.fromkeys(source["corpus_index"] for source in sources)),
        "native_document_order_definition": "native text-unit candidate order, first occurrence per original document",
        "delivered_document_order_definition": "native unescaped Sources rows; exact full original text match and original document first occurrence",
        "source_serialization_validation": "native_v2.7.0_unescaped_rows_exact_text_length_v2",
        "raw_source_delivery_verified": True, "derived_graph_context_in_actual_evidence": evidence,
        "derived_objects_are_not_verbatim_source_spans": True, "native_candidates": candidates,
        "native_selection_records": [{"stage": "native_local_context", "table": name, "object_id": row.get("id"),
            "reason": "native_category_budget_or_selection", "delivered": bool(row.get("in_context", False)),
            "original_proxy_tokens": llm.proxy_tokens(row), "retained_proxy_tokens": llm.proxy_tokens(row) if row.get("in_context") else 0}
            for name, table in candidates.items() for row in table]}


def global_evidence(result, tables, mapping):
    batches = list(result.context_text)
    reports = {str(int(row.community)): row for row in tables["community_reports"].itertuples(index=False)}
    communities = {str(int(row.community)): row for row in tables["communities"].itertuples(index=False)}
    report_order = []
    for batch in batches:
        for match in re.finditer(r"(?:^|\n)(\d+)\|", batch):
            key = match.group(1)
            if key in reports and reports[key].full_content in batch:
                report_order.append(key)
    report_order = list(dict.fromkeys(report_order))
    reduce_text = result.reduce_context_text
    cited = []
    for match in re.finditer(r"Reports\s*\(([^)]*)\)", reduce_text):
        for key in re.findall(r"\d+", match.group(1)):
            if key in report_order and key not in cited:
                cited.append(key)
    associations = []
    for key in report_order:
        associations.extend(mapping[unit]["corpus_index"] for unit in communities[key].text_unit_ids)
    delivered_docs = []
    for key in cited:
        delivered_docs.extend(mapping[unit]["corpus_index"] for unit in communities[key].text_unit_ids)
    return {"native_document_order": None, "native_document_order_reason": "Global has report batches; community-associated documents are broad provenance, not a native ranked raw-document retrieval",
        "native_candidates": {"reports_in_actual_map_order": report_order, "native_report_table": plain_tables(result.context_data),
                              "broad_community_associated_document_order": list(dict.fromkeys(associations))},
        "delivered_sources": [], "ordered_delivered_evidence": [{"kind": "derived_map_points", "text": reduce_text,
            "cited_report_ids": cited, "source_type": "DERIVED_NOT_VERBATIM"}],
        "delivered_document_order": list(dict.fromkeys(delivered_docs)) if cited else None,
        "delivered_document_order_definition": "first cited report in actual reduce evidence, then native sorted source windows of that report community; broad derived provenance",
        "raw_source_delivery_verified": True, "raw_source_delivery": "No verbatim source windows delivered to final Global reduce; summaries do not count as literal facts",
        "global_map_batches": len(batches), "actual_map_contexts": batches,
        "global_reduce_evidence": reduce_text, "global_cited_reports": cited,
        "delivered_document_order_reason_if_unknown": None if cited else "No verifiable report citations in reduce evidence"}


def question_calls(runtime):
    paths = list(dict.fromkeys(item["record"] for item in runtime.logical))
    return [(json.loads(Path(path).read_text()), Path(path)) for path in paths]


def attach_local_source_gate(engine, tables, mapping):
    """Validate the actual native source serialization before the paid answer call."""
    original = engine.context_builder.build_context

    def validated(*args, **kwargs):
        context = original(*args, **kwargs)
        event = {"evidence": context.context_chunks, "native_candidates": plain_tables(context.context_records)}
        traced = local_evidence(event, tables, mapping)
        llm.runtime().note("local_source_gate_pass", {"verified_windows": len(traced["delivered_sources"]),
                          "validation": traced["source_serialization_validation"]})
        return context

    engine.context_builder.build_context = validated


async def run_method(method, shard=0):
    manifest, queries = verify_run()
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError("Formal experiment requires an allocated GPU; CPU fallback is disabled")
    output = RUN / method
    with (output / "run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        config = experiment_config()
        receipt = export_persisted_sources(Path(config.output.base_dir))
        write_json(output / "qa_scope_receipt.json", receipt)
        deps = {"phase": "FORMAL_583_QA", "method": method, "manifest_sha256": sha256(RUN / "manifest.json"),
                "community_level": 2, "graph_identity": manifest["graph_artifact_hashes"]}
        runtime = OnlineRuntime(output / "runtime", deps)
        llm._RUNTIME = runtime
        tables = load_tables(config)
        mapping = {row["text_unit_id"]: row for row in json.loads((Path(config.output.base_dir) / "text_unit_sources.json").read_text())}
        engine = local_engine(config, tables, 2) if method == "GraphRAG-L" else global_engine(config, tables, 2)
        if method == "GraphRAG-L":
            attach_local_source_gate(engine, tables, mapping)
        batch_plan = json.loads((RUN / "global_batch_plan.json").read_text())
        if method == "GraphRAG-G":
            if engine.allow_general_knowledge or engine.context_builder.dynamic_community_selection is not None or engine.context_builder.random_state != 86:
                raise RuntimeError("Native Global selection settings differ from the frozen experiment")
            actual_context = await engine.context_builder.build_context(query="SYNTHETIC STRUCTURE CHECK NO API", **engine.context_builder_params)
            if [llm.fingerprint(text) for text in actual_context.context_chunks] != batch_plan["batch_sha256"]:
                raise RuntimeError("The queued Global map context order differs from the frozen native batch plan")
        protocols = {row["question_id"]: row["protocol"] for row in [json.loads(line) for line in (RUN / "question_protocols.jsonl").read_text().splitlines()]}
        write_json(output / "QA_STATUS.json", {"status": "RUNNING", "updated_at": now(), "method": method,
            "completed_questions": len(list((output / "questions").glob("*.json"))), "total_questions": 583,
            "job_id": os.environ.get("SLURM_JOB_ID"), "array_job_id": os.environ.get("SLURM_ARRAY_JOB_ID"),
            "shard": shard})
        wall = time.perf_counter()
        for index, query in enumerate(queries):
            if method == "GraphRAG-G" and not (shard*20 <= index < (shard+1)*20):
                continue
            qid = query["question_id"]
            path = output / "questions" / f"{qid:05d}.json"
            if path.exists():
                old = json.loads(path.read_text())
                if old["query"] != query["query"] or old["manifest_sha256"] != sha256(RUN / "manifest.json"):
                    raise RuntimeError("A completed question checkpoint has incompatible dependencies")
                continue
            runtime.logical, runtime.events = [], []
            started = time.perf_counter()
            result, fatal_error = None, None
            evidence_info = {"native_candidates": None, "native_document_order": None,
                "delivered_document_order": None, "ordered_delivered_evidence": [], "delivered_sources": None,
                "raw_source_delivery_verified": False}
            with llm.call_context(method=method, query_id=qid):
                try:
                    result = await engine.search(query["query"])
                    if method == "GraphRAG-L":
                        event = next(e for e in runtime.events if e["kind"] == "local_context")
                        evidence_info = local_evidence(event, tables, mapping)
                    else:
                        evidence_info = global_evidence(result, tables, mapping)
                except llm.CallError as exc:
                    runtime.note("question_request_failed", {"status": exc.status, "error": str(exc)})
                except Exception as exc:
                    fatal_error = type(exc).__name__+": "+str(exc)
            calls = question_calls(runtime)
            latest = {}
            for record, ref in calls:
                latest[record["request_hash"]] = (record, ref)
            unresolved = [(record, ref) for record, ref in latest.values() if record["status"] != "OK"]
            final_role = "local_answer" if method == "GraphRAG-L" else "global_reduce"
            finals = [(record, ref) for record, ref in latest.values() if record["role"] == final_role]
            final = finals[-1] if finals else None
            content = result.response if result is not None and isinstance(result.response, str) else None
            if final and final[0]["status"] == "OK":
                if result is None:
                    raise RuntimeError("A successful final model request has no native search result")
                raw = json.loads((final[1].parent / "response.txt").read_text())
                content = raw["choices"][0]["message"]["content"]
                if result is not None and content != result.response:
                    raise RuntimeError("Native final response differs from the actual final model receipt")
            status = unresolved[0][0]["status"] if unresolved else "PIPELINE_ERROR" if fatal_error else "OK" if final else "NO_REDUCE_EVIDENCE"
            finish = final[0].get("finish_reason") if final else None
            parsed = extract_answer(content, protocols[qid], finish)
            if status != "OK":
                parsed.update(prediction_status=status, final_answer=None, parse_reason=fatal_error or "An intermediate/final call failed or no reduce call was made")
            if method == "GraphRAG-G" and result and len(result.map_responses) != manifest["global_batches_per_question"]:
                raise RuntimeError("Global map batches changed from the preflight plan")
            if method == "GraphRAG-G" and result and [llm.fingerprint(text) for text in result.context_text] != batch_plan["batch_sha256"]:
                raise RuntimeError("Global report batch context changed during formal QA")
            if final and final[0]["status"] == "OK":
                actual = final[0]["context"].get("evidence")
                native = result.context_text if method == "GraphRAG-L" else result.reduce_context_text
                if actual != native:
                    raise RuntimeError("Capacity-bound evidence differs from the native final evidence")
                body = json.loads((final[1].parent / "request.json").read_text())
                if not any(native in message["content"] for message in body["messages"]):
                    raise RuntimeError("Actual model request does not contain the bound final evidence")
            accepted = final and final[0].get("http_status") is not None and 200 <= final[0]["http_status"] < 300
            if final and not accepted:
                http = final[0].get("http_status")
                definite_no_delivery = not final[0].get("dispatch_count") or (http is not None and 400 <= http < 500)
                evidence_info.update(delivered_sources=[] if definite_no_delivery else None,
                                     delivered_document_order=[] if definite_no_delivery else None,
                                     raw_source_delivery_verified=bool(definite_no_delivery))
            usage = {key: sum((r.get("usage") or {}).get(key, 0) or 0 for r, _ in calls) for key in ["prompt_tokens", "completion_tokens", "total_tokens"]}
            record = {"method": method, "run_id": RUN.name, "corpus_profile": PROFILE, **query,
                "manifest_sha256": sha256(RUN / "manifest.json"), **parsed, **evidence_info,
                "execution_status": status,
                "raw_content": content, "raw_response_ref": str(final[1].parent / "response.txt") if final else None,
                "raw_sha256": final[0].get("response_sha256") if final else None, "finish_reason": finish,
                "call_records": [{"path": str(p), "sha256": sha256(p), "role": r["role"], "status": r["status"],
                                  "request_hash": r["request_hash"]} for r, p in calls],
                "capacity_accounting": final[0].get("capacity") if final else None,
                "usage": usage, "usage_unknown_attempts": sum(not r.get("usage") for r, _ in calls),
                "latency": {"question_wall_seconds": time.perf_counter()-started,
                            "physical_request_seconds": [r.get("latency_seconds") for r, _ in calls]},
                "http_request_accepted": bool(accepted), "pipeline_error": fatal_error,
                "native_no_data_response": content if not final else None,
                "native_context_events": [event for event in runtime.events if event["kind"] in
                    {"global_reduce_selection", "global_map_result"}],
                "created_at": now(), "question_protocol": protocols[qid]}
            write_json(path, record)
            actual_completed = len(list((output / "questions").glob("*.json")))
            write_json(output / "PROGRESS.json", {"status": "RUNNING", "updated_at": now(),
                "method": method, "completed_questions": actual_completed, "total_questions": 583,
                "question_position": index+1, "last_question_id": qid, "last_status": record["prediction_status"],
                "job_id": os.environ.get("SLURM_JOB_ID"), "array_job_id": os.environ.get("SLURM_ARRAY_JOB_ID"),
                "shard": shard})
            print(f"{method} {index+1}/583 question={qid} status={record['prediction_status']}", flush=True)
            if fatal_error:
                write_json(output / "QA_STATUS.json", {"status": "FAILED_PIPELINE_VALIDATION", "updated_at": now(),
                    "question_id": qid, "error": fatal_error, "completed_questions": actual_completed,
                    "note": "Implementation/source integrity failure; stop this shard before producing invalid scores"})
                raise RuntimeError(fatal_error)
        write_json(output / f"execution-shard-{shard:02d}.json", {"completed_at": now(), "method": method,
            "shard": shard, "wall_seconds_including_wait": time.perf_counter()-wall,
            "job_id": os.environ.get("SLURM_JOB_ID"), "array_task_id": os.environ.get("SLURM_ARRAY_TASK_ID")})
        completed = [output / "questions" / f"{row['question_id']:05d}.json" for row in queries]
        if not all(path.exists() for path in completed):
            write_json(output / "QA_STATUS.json", {"status": "SHARD_COMPLETE_MORE_QUESTIONS_PENDING", "updated_at": now(),
                "completed_questions": sum(path.exists() for path in completed), "total_questions": 583, "last_completed_shard": shard})
            print(f"{method} shard {shard} completed; {sum(path.exists() for path in completed)}/583 checkpoints", flush=True)
            runtime.http.close()
            return
        write_json(output / "PROGRESS.json", {"status": "ALL_QUESTIONS_CHECKPOINTED", "updated_at": now(),
            "method": method, "completed_questions": 583, "total_questions": 583})
        rows = [json.loads(path.read_text()) for path in completed]
        write_jsonl(output / "predictions_frozen.jsonl", rows)
        write_json(output / "parse_manifest.json", {"status": "FROZEN_BEFORE_GOLD", "frozen_at": now(),
            "predictions_sha256": sha256(output / "predictions_frozen.jsonl"),
            "protocol_sha256": manifest["protocol_sha256"], "parser_version": VERSION,
            "parser_sha256": sha256(Path(__file__).parent / "qa_support/answer_protocol.py"),
            "questions": 583, "question_ids": [q["question_id"] for q in queries], "Gold_read_before_freeze": False})
        write_json(output / "QA_STATUS.json", {"status": "PREDICTIONS_FROZEN_SCORING_PENDING", "completed_at": now(),
            "wall_seconds_this_invocation": time.perf_counter()-wall, "questions": 583,
            "states": dict(Counter(row["prediction_status"] for row in rows))})
        runtime.http.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["prepare", "run"])
    parser.add_argument("--method", choices=METHODS)
    parser.add_argument("--shard", type=int, default=0)
    args = parser.parse_args()
    if args.mode == "prepare":
        asyncio.run(prepare())
    elif args.method:
        if args.method == "GraphRAG-G" and not 0 <= args.shard < 30:
            parser.error("Global shard must be0..29, twenty original questions per shard")
        asyncio.run(run_method(args.method, args.shard))
    else:
        parser.error("run requires --method")


if __name__ == "__main__":
    main()
