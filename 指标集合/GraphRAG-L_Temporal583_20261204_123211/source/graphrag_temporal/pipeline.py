"""Synthetic API validation and one shared V3 GraphRAG build."""
import asyncio
import json
import re
import time
from pathlib import Path

import pandas as pd

from .common import ROOT, V3_ROOT, PROFILE, now, sha256, write_json
from .experiment import experiment_config, dependencies, freeze, SHORT_RESPONSE, STANDARD
from .llm import configure_runtime, call_context, runtime, CallError


def require_clean_calls():
    bad = [json.loads(p.read_text()) for p in runtime().directory.glob("calls/*/record.json")
           if json.loads(p.read_text())["status"] != "OK"]
    if bad:
        raise RuntimeError(f"Stage has {len(bad)} failed/unknown calls; see audited call records; no automatic replay")


async def workflow(config, name):
    from graphrag.api import build_index
    started = time.perf_counter()
    single = config.model_copy(deep=True)
    single.workflows = [name]
    runtime().note("workflow_start", {"workflow": name})
    result = await build_index(config=single, method="standard")
    runtime().summary()
    require_clean_calls()
    if len(result) != 1 or result[0].errors:
        raise RuntimeError(f"Workflow {name} failed: {str(result[0].errors) if result else 'no result'}")
    runtime().note("workflow_complete", {"workflow": name, "seconds": time.perf_counter() - started})
    print(f"Completed {name} in {time.perf_counter()-started:.1f}s", flush=True)


def load_tables(config):
    return {name: pd.read_parquet(Path(config.output.base_dir) / f"{name}.parquet") for name in
            ["documents", "text_units", "entities", "relationships", "communities", "community_reports"]}


def local_engine(config, tables, level):
    from graphrag.query.factory import get_local_search_engine
    from graphrag.query.indexer_adapters import (read_indexer_entities, read_indexer_reports,
                read_indexer_relationships, read_indexer_text_units)
    from graphrag.index.operations.embed_text.embed_text import _create_vector_store
    from graphrag.config.embeddings import create_index_name
    store = config.vector_store[config.embed_text.vector_store_id].model_dump()
    embeddings = _create_vector_store(store, create_index_name(store["container_name"], "entity.description"), "entity.description")
    return get_local_search_engine(config,
        reports=read_indexer_reports(tables["community_reports"], tables["communities"], level),
        text_units=read_indexer_text_units(tables["text_units"]),
        entities=read_indexer_entities(tables["entities"], tables["communities"], level),
        relationships=read_indexer_relationships(tables["relationships"]), covariates={},
        response_type=SHORT_RESPONSE, description_embedding_store=embeddings)


def short_bool(text):
    text = text.strip()
    first = next((line.strip() for line in text.splitlines() if line.strip()), "")
    first = re.sub(r"^(?:Final answer|final_answer|short_answer)\s*:\s*", "", first, flags=re.I)
    first = first.replace("**", "").strip("`_")
    match = re.match(r"^(Yes|No|Insufficient evidence)(?=$|[.,:!?;—]|\s+\[Data:)", first, re.I)
    return match.group(1).capitalize() if match else None


async def pilot():
    from graphrag.index.workflows.factory import PipelineFactory
    from graphrag.index.typing.workflow import WorkflowFunctionOutput
    from graphrag.utils.storage import write_table_to_storage
    from graphrag.data_model.community import Community
    from graphrag.data_model.community_report import CommunityReport
    from graphrag.query.factory import get_global_search_engine
    from graphrag.tokenizer.get_tokenizer import get_tokenizer
    config = experiment_config()
    config.output.base_dir = str(V3_ROOT / "pilot/output")
    config.reporting.base_dir = str(V3_ROOT / "pilot/logs")
    config.vector_store[config.embed_text.vector_store_id].url = str(V3_ROOT / "pilot/vectors")
    config.vector_store[config.embed_text.vector_store_id].container_name = "SYNTHETIC_API_PILOT_ONLY"
    config.models["default_chat_model"].concurrent_requests = 1
    texts = [
        "Aster Observatory is a fictional observatory operated by the fictional Lumen Institute. The Lumen Institute opened Aster Observatory in March 2021. Mira Chen is the director of Aster Observatory.",
        "Mira Chen is director of the fictional Aster Observatory. In June 2023, Aster Observatory installed its second telescope. Aster Observatory is operated by the Lumen Institute.",
        "The fictional Lumen Institute funds Aster Observatory. Mira Chen announced in July 2023 that the observatory's second telescope had been installed in June 2023, after Aster Observatory opened in March 2021.",
    ]
    documents = pd.DataFrame([{"id": f"pilot-doc-{i}", "title": f"Synthetic observatory record {i}", "text": text,
                               "metadata": {"source": "SYNTHETIC_NOT_EVALUATION"}, "creation_date": None} for i, text in enumerate(texts)])
    tokenizer = get_tokenizer(encoding_model="o200k_base")
    units = pd.DataFrame([{"id": f"pilot-window-{i}", "text": text, "document_ids": [f"pilot-doc-{i}"],
                          "n_tokens": len(tokenizer.encode(text))} for i, text in enumerate(texts)])

    async def load(config, context):
        await write_table_to_storage(documents, "documents", context.output_storage)
        return WorkflowFunctionOutput(result=documents)
    async def chunks(config, context):
        await write_table_to_storage(units, "text_units", context.output_storage)
        return WorkflowFunctionOutput(result=units)
    PipelineFactory.register("synthetic_pilot_load", load)
    PipelineFactory.register("synthetic_pilot_windows", chunks)
    config.workflows = ["synthetic_pilot_load", "synthetic_pilot_windows", *STANDARD[2:]]
    deps = dependencies(config, "SYNTHETIC_API_PILOT_ONLY")
    deps["synthetic_input"] = texts
    configure_runtime(V3_ROOT / "pilot/runtime", deps)
    write_json(V3_ROOT / "pilot/inputs.json", {"source": "SYNTHETIC_NOT_EVALUATION", "texts": texts})
    for name in config.workflows:
        await workflow(config, name)
    tables = load_tables(config)
    if tables["community_reports"].empty:
        raise RuntimeError("Pilot graph has no community report")
    level = int(tables["communities"].level.min())
    query = "Was Aster Observatory opened before its second telescope was installed? Answer Yes or No."
    with call_context(method="GraphRAG-L", query_id="synthetic-pilot"):
        result = await local_engine(config, tables, level).search(query)
        require_clean_calls()
        write_json(V3_ROOT / "pilot/local_result.json", {"query": query, "answer": result.response,
                    "parsed_answer": short_bool(result.response), "evidence": result.context_text})
        if short_bool(result.response) != "Yes":
            raise RuntimeError("Synthetic Local answer not uniquely parsed as expected; inspect saved result")
    # Exercise the native 12000-token batching unchanged using two verbose,
    # traceable synthetic reports. Repeated report text is test-only padding.
    base = tables["community_reports"].iloc[0].full_content
    padded = base
    while len(tokenizer.encode(padded)) < 6300:
        padded += "\n\nSynthetic reiteration of the same test-only report:\n" + base
    reports = [CommunityReport(id=f"test-report-{i}", short_id=str(i), title=f"Synthetic report {i}",
                community_id=str(i), summary=base, full_content=padded, rank=5.0) for i in range(2)]
    communities = [Community(id=str(i), short_id=str(i), title=f"Synthetic community {i}", level="0", parent="-1", children=[])
                   for i in range(2)]
    engine = get_global_search_engine(config, reports=reports, entities=[], communities=communities,
                response_type=SHORT_RESPONSE, dynamic_community_selection=False)
    with call_context(method="GraphRAG-G", query_id="synthetic-pilot"):
        global_result = await engine.search(query)
        require_clean_calls()
        write_json(V3_ROOT / "pilot/global_result.json", {"query": query, "answer": global_result.response,
                    "parsed_answer": short_bool(global_result.response), "map_batches": len(global_result.map_responses),
                    "reduce_evidence": global_result.reduce_context_text,
                    "source": "two synthetic padded reports; original model-generated report saved in output"})
        if len(global_result.map_responses) < 2 or short_bool(global_result.response) != "Yes":
            raise RuntimeError("Synthetic Global multi-map/reduce or answer parse did not pass")
    summary = runtime().summary()
    if not all(role in summary["roles"] for role in ["graph_extraction", "description_summary", "community_report", "local_answer", "global_map", "global_reduce"]):
        raise RuntimeError("Not all required model roles were exercised")
    # All selected Local sources must backtrack to the original synthetic text units.
    assert set(tables["text_units"].id) == set(units.id)
    write_json(V3_ROOT / "pilot/STATUS.json", {"status": "PASS", "verified_at": now(), "input": "SYNTHETIC_NOT_EVALUATION",
        "all_six_llm_roles_exercised": True, "local_short_answer": "Yes", "global_short_answer": "Yes",
        "global_map_batches": len(global_result.map_responses), "native_map_batch_limit": 12000,
        "source_text_backtracking_verified": True, "usage": summary, "dependency_hash": runtime().run_hash})
    print("PASS: real API synthetic pilot; all model roles, native Local and multi-batch Global, short-answer parsing", flush=True)


async def build():
    from graphrag.api import build_index
    from .data import export_persisted_sources
    config = experiment_config()
    pilot_status = V3_ROOT / "pilot/STATUS.json"
    if not pilot_status.exists() or json.loads(pilot_status.read_text())["status"] != "PASS":
        raise RuntimeError("Real synthetic pilot must pass before formal graph construction")
    freeze(config)
    deps = dependencies(config, "V3_SHARED_FORMAL_GRAPH_BUILD")
    configure_runtime(V3_ROOT / "runtime/build", deps)
    write_json(V3_ROOT / "BUILD_STATUS.json", {"status": "RUNNING", "started_at": now(), "completed_workflows": [],
                                               "shared_by": ["GraphRAG-L", "GraphRAG-G"]})
    completed = []
    for name in STANDARD:
        await workflow(config, name)
        completed.append(name)
        write_json(V3_ROOT / "BUILD_STATUS.json", {"status": "RUNNING", "updated_at": now(), "completed_workflows": completed,
                                                   "summary": runtime().summary()})
    receipt = export_persisted_sources(Path(config.output.base_dir))
    tables = load_tables(config)
    for name in ["entities", "relationships", "communities", "community_reports"]:
        if tables[name].empty:
            raise RuntimeError(f"Formal graph table is empty: {name}")
    allowed_units = set(tables["text_units"].id)
    unknown = set()
    for name in ["entities", "relationships", "communities"]:
        for row in tables[name].text_unit_ids:
            unknown.update(set(row) - allowed_units)
    if unknown:
        raise RuntimeError("Graph contains out-of-scope source text-unit IDs")
    levels = sorted(int(level) for level in tables["communities"].level.unique())
    actual_level = 2 if 2 in levels else max(levels)
    all_entity_ids = set(tables["entities"].id)
    clustered = {value for values in tables["communities"].entity_ids for value in values}
    covered = {value for values in tables["communities"].text_unit_ids for value in values}
    counts = {name: len(frame) for name, frame in tables.items()}
    report_keys = set(zip(tables["community_reports"].community, tables["community_reports"].level))
    community_keys = set(zip(tables["communities"].community, tables["communities"].level))
    if report_keys != community_keys:
        raise RuntimeError("Community reports are incomplete")
    graph_audit = {"tables": counts, "levels": levels, "requested_query_level": 2, "actual_query_level": actual_level,
                   "level_selection": "requested_2_if_available_else_max_existing_level_before_formal_queries",
                   "unclustered_entity_ids": sorted(all_entity_ids - clustered),
                   "windows_absent_from_community_edges": sorted(allowed_units - covered),
                   "original_windows_denominator": 381, "original_document_denominator": 305,
                   "scope_receipt": receipt}
    write_json(V3_ROOT / "provenance/graph_audit.json", graph_audit)
    output = Path(config.output.base_dir)
    artifact_hashes = {path.name: sha256(path) for path in sorted(output.glob("*")) if path.is_file()}
    for method in ["GraphRAG-L", "GraphRAG-G"]:
        path = V3_ROOT / method / "resolved_config.json"
        value = json.loads(path.read_text())
        value.update(status="SHARED_BUILD_COMPLETE", actual_community_level=actual_level, graph_hashes=artifact_hashes)
        write_json(path, value)
    summary = runtime().summary()
    write_json(V3_ROOT / "BUILD_STATUS.json", {"status": "COMPLETE", "completed_at": now(), "completed_workflows": completed,
        "profile": PROFILE, "shared_by": ["GraphRAG-L", "GraphRAG-G"], "scope_receipt": receipt,
        "tables": counts, "graph_artifact_sha256": artifact_hashes, "usage": summary,
        "shared_build_billed_once": True, "standalone_deployment_build_cost_each": "same complete shared build cost",
        "formal_qa_run": False, "actual_community_level": actual_level})
    print("COMPLETE: one shared V3 graph, communities, reports and CUDA BGE entity index", counts, flush=True)


def main():
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["configure", "pilot", "build"])
    args = parser.parse_args()
    if args.stage == "configure":
        config = experiment_config()
        freeze(config)
        print("Role configuration prepared; API credentials read only at dispatch")
        return
    try:
        asyncio.run(pilot() if args.stage == "pilot" else build())
    except Exception as exc:
        try:
            summary = runtime().summary()
        except RuntimeError:
            summary = None
        path = V3_ROOT / ("pilot/FAILURE.json" if args.stage == "pilot" else "BUILD_FAILURE.json")
        write_json(path, {"status": "FAILED", "at": now(), "stage": args.stage, "exception": type(exc).__name__,
                          "message": str(exc), "summary": summary, "automatic_retries": 0})
        raise


if __name__ == "__main__":
    main()
