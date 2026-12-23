"""Reproducible offline acceptance tests. Never load credentials or contact providers."""
import asyncio
import json
import os
import sys
from contextlib import AsyncExitStack
from dataclasses import asdict
from unittest.mock import AsyncMock, patch
from uuid import uuid4

import httpx
import numpy as np
import yaml

from .materials import RUN, ROOT, validate, check, digest, save, sha


def deny_labels(event, args):
    if event == "open" and isinstance(args[0], (str, bytes)):
        path = os.fsdecode(args[0]).replace("\\", "/").lower()
        source_init = (ROOT / "tgrag/src/evaluation/__init__.py").as_posix().lower()
        if path != source_init and ("evaluation" in path.split("/") or "_labels.jsonl" in path):
            raise PermissionError("Evaluation files not available to preflight")
    # Windows asyncio uses a loopback socket pair for its internal wake-up pipe.
    if event == "socket.connect" and args[1][0] not in ("127.0.0.1", "::1"):
        raise PermissionError("Offline only")


sys.addaudithook(deny_labels)
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TEMPORAL_RAG_ENABLE_SEASONAL_MATCHING"] = "0"

from tgrag.src.core import building, querying
from tgrag.src import temporal_graphrag as native
from tgrag.src.config.prompts import get_prompts
from tgrag.src.core.types import QueryParam
from .corpus import load_corpus, questions, verify_storage
from .runtime import TEMPLATES, local_bge, completion, create_graph, ask, insert_corpus


async def check_build(graph, docs, chunks):
    async def capture(data, **kwargs):
        check(data == chunks, "Changed windows at extraction")
        return kwargs["knwoledge_graph_inst"], [], []

    with patch.object(native, "get_chunks", side_effect=AssertionError("Rechunking")), \
         patch.object(graph, "entity_extraction_func", capture), \
         patch.object(graph, "building_temporal_hierarchy_func", AsyncMock()), \
         patch.object(native, "generate_temporal_report", AsyncMock()) as reports:
        await insert_corpus(graph, docs, chunks)
        reports.assert_awaited_once()
    await verify_storage(graph, docs, chunks)
    check(graph.entity_extract_max_gleaning == 0 and not graph.enable_incremental
          and graph.enable_community_summary and graph.addon_params["build_attempts"] == 1,
          "Unexpected build configuration")
    check(graph.chunk_entity_relation_graph.is_directed is False
          and graph.temporal_hierarchy_graph.is_directed is True, "Missing graph layer")
    config = asdict(graph)
    cid = next(iter(chunks))
    await building.extract_entities({cid: chunks[cid]}, graph.chunk_entity_relation_graph,
                                    None, None, None, config)
    summary = await building.handle_entity_relation_summary("Test", " test" * 550, config)
    check(summary == "offline summary", "Summary routing")
    hierarchy = {"2023": {"level": 0, "name": "2023", "sub_communities": []}}
    with patch.object(graph.temporal_hierarchy_graph, "temporal_hierarchy", return_value=hierarchy), \
         patch.object(building, "_pack_single_timestamp_describe", return_value="offline fixture"):
        await building.generate_temporal_report(graph.community_reports, graph.temporal_hierarchy_graph,
                                                graph.chunk_entity_relation_graph, config)


async def check_query(graph, cfg, folder, chunks):
    item = dict(query_id="offline_probe", question="Which company announced an event in 2023?")
    expected = QueryParam.from_config(cfg["methods"]["TG-RAG"])
    official = yaml.safe_load((ROOT / "tgrag/configs/config.yaml").read_text(encoding="utf-8"))
    check(QueryParam.from_config(official["querying"]) == expected, "CLI and native params diverge")
    check((expected.mode, expected.top_k, expected.seed_node_method, expected.sub_graph,
           expected.mix_relation, expected.use_enhanced_retrieval, expected.response_type,
           expected.local_max_token_for_text_unit, expected.local_max_token_for_local_context,
           expected.local_max_token_for_community_report, expected.global_max_token_for_community_report)
          == ("local", 50, "relations", True, False, False, "Multiple Paragraphs", 4000, 6000,
              2000, 16384), "Unexpected query parameters")
    check(graph.relations_vdb._enhance_query_for_semantic_matching(item["question"]) == item["question"],
          "Unexpected query expansion")
    graph._temporal_hierarchy = {"2023": {"level": 0, "sub_communities": ["2023-Q1"]},
                                 "2023-Q1": {"level": 1, "sub_communities": []}}
    cid = next(iter(chunks))
    kg = graph.chunk_entity_relation_graph
    await kg.upsert_node("A", {})
    await kg.upsert_node("B", {})
    await kg.upsert_edge("A", "B", {"source_id": {"2023-Q1": cid}})
    relations = [dict(entity_name="X_Y_2022", similarity=0.95),
                 dict(entity_name="A_B_2023-Q1", similarity=0.85)]
    with patch.object(graph.relations_vdb, "query", return_value=relations) as search, \
         patch.object(kg, "get_top_pagerank_nodes", wraps=kg.get_top_pagerank_nodes) as ppr, \
         patch.object(querying, "_supplemental_evidence_retrieval") as extra, \
         patch.object(querying, "_retrieve_chunks_with_ppr_algorithm",
                      wraps=querying._retrieve_chunks_with_ppr_algorithm) as retrieve:
        answer, details = await ask(graph, cfg, item, folder / "query_params.jsonl")
        check(retrieve.await_args.args[5] == expected, "Wrong parameters at native PPR")
        search.assert_awaited_once_with(item["question"], top_k=150)
        extra.assert_not_awaited()
        args = ppr.await_args.kwargs
        check(set(args["personalization_nodes"]) == {"A", "B"} and args["top_k"] == 100,
              "Time filtering / PPR failed")
        check(answer == "offline answer" and details["text_units"] == 1, "Missing test source")
    return dict(query_param=asdict(expected), relation_candidates=150, ppr_nodes_limit=100,
                seed_nodes=sorted(args["personalization_nodes"]), excluded_year=2022,
                delivered_chunk=cid, supplemental_calls=0)


async def main(folder):
    cfg, expected = validate(folder)
    output = folder / ("offline_" + uuid4().hex[:10])
    output.mkdir()
    docs, chunks, stats = load_corpus(expected)
    stats["questions"] = len(questions())
    check(stats["questions"] == expected["questions"], "Question mismatch")
    spec = cfg["common"]["model_roles"]["embedding"]
    embed, hashes = local_bge(spec)
    sample = "A company announced an event in 2023."
    vectors = await embed([sample, sample])
    delta = float(np.max(np.abs(vectors[0] - vectors[1])))
    check(vectors.shape == (2, 1024) and vectors.dtype == np.float32 and
          np.allclose(np.linalg.norm(vectors, axis=1), 1) and delta <= 1e-6, "BGE parity")
    try:
        await embed([" test" * 8200])
    except ValueError as err:
        check("BGE limit" in str(err), str(err))
    else:
        raise AssertionError("Long embedding input accepted")

    fixture = [
        '("entity"<|>"A"<|>"company"<|>"test")<|COMPLETE|>',
        "offline summary",
        json.dumps(dict(title="offline", summary="test", rating=1, rating_explanation="test", findings=[])),
        '("entity"<|>"at"<|>"2023"<|>"year")<|COMPLETE|>',
        '("granularity"<|>"year")<|COMPLETE|>',
        "offline answer",
    ]
    captured = []

    def receive(request):
        check("authorization" not in request.headers, "Credential in mock")
        body = json.loads(request.content)
        captured.append((str(request.url), body, digest(request.content)))
        choice = dict(message=dict(content=fixture[len(captured)-1]), finish_reason="stop")
        return httpx.Response(200, json=dict(model="offline-mock", choices=[choice]))

    ledger = output / "mock_http.jsonl"
    storage = output / "source_kv"
    async with AsyncExitStack() as stack:
        for stage in ("build", "online"):
            call, client = completion(cfg["common"], stage, ledger, transport=httpx.MockTransport(receive))
            await stack.enter_async_context(client)
            graph = create_graph(cfg, storage, embed, call)
            if stage == "build":
                await check_build(graph, docs, chunks)
            else:
                await verify_storage(graph, docs, chunks)
                query = await check_query(graph, cfg, output, chunks)
    records = [json.loads(line) for line in ledger.read_text(encoding="utf-8").splitlines()]
    sent = [r for r in records if r["event"] == "prepared"]
    check(len(captured) == len(sent) == 6 and len(records) == 12, "Unexpected request count")
    check([r["template"] for r in sent] == [*TEMPLATES["build"], *TEMPLATES["online"]], "Template order")
    for i, (row, wire) in enumerate(zip(sent, captured)):
        url, body, checksum = wire
        stage = "build" if i < 3 else "online"
        check(body == row["body"] and checksum == row["body_sha256"] and row["url"] == url
              and url == cfg["common"]["model_roles"][stage]["chat_completions_url"], "Wire mismatch")
        check(body["reasoning_effort"] == "low" and body["n"] == 1 and body["stream"] is False,
              "Unexpected common fields")
        if stage == "build":
            check(body["model"] == "glm-5.3-flash" and body["thinking"] == {"type": "enabled"}
                  and body["max_tokens"] == 65536 and "max_completion_tokens" not in body, "GLM wire")
        else:
            check(body["model"] == "gpt-5.6-terra" and not set(body).intersection(
                {"max_tokens", "temperature", "top_p", "thinking"}) and
                body["max_completion_tokens"] == (65536 if i == 5 else 32768), "Terra wire")
    source = chunks[query["delivered_chunk"]]["content"]
    entities = get_prompts()["DEFAULT_ENTITY_TYPES"]
    extraction = sent[0]["body"]["messages"][0]["content"]
    check(source in extraction and ",".join(entities) in extraction, "Extraction content mismatch")
    check(source in sent[-1]["body"]["messages"][0]["content"], "Answer evidence missing")
    report = dict(status="PASS", freeze=folder.name, scope="offline wiring only",
                  remote_calls=0, mock_http_requests=len(captured), data=stats,
                  storage_sha256={p.name: sha(p) for p in storage.glob("kv_store_*.json")},
                  query=query, entity_types=entities, bge_hashes=hashes, embedding="CPU FP32 CLS L2",
                  bge_max_abs_difference=delta, bge_atol=1e-6,
                  long_input_rejected=True, source_reload_exact=True, evaluation_blocked=True,
                  templates={r["template"]: r["template_sha256"] for r in sent},
                  method=cfg["methods"]["TG-RAG"], ledger_sha256=sha(ledger))
    save(output / "report.json", report)
    print("PASS", output, stats, flush=True)


if __name__ == "__main__":
    asyncio.run(main(RUN / sys.argv[1]))
