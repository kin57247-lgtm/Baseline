import asyncio
from pathlib import Path
import shutil
from datetime import datetime

import httpx2
from filelock import FileLock
from lightrag import LightRAG
from lightrag.lightrag import get_namespace_data, get_namespace_lock
from lightrag.operate import _rebuild_from_extraction_result, merge_nodes_and_edges

from experiments.ectqa import build, config
from experiments.ectqa.config import LEDGER, RUN, log
from experiments.ectqa.transport import Journal, credentials


GPT_REQUEST_ID = "dc8a6cc58d05672a6ddd9a842a2eae9bdefe4aa2317acbffef5af43692548ca1"
CHUNK_ID = "chunk-fdb2a4f08b7c0dd77e7511ba1d41472b"
DOCUMENT_ID = "ectqa:EPD:2022:q1"


async def main():
    run_state = log.read(RUN / "run.json")
    dependency = run_state["dependency"]
    graph_dir = RUN / "provenance" / "shared_graph"
    store_dir = graph_dir / "storage" / config.NS
    backup = RUN / "recovery_backups" / datetime.now().strftime("%Y%m%d_%H%M%S")
    backup.mkdir(parents=True, exist_ok=False)
    for name in (
        "graph_chunk_entity_relation.graphml",
        "kv_store_entity_chunks.json",
        "kv_store_relation_chunks.json",
        "kv_store_full_entities.json",
        "kv_store_full_relations.json",
        "vdb_entities.json",
        "vdb_relationships.json",
    ):
        shutil.copy2(store_dir / name, backup / name)

    refusal = log.read(LEDGER / "requests" / "9215fd6c58815f728b011c89b88a3c667c140a2b52a8cd89671f3c9ce9e0d49b.json")
    gpt_row = log.read(LEDGER / "requests" / f"{GPT_REQUEST_ID}.json")
    if gpt_row.get("status") != "OK" or gpt_row.get("construction_refusal") != refusal["request_id"]:
        raise RuntimeError("GPT receipt is not linked to the saved GLM refusal")
    content = gpt_row["receipt"]["choices"][0]["message"]["content"]

    connection = credentials(False)
    with FileLock(RUN / "stage.lock", timeout=0), httpx2.Client(
        transport=httpx2.HTTPTransport(retries=0), timeout=600, follow_redirects=False
    ) as client:
        journal = Journal(LEDGER, dependency, connection, client)
        adapter = build.Adapter(journal)
        adapter.doc = DOCUMENT_ID
        documents, groups = config.corpus()
        adapter.windows = groups[DOCUMENT_ID]
        rag = LightRAG(**build.arguments(adapter.invoke))
        await rag.initialize_storages()
        try:
            chunk = await rag.text_chunks.get_by_id(CHUNK_ID)
            if not chunk:
                raise RuntimeError("Missing target text chunk")
            nodes, edges = await _rebuild_from_extraction_result(
                text_chunks_storage=rag.text_chunks,
                extraction_result=content,
                chunk_id=CHUNK_ID,
                timestamp=int(datetime.now().timestamp()),
                chunk_data=chunk,
            )
            if not nodes and not edges:
                raise RuntimeError("GPT receipt did not parse into graph records")
            await rag._union_doc_recovery_anchors(
                DOCUMENT_ID,
                nodes.keys(),
                edges.keys(),
            )
            pipeline_status = await get_namespace_data(
                "pipeline_status", workspace=rag.workspace
            )
            pipeline_status_lock = get_namespace_lock(
                "pipeline_status", workspace=rag.workspace
            )
            await merge_nodes_and_edges(
                [(nodes, edges)],
                rag.chunk_entity_relation_graph,
                rag.entities_vdb,
                rag.relationships_vdb,
                rag._build_global_config(),
                full_entities_storage=rag.full_entities,
                full_relations_storage=rag.full_relations,
                llm_response_cache=rag.llm_response_cache,
                entity_chunks_storage=rag.entity_chunks,
                relation_chunks_storage=rag.relation_chunks,
                pipeline_status=pipeline_status,
                pipeline_status_lock=pipeline_status_lock,
                file_path=chunk.get("file_path", DOCUMENT_ID),
            )
            await rag._insert_done(pipeline_status, pipeline_status_lock)
            print(
                f"merged {len(nodes)} entities and {len(edges)} relations; backup={backup}",
                flush=True,
            )
        finally:
            await rag.finalize_storages()


if __name__ == "__main__":
    asyncio.run(main())
