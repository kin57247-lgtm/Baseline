import asyncio
from pathlib import Path
import time

from lightrag import LightRAG
from lightrag.operate import _get_cached_extraction_results, _rebuild_from_extraction_result

from experiments.ectqa import build, config
from experiments.ectqa.config import LEDGER, log


MISSING_CHUNK = "chunk-fdb2a4f08b7c0dd77e7511ba1d41472b"
GPT_REQUEST_ID = "dc8a6cc58d05672a6ddd9a842a2eae9bdefe4aa2317acbffef5af43692548ca1"


async def main():
    rag = LightRAG(**build.arguments(build.forbidden))
    await rag.initialize_storages()
    try:
        cached, chunk_data = await _get_cached_extraction_results(
            rag.llm_response_cache,
            {MISSING_CHUNK},
            text_chunks_storage=rag.text_chunks,
        )
        receipt = log.read(LEDGER / "requests" / f"{GPT_REQUEST_ID}.json")["receipt"]
        extraction_result = receipt["choices"][0]["message"]["content"]
        entities, relationships = await _rebuild_from_extraction_result(
            text_chunks_storage=rag.text_chunks,
            chunk_id=MISSING_CHUNK,
            extraction_result=extraction_result,
            timestamp=int(time.time()),
            chunk_data=chunk_data.get(MISSING_CHUNK),
        )
        entity_rows = await rag.entity_chunks.get_by_ids(sorted(entities))
        relation_keys = [f"{src}<SEP>{tgt}" for src, tgt in sorted(relationships)]
        relation_rows = await rag.relation_chunks.get_by_ids(relation_keys)
        present_entities = 0
        for name in entities:
            present_entities += (await rag.chunk_entity_relation_graph.get_node(name)) is not None
        print({
            "cached_extractions": len(cached.get(MISSING_CHUNK, [])),
            "extracted_entities": len(entities),
            "extracted_relations": len(relationships),
            "entities_present_in_graph": present_entities,
            "entity_rows_without_chunk": sum(not row or MISSING_CHUNK not in row.get("chunk_ids", []) for row in entity_rows),
            "relation_rows_without_chunk": sum(not row or MISSING_CHUNK not in row.get("chunk_ids", []) for row in relation_rows),
        }, flush=True)
    finally:
        await rag.finalize_storages()


if __name__ == "__main__":
    asyncio.run(main())
