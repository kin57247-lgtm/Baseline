"""Supply the bundled windows in place of GraphRAG's chunker."""
from collections import defaultdict
from hashlib import sha256

import pandas as pd
import tiktoken

from .common import INPUT, require, rows, validate_source

STEP = "ect_fixed_windows"


def load_tables():
    for name in ("documents.jsonl", "windows.jsonl"):
        validate_source(INPUT / name)
    docs, windows = (rows(INPUT / name) for name in ("documents.jsonl", "windows.jsonl"))
    texts = {d["document_id"]: d["text"] for d in docs}
    require(len(texts) == len(docs) == 384, "document count/IDs")
    require(len({w["chunk_id"] for w in windows}) == len(windows) == 697, "window count/IDs")
    for doc in docs:
        require(sha256(doc["text"].encode()).hexdigest() == doc["text_sha256"], doc["document_id"])

    enc = tiktoken.get_encoding("o200k_base")
    grouped = defaultdict(list)
    units, mapping = [], []
    for w in windows:
        did, cid, text = w["document_id"], w["chunk_id"], w["text"]
        a, b = w["start"], w["end"]
        require(0 <= a < b <= len(texts[did]) and text == texts[did][a:b], cid)
        count = len(enc.encode_ordinary(text))
        require(0 < count <= 3000, cid)
        units.append(dict(id=cid, document_ids=[did], text=text, n_tokens=count))
        grouped[did].append(w)
        mapping.append(dict(document_id=did, chunk_id=cid, start=a, end=b,
                            source_window=len(grouped[did])-1, n_tokens=count,
                            text_sha256=sha256(text.encode()).hexdigest()))
    require(set(grouped) == set(texts), "uncovered documents")
    for did, group in grouped.items():
        end = 0
        for i, w in enumerate(sorted(group, key=lambda w: w["start"])):
            start = w["start"]
            require(start <= end < w["end"], w["chunk_id"])
            require(i == 0 or start < end, f"missing overlap: {did}")
            end = w["end"]
        require(end == len(texts[did]), f"uncovered end: {did}")

    documents = pd.DataFrame([dict(id=d["document_id"], text=d["text"], title=d["title"],
                                   creation_date=None, metadata=d["metadata"]) for d in docs])
    return documents, pd.DataFrame(units), mapping


async def fixed_workflow(config, context):
    from graphrag.index.typing.workflow import WorkflowFunctionOutput
    from graphrag.utils.storage import load_table_from_storage, write_table_to_storage
    actual = await load_table_from_storage("documents", context.output_storage)
    docs, units, _ = load_tables()
    pd.testing.assert_frame_equal(actual[docs.columns], docs, check_dtype=False)
    context.stats.num_documents = len(docs)
    await write_table_to_storage(units, "text_units", context.output_storage)
    return WorkflowFunctionOutput(result=units)


def register_standard():
    """Set config.workflows to the returned list and pass load_tables()[0] to build_index."""
    from graphrag.config.enums import IndexingMethod
    from graphrag.index.workflows.factory import PipelineFactory
    steps = list(PipelineFactory.pipelines[IndexingMethod.Standard])
    require(steps[:3] == ["load_input_documents", "create_base_text_units",
                          "create_final_documents"], "Unexpected upstream workflow")
    PipelineFactory.register(STEP, fixed_workflow)
    steps[1] = STEP
    return steps
