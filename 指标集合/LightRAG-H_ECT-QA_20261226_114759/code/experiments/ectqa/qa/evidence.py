"""Record native hybrid lists and rendered spans without modifying retrieval."""
import hashlib
import json
from contextlib import contextmanager
from unittest.mock import patch

from .. import config as c
from ..config import check, log
from ...complextr329 import observe
from lightrag import operate
from lightrag.utils import make_relation_chunk_key, render_chunks_context_text


class Sources:
    def __init__(self, graph):
        keys = ("document_id", "chunk_id", "start", "end", "source_sha256")
        self.windows = {w["native_id"]: {k: w[k] for k in keys}
                        for w in c.rows(graph / "windows.jsonl")}
        check(len(self.windows) == 697, "Incomplete window mapping")
        self.tables = {
            kind: log.read(graph / "storage" / c.NS / f"kv_store_{kind}_chunks.json")
            for kind in ("entity", "relation")
        }

    def unit(self, kind, key, rank, score=None):
        ids = [key] if kind == "chunk" else self.tables[kind].get(key, {}).get("chunk_ids", [])
        unit = dict(kind=kind, unit_id=self.windows[key]["chunk_id"] if kind == "chunk"
                    else kind + ":" + key, rank=rank, score=score,
                    sources=[self.windows[x] for x in ids])
        if not ids:
            unit["unmapped_reason"] = "No native chunk mapping"
        return unit


def spans(context, entries):
    delivered = []
    end = 0
    for unit, text in entries:
        start = context.index(text, end)
        end = start + len(text)
        delivered.append(dict(unit, rank=len(delivered) + 1, text=text,
                              context_start=start, context_end=end))
    return delivered


@contextmanager
def capture(rag, session, sources, trace):
    trace.update(ranked=[], spans=[], ranking="Separate native entity, relation and chunk lists "
                 "in stage order. No cross-list scores. Scores are direct vector hits only.")
    with observe.observe(rag, session, sources.windows, trace):
        truncate = operate._apply_token_truncation
        render = operate._build_context_str
        references = operate.generate_reference_list_from_chunks
        kept = []

        def record_refs(rows):
            refs, chunks = references(rows)
            kept.extend(chunks)
            trace["references"] = refs
            return refs, chunks

        async def record_rank(search, *args, **kwargs):
            ranked = trace["ranked"]
            for group, kind, key in (
                ("entities", "entity", lambda r: r["entity_name"]),
                ("relations", "relation", lambda r: make_relation_chunk_key(*observe.edge(r))),
            ):
                scores = {key(r): r.get("distance") for r in trace["native"].get(group, [])}
                for i, row in enumerate(search["final_" + group], 1):
                    name = key(row)
                    ranked.append(dict(sources.unit(kind, name, len(ranked) + 1, scores.get(name)),
                                       list_rank=i))
            return await truncate(search, *args, **kwargs)

        async def record_context(**kwargs):
            ranked = trace["ranked"]
            for i, chunk in enumerate(kwargs["merged_chunks"], 1):
                ranked.append(dict(sources.unit("chunk", chunk["chunk_id"], len(ranked) + 1),
                                   list_rank=i))
            trace["chunk_tracking"] = kwargs.get("chunk_tracking")
            result = await render(**kwargs)
            entries = []
            for row in kwargs["entities_context"]:
                entries.append((sources.unit("entity", row["entity"], 0),
                                json.dumps(row, ensure_ascii=False)))
            for row in kwargs["relations_context"]:
                key = make_relation_chunk_key(row["entity1"], row["entity2"])
                entries.append((sources.unit("relation", key, 0), json.dumps(row, ensure_ascii=False)))
            for row in kept:
                entries.append((sources.unit("chunk", row["chunk_id"], 0),
                                render_chunks_context_text([row])))
            trace["spans"] = spans(result[0], entries)
            return result

        with patch.object(operate, "_apply_token_truncation", record_rank), \
             patch.object(operate, "_build_context_str", record_context), \
             patch.object(operate, "generate_reference_list_from_chunks", record_refs):
            yield


def fields(session, trace):
    context = session.evidence if session.sent else ""
    delivered = trace["spans"] if session.sent else []
    return dict(answer_context=context, context_sha256=hashlib.sha256(context.encode()).hexdigest(),
                ranked=trace["ranked"], delivered=delivered,
                no_delivery_reason=None if delivered else "No answer request with evidence",
                ranked_reason=trace["ranking"] if trace["ranked"] else "No native candidates recorded",
                retrieval_success=bool(session.evidence))
