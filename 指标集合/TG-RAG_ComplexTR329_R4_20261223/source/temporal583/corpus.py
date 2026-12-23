"""Input whitelist and lossless fixed-window adapter."""
import json
from collections import Counter, defaultdict

import tiktoken

from .materials import RUN, check, digest


def rows(name, fields):
    with (RUN / "input" / name).open(encoding="utf-8-sig") as stream:
        for line in stream:
            row = json.loads(line)
            check(set(row) == set(fields.split()), f"Unexpected schema in {name}")
            yield row


def questions():
    items = list(rows("queries.jsonl", "query_id question_id question"))
    check(len(items) == len({q["query_id"] for q in items}) == 583, "Question count")
    check(all(q["question"].strip() for q in items), "Empty question")
    return items


def load_corpus(expected):
    enc = tiktoken.get_encoding("o200k_base")

    def count(text):
        return len(enc.encode(text, disallowed_special=()))

    docs, chunks = {}, {}
    groups = defaultdict(list)
    for row in rows("documents.jsonl", "document_id text metadata title text_sha256"):
        did = row["document_id"]
        check(did not in docs and digest(row["text"].encode()) == row["text_sha256"], did)
        docs[did] = dict(doc=row["text"], title=row["title"], metadata=row["metadata"],
                         document_id=did, text_sha256=row["text_sha256"])
    for w in rows("windows.jsonl", "chunk_id document_id start end source_window text"):
        cid, did = w["chunk_id"], w["document_id"]
        start, end = w["start"], w["end"]
        text = docs[did]["doc"]
        check(cid not in chunks and 0 <= start < end <= len(text), cid)
        check(text[start:end] == w["text"], cid)
        chunks[cid] = dict(chunk_id=cid, full_doc_id=did, document_id=did,
                           chunk_order_index=w["source_window"], source_window=w["source_window"],
                           start=start, end=end, content=w["text"], tokens=count(w["text"]))
        groups[did].append(cid)
    check(set(groups) == set(docs), "Missing document windows")
    overlaps = Counter()
    for did, ids in groups.items():
        ids.sort(key=lambda cid: chunks[cid]["start"])
        text, end = docs[did]["doc"], 0
        for index, cid in enumerate(ids):
            c = chunks[cid]
            check(c["start"] <= end < c["end"] and c["source_window"] == index, cid)
            if index:
                overlaps[str(count(text[c["start"]:end]))] += 1
            end = c["end"]
        check(end == len(text), did)
        docs[did]["chunk_ids"] = ids
    sizes = [c["tokens"] for c in chunks.values()]
    stats = dict(documents=len(docs), windows=len(chunks), max_window_tokens=max(sizes),
                 summed_window_tokens=sum(sizes), overlap_token_counts=dict(overlaps),
                 full_document_coverage_verified=True)
    check(all(expected[k] == v for k, v in stats.items()), str(stats))
    stats["categories"] = dict(Counter(d["metadata"].get("category", "unknown") for d in docs.values()))
    return docs, chunks, stats


async def verify_storage(graph, docs, chunks):
    for store, expected in ((graph.full_docs, docs), (graph.text_chunks, chunks)):
        check(set(await store.all_keys()) == set(expected), "Unexpected storage keys")
        for key, value in expected.items():
            check(await store.get_by_id(key) == value, f"Reload failed at {key}")
