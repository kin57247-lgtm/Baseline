"""ComplexTR329 fixed-window input. No labels, per-query context or date injection."""
from collections import Counter, defaultdict
import json
import re

import tiktoken

from temporal583.materials import ROOT, check, digest, read, sha

RUN = ROOT / "runs" / "complextr329"
INPUTS = ("documents.jsonl", "windows.jsonl", "queries.jsonl")
FIELDS = {
    INPUTS[0]: {"document_id", "source_document_id", "title", "text", "text_sha256"},
    INPUTS[1]: {"chunk_id", "document_id", "start", "end", "source_window", "text"},
    INPUTS[2]: {"query_id", "question"},
}


def rows(folder, name):
    with (folder / "input" / name).open(encoding="utf-8-sig") as stream:
        for line in stream:
            row = json.loads(line)
            check(set(row) == FIELDS[name], f"Unexpected fields in {name}")
            yield row


def questions(folder):
    items = list(rows(folder, INPUTS[2]))
    check(len(items) == len({q["query_id"] for q in items}) == 329, "Question IDs")
    check(all(q["question"].strip() and q["query_id"] for q in items), "Empty question or ID")
    return items


def load_corpus(folder, expected):
    enc = tiktoken.get_encoding("o200k_base")

    def count(text):
        return len(enc.encode(text, disallowed_special=()))

    docs, chunks, by_doc = {}, {}, defaultdict(list)
    for row in rows(folder, INPUTS[0]):
        did = row["document_id"]
        check(did and did not in docs and digest(row["text"].encode()) == row["text_sha256"], did)
        docs[did] = dict(document_id=did, source_document_id=row["source_document_id"],
                         doc=row["text"], title=row["title"], text_sha256=row["text_sha256"],
                         metadata={})
    check(len({d["source_document_id"] for d in docs.values()}) == len(docs) == 112, "Source IDs")
    for w in rows(folder, INPUTS[1]):
        cid, did = w["chunk_id"], w["document_id"]
        check(did in docs and cid and cid not in chunks, f"Unexpected window {cid}")
        lo, hi, seq = w["start"], w["end"], w["source_window"]
        text = docs[did]["doc"]
        check(all(type(n) is int for n in (lo, hi, seq)), cid)
        check(0 <= lo < hi <= len(text) and w["text"] == text[lo:hi], cid)
        chunks[cid] = dict(chunk_id=cid, document_id=did, full_doc_id=did,
                           source_window=seq, chunk_order_index=seq, start=lo, end=hi,
                           content=w["text"], tokens=count(w["text"]))
        by_doc[did].append(cid)

    check(len(chunks) == 160 and by_doc.keys() == docs.keys(), "Missing windows")
    overlaps = Counter()
    for did, ids in by_doc.items():
        ids.sort(key=lambda cid: chunks[cid]["start"])
        doc, end = docs[did], 0
        for j, cid in enumerate(ids):
            w = chunks[cid]
            check(w["source_window"] == j and w["start"] <= end < w["end"], cid)
            if j:
                overlaps[str(count(doc["doc"][w["start"]:end]))] += 1
            end = w["end"]
        check(end == len(doc["doc"]), did)
        doc["chunk_ids"] = ids
    sizes = [w["tokens"] for w in chunks.values()]
    stats = dict(documents=len(docs), windows=len(chunks), max_window_tokens=max(sizes),
                 summed_window_tokens=sum(sizes), overlap_token_counts=dict(overlaps),
                 full_document_coverage_verified=True)
    check(all(expected[k] == val for k, val in stats.items()), f"Corpus drift: {stats}")
    return docs, chunks, stats


async def insert_corpus(graph, docs, chunks):
    """Call only with a fresh graph, never the acceptance-test KV directory."""
    check(len(docs) == 112 and len(chunks) == 160, "Expected ComplexTR329")
    await graph.ainsert(docs, fixed_chunks=chunks)


def validate(freeze, *, stage):
    """Validate staged files and adapter code before reuse. Build never opens queries."""
    check(stage in {"build", "online", "verify"}, stage)
    check(re.fullmatch(r"[a-f0-9]{16}", freeze), "Invalid freeze ID")
    folder = RUN / freeze
    lock = read(folder / "freeze.json")
    check(digest(json.dumps(lock, sort_keys=True).encode())[:16] == freeze, "Changed lock")
    check(lock["dataset"] == "ComplexTR329" and lock["method"] == "TG-RAG", "Wrong dataset")
    for name, expected in lock["source_sha256"].items():
        check(sha(ROOT / name) == expected, "Changed source: " + name)
    check({p.name for p in (folder / "input").iterdir()} == set(INPUTS), "Unexpected staged file")
    for name, expected in lock["files"].items():
        if stage == "build" and name == "input/queries.jsonl":
            continue
        check(sha(folder / name) == expected, "Changed staged file: " + name)
    cfg = read(folder / "baseline_config.json")
    check(cfg["common"]["automatic_retries"] == 0, "Retries must be disabled")
    if stage != "verify":
        report = read(folder / "report.json")
        check(report["status"] == "PASS" and report["freeze"] == freeze and
              report["freeze_sha256"] == sha(folder / "freeze.json"), "Missing matching preflight")
    return folder, cfg, lock["expected"]
