"""Read only the three public input files of the frozen ComplexTR329 handoff."""

import hashlib
import json
from pathlib import Path

DATASET = "ComplexTR329"
HANDOFF = Path(__file__).resolve().parents[1] / "Temporal583_ComplexTR329_基线补实验交接_20261207"
DATA = HANDOFF / "data" / "complextr112"
SHA256 = {
    "documents.jsonl": "59b8626309f45e5a1c273cd79856f9ac4d634bf3da10d697357dfa3bb534a52b",
    "windows.jsonl": "766124128b4adb912d84835cdb745664ca52764bd4bc5f086cfe1ffd00c7e899",
    "queries.jsonl": "da9201981ec0d4facb375939483bb6d42c6a06697842d8d0c661f01e6222b70c",
}


def _read(path: Path) -> list[dict]:
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != SHA256[path.name]:
        raise ValueError(f"Unexpected ComplexTR329 input digest: {path}")
    return [json.loads(line) for line in raw.splitlines() if line.strip()]


def load_corpus(path: Path) -> tuple[dict, dict]:
    documents = {row["document_id"]: row for row in _read(path.with_name("documents.jsonl"))}
    windows = {}
    for row in _read(path):
        doc = documents[row["document_id"]]
        if doc["text"][row["start"]:row["end"]] != row["text"]:
            raise ValueError(f"Incorrect source offsets: {row['chunk_id']}")
        windows[row["chunk_id"]] = {
            "content": row["text"],
            **{k: row[k] for k in ("document_id", "start", "end", "source_window")},
        }
    if len(documents) != 112 or len(windows) != 160:
        raise ValueError("Expected 112 documents and 160 fixed windows")
    return documents, windows


def load_queries(path: Path) -> list[dict]:
    rows = _read(path)
    if len(rows) != 329 or len({q["query_id"] for q in rows}) != 329:
        raise ValueError("Expected 329 unique query IDs")
    return [{"query_id": q["query_id"], "query": q["question"]} for q in rows]


def check_batch(config, step, rows):
    """Do not treat partial or failed API batches as successful pipeline output."""
    if step == "graph_construction":
        expected = list(load_corpus(config.get_contexts_file())[1])
        valid = [r.get("chunk_id") for r in rows if isinstance(r, dict)
                 and "error" not in r and isinstance(r.get("triples"), list)]
    elif step == "answer_generation_short":
        expected = [q["query_id"] for q in load_queries(config.get_questions_file())]
        valid = [r.get("query_id") for r in rows if isinstance(r, dict)
                 and isinstance(r.get("result"), str) and r["result"].strip()
                 and not r["result"].startswith("[Error]")]
    else:
        raise ValueError(f"Unknown API batch: {step}")
    if len(rows) != len(expected) or valid != expected:
        raise RuntimeError(f"{step}: incomplete or failed batch ({len(valid)}/{len(expected)} valid rows). "
                           "Inspect saved records before continuing. No automatic replay.")
