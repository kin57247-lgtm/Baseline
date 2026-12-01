"""Read the prepared stage-specific files without accessing raw questions/gold."""

import hashlib
import json
from pathlib import Path

from .config import InputPaths


def _jsonl(path):
    with Path(path).open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def load_build_inputs(documents=None, public_metadata=None):
    """Return untouched articles and separately stored public metadata."""
    paths = InputPaths()
    documents = _jsonl(documents if documents is not None else paths.documents)
    metadata_rows = _jsonl(public_metadata if public_metadata is not None else paths.public_metadata)
    if len(documents) != 609 or len(metadata_rows) != 609:
        raise ValueError("FullCorpus609 requires 609 articles and 609 metadata rows")
    metadata = {}
    expected_fields = {"doc_id", "corpus_index", "url", "body", "body_sha256"}
    forbidden = {"query", "question", "question_id", "answer", "evidence_list", "reference_documents"}
    for row in metadata_rows:
        if forbidden.intersection(row):
            raise ValueError("Question/gold fields are forbidden in public metadata")
        if row["doc_id"] in metadata:
            raise ValueError("Duplicate public metadata doc_id")
        metadata[row["doc_id"]] = row
    seen_ids, seen_urls, seen_indices = set(), set(), set()
    for doc in documents:
        if set(doc) != expected_fields:
            raise ValueError("Unexpected build fields; use prepared documents.jsonl")
        index = doc["corpus_index"]
        if type(index) is not int or doc["doc_id"] != f"corpus_{index:06d}":
            raise ValueError("Invalid original corpus row mapping")
        if doc["doc_id"] in seen_ids or index in seen_indices or doc["url"] in seen_urls:
            raise ValueError("Duplicate document identity")
        seen_ids.add(doc["doc_id"])
        seen_indices.add(index)
        seen_urls.add(doc["url"])
        body_hash = hashlib.sha256(doc["body"].encode("utf-8")).hexdigest()
        public = metadata[doc["doc_id"]]
        if doc["body_sha256"] != body_hash or any(
            public[key] != doc[key] for key in ("doc_id", "corpus_index", "url", "body_sha256")
        ) or public["body_codepoints"] != len(doc["body"]):
            raise ValueError("Original article/public metadata integrity mismatch")
    if seen_indices != set(range(609)) or set(metadata) != seen_ids:
        raise ValueError("Original corpus row coverage mismatch")
    return documents, metadata


def load_online_queries(queries=None):
    """Return only original IDs and queries; no scoring inputs are opened."""
    rows = _jsonl(queries if queries is not None else InputPaths().queries)
    if len(rows) != 583:
        raise ValueError("Require all 583 temporal queries")
    seen_ids, seen_queries = set(), set()
    for row in rows:
        if set(row) != {"question_id", "query"}:
            raise ValueError("Online inputs must contain only question_id and query")
        index = row["question_id"]
        if (type(index) is not int or not 0 <= index < 2556
                or not isinstance(row["query"], str) or not row["query"].strip()):
            raise ValueError("Invalid original question row or query")
        if index in seen_ids or row["query"] in seen_queries:
            raise ValueError("Duplicate temporal query identity")
        seen_ids.add(index)
        seen_queries.add(row["query"])
    return rows
