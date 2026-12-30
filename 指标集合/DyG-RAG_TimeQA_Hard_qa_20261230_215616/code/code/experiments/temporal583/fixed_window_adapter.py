"""Map supplied source windows into DyG-RAG chunk records without re-chunking."""

from __future__ import annotations

from typing import Any

import tiktoken


def to_dyg_records(documents: list[dict[str, Any]],
                   windows: list[dict[str, Any]]) -> tuple[dict[str, dict], dict[str, dict]]:
    """Return DyG full-document and text-chunk mappings with source provenance.

    This is a structural adapter only. It makes no model calls and does not
    build/update any DyG storage. Window text is passed through byte-for-byte
    at the Unicode string level without invoking the repository chunker.
    """
    docs_by_id = {doc["document_id"]: doc for doc in documents}
    tokenizer = tiktoken.get_encoding("o200k_base")
    full_docs: dict[str, dict] = {}
    for doc_id, doc in docs_by_id.items():
        full_docs[doc_id] = {
            "content": doc["text"],
            "document_id": doc_id,
            "title": doc.get("title", ""),
            "metadata": doc.get("metadata", {}),
            "source_text_sha256": doc.get("text_sha256"),
        }

    chunks: dict[str, dict] = {}
    for window in windows:
        window_id = window["chunk_id"]
        doc_id = window["document_id"]
        if doc_id not in docs_by_id:
            raise ValueError(f"Unknown source document for window {window_id}: {doc_id}")
        doc = docs_by_id[doc_id]
        start, end = window["start"], window["end"]
        if doc["text"][start:end] != window["text"]:
            raise ValueError(f"Source offset mismatch for fixed window {window_id}")
        chunks[window_id] = {
            "tokens": len(tokenizer.encode(window["text"], disallowed_special=())),
            "content": window["text"],
            "full_doc_id": doc_id,
            "chunk_order_index": window.get("source_window", 0),
            "doc_title": doc.get("title", ""),
            "source_window_id": window_id,
            "source_document_id": doc_id,
            "source_start": start,
            "source_end": end,
        }
    return full_docs, chunks
