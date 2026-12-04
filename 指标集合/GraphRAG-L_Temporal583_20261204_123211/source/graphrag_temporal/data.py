"""Exact V3 raw windows mapped to native GraphRAG tables without any splitter."""

import hashlib
import json
import subprocess
import sys
from pathlib import Path

import pandas as pd
import tiktoken

from .common import PROFILE, ROOT, V3_ROOT, now, read_frozen_build_inputs, sha256, write_json


WINDOW_FIELDS = {"body", "body_sha256", "chunk_id", "corpus_index", "document_id", "end",
                 "published_at", "source", "source_window", "start", "title", "url"}


def digest(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def native_tables():
    windows, metadata, scope = read_frozen_build_inputs()
    if scope["profile"] != PROFILE or len(scope["documents"]) != 305 or len(scope["windows"]) != 381:
        raise ValueError("Unexpected public V3 scope contract")
    if [row["corpus_index"] for row in metadata] != [row["corpus_index"] for row in scope["documents"]]:
        raise ValueError("Document order/identity differs from the frozen manifest")
    if len({row["document_id"] for row in metadata}) != 305:
        raise ValueError("Duplicate public document ID")
    public_by_id = {}
    for public, ref in zip(metadata, scope["documents"], strict=True):
        if set(public) != {"author", "category", "corpus_index", "document_id", "published_at", "source",
                           "title", "url", "body_sha256", "body_codepoints"}:
            raise ValueError("Unexpected public metadata fields")
        if (public["document_id"], public["body_sha256"], digest(public["url"])) != (
                ref["document_id"], ref["body_sha256"], ref["url_sha256"]):
            raise ValueError("Public metadata does not match the frozen document")
        public_by_id[public["document_id"]] = public
    if len(windows) != 381 or len({row["chunk_id"] for row in windows}) != 381:
        raise ValueError("Expected 381 unique input windows")
    encoding = tiktoken.get_encoding("o200k_base")
    units, mapping = [], []
    by_doc = {row["document_id"]: [] for row in metadata}
    for index, (window, ref) in enumerate(zip(windows, scope["windows"], strict=True)):
        if set(window) != WINDOW_FIELDS:
            raise ValueError("Unexpected/non-public input window fields")
        if {key: window[key] for key in ref} != ref:
            raise ValueError("Window identity/order/span differs from the V3 manifest")
        if not isinstance(window["body"], str) or not window["body"] or digest(window["body"]) != ref["body_sha256"]:
            raise ValueError("Window body hash differs from the V3 manifest")
        if type(window["start"]) is not int or type(window["end"]) is not int or not 0 <= window["start"] < window["end"]:
            raise ValueError("Invalid Unicode codepoint offsets")
        if len(window["body"]) != window["end"] - window["start"]:
            raise ValueError("Window length does not match its original span")
        public = public_by_id.get(window["document_id"])
        if public is None or window["corpus_index"] != public["corpus_index"]:
            raise ValueError("Window points to an out-of-scope document")
        if any(window[key] != public[key] for key in ["title", "url", "source", "published_at"]):
            raise ValueError("Window public metadata differs from its article")
        units.append({"id": window["chunk_id"], "text": window["body"],
                      "n_tokens": len(encoding.encode(window["body"], disallowed_special=())),
                      "document_ids": [window["document_id"]]})
        mapping.append({"text_unit_id": window["chunk_id"], "window_id": window["chunk_id"],
                        **{key: value for key, value in window.items() if key != "body"},
                        "span_unit": "unicode_codepoint_half_open", "window_order": index,
                        "article_body_sha256": public["body_sha256"], "public_metadata": public})
        by_doc[window["document_id"]].append(window)

    documents = []
    for public in metadata:
        # Reconstruct native document storage solely from the allowed windows.
        # Every overlap must agree; gaps or missing article tails are rejected.
        body = ""
        for window in sorted(by_doc[public["document_id"]], key=lambda row: (row["start"], row["end"])):
            start, end = window["start"], window["end"]
            if start > len(body):
                raise ValueError("Frozen windows leave a gap in the original article")
            overlap = max(0, min(len(body), end) - start)
            if body[start:start + overlap] != window["body"][:overlap]:
                raise ValueError("Original windows disagree on overlapping text")
            body += window["body"][overlap:]
        if len(body) != public["body_codepoints"] or digest(body) != public["body_sha256"]:
            raise ValueError("Reconstructed article differs from its original body/hash")
        documents.append({"id": public["document_id"], "title": public["title"], "text": body,
                          "creation_date": None, "metadata": public})
    return pd.DataFrame(documents), pd.DataFrame(units), mapping


def validate_native_config(config):
    expected_input = V3_ROOT / "inputs/build"
    if Path(config.input.storage.base_dir).resolve() != expected_input.resolve():
        raise ValueError("GraphRAG input storage must point to the frozen V3 public build directory")
    if config.input.file_pattern != r"windows_381\.jsonl" or config.input.text_column != "body":
        raise ValueError("GraphRAG input config does not select the exact V3 windows")
    if config.chunks.prepend_metadata or config.chunks.chunk_size_includes_metadata:
        raise ValueError("Public metadata must remain separate from verbatim window text")


async def load_documents_workflow(config, context):
    from graphrag.index.typing.workflow import WorkflowFunctionOutput
    from graphrag.utils.storage import write_table_to_storage

    validate_native_config(config)
    documents, _, _ = native_tables()
    context.stats.num_documents = len(documents)
    await write_table_to_storage(documents, "documents", context.output_storage)
    return WorkflowFunctionOutput(result=documents)


async def text_units_workflow(config, context):
    from graphrag.index.typing.workflow import WorkflowFunctionOutput
    from graphrag.utils.storage import load_table_from_storage, write_table_to_storage

    validate_native_config(config)
    documents = await load_table_from_storage("documents", context.output_storage)
    expected, units, mapping = native_tables()
    if list(documents["id"]) != list(expected["id"]) or list(documents["text"]) != list(expected["text"]):
        raise ValueError("Loaded native documents differ from the V3 window-derived originals")
    if list(documents["metadata"]) != list(expected["metadata"]):
        raise ValueError("Loaded native document metadata differs from the frozen public input")
    await write_table_to_storage(units, "text_units", context.output_storage)
    await context.output_storage.set("text_unit_sources.json", json.dumps(mapping, ensure_ascii=False, indent=2))
    await context.output_storage.set("input_scope.json", json.dumps({
        "profile": PROFILE, "documents": 305, "windows": 381, "framework_splitter_called": False,
        "build_input_contract_sha256": sha256(V3_ROOT / "provenance/build_inputs.json")}, indent=2))
    export = export_source_windows(units, mapping, V3_ROOT / "receipts/build_source_windows.jsonl")
    receipt = verify_scope_export(export)
    receipt["stage"] = "ACTUAL_LOADED_TEXT_UNITS_BEFORE_GRAPH_EXTRACTION"
    write_json(V3_ROOT / "receipts/build_scope_receipt.json", receipt)
    return WorkflowFunctionOutput(result=units)


def export_source_windows(units, mapping, path):
    """Derive bodies/hashes from actual native rows; never copy expected body hashes."""
    by_id = {row["text_unit_id"]: row for row in mapping}
    if len(mapping) != 381 or len(by_id) != 381 or len(units) != 381:
        raise ValueError("Actual native source mapping must contain 381 unique windows")
    rows, seen = [], set()
    for unit in units.to_dict("records"):
        key = unit["id"]
        if key in seen or key not in by_id:
            raise ValueError("Duplicate or unknown native text-unit ID")
        seen.add(key)
        source = by_id[key]
        if list(unit["document_ids"]) != [source["document_id"]]:
            raise ValueError("Native text-unit document association changed")
        if not isinstance(unit["text"], str):
            raise ValueError("Native text-unit body is not a string")
        rows.append({"chunk_id": source["chunk_id"], "corpus_index": source["corpus_index"],
                     "document_id": source["document_id"], "start": source["start"], "end": source["end"],
                     "body": unit["text"], "body_sha256": digest(unit["text"]), "url": source["url"]})
    if [row["chunk_id"] for row in rows] != [row["chunk_id"] for row in mapping]:
        raise ValueError("Actual native window order changed")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".part")
    temporary.write_text("".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in rows), encoding="utf-8")
    temporary.replace(path)
    return path


def verify_scope_export(path):
    guard = ROOT / "最新要求/scope_guard.py"
    result = subprocess.run([sys.executable, str(guard), "verify-index", "--actual", str(path)],
                            capture_output=True, text=True, check=True)
    return json.loads(result.stdout)


def export_persisted_sources(output=None):
    """Re-read persisted text units and source sidecar to verify actual disk content."""
    if output is None:
        from .config import load_config
        output = Path(load_config().output.base_dir)
    output = Path(output)
    units = pd.read_parquet(output / "text_units.parquet")
    mapping = json.loads((output / "text_unit_sources.json").read_text())
    path = export_source_windows(units, mapping, V3_ROOT / "receipts/persisted_source_windows.jsonl")
    receipt = verify_scope_export(path)
    expected_docs, expected_units, expected_mapping = native_tables()
    if mapping != expected_mapping or list(units["id"]) != list(expected_units["id"]) or list(units["text"]) != list(expected_units["text"]):
        raise ValueError("Persisted sources differ from the frozen V3 input/order/metadata")
    docs = pd.read_parquet(output / "documents.parquet")
    if list(docs["id"]) != list(expected_docs["id"]) or list(docs["text"]) != list(expected_docs["text"]):
        raise ValueError("Persisted native document identity/order/body changed")
    if list(docs["metadata"]) != list(expected_docs["metadata"]) or list(units["n_tokens"]) != list(expected_units["n_tokens"]):
        raise ValueError("Persisted public metadata or token counts changed")
    for doc in docs.to_dict("records"):
        expected_ids = [row["id"] for row in expected_units.to_dict("records") if row["document_ids"] == [doc["id"]]]
        if list(doc.get("text_unit_ids", [])) != expected_ids:
            raise ValueError("Persisted document-to-window mapping changed")
    receipt.update({"stage": "PERSISTED_ORIGINAL_TEXT_INDEX_RELOAD", "verified_at": now(),
                    "window_order_verified": True, "original_urls_verified": True,
                    "documents_parquet_sha256": sha256(output / "documents.parquet"),
                    "text_units_parquet_sha256": sha256(output / "text_units.parquet"),
                    "source_mapping_sha256": sha256(output / "text_unit_sources.json")})
    write_json(V3_ROOT / "receipts/persisted_scope_receipt.json", receipt)
    return receipt


async def prepare_native_data():
    from graphrag.api import build_index
    from .config import DATA_WORKFLOWS, load_config

    config = load_config()
    if config.workflows != DATA_WORKFLOWS:
        raise RuntimeError("prepare-data only executes the three public-data workflows")
    results = await build_index(config=config, method="standard")
    if [result.workflow for result in results] != DATA_WORKFLOWS or any(result.errors for result in results):
        raise RuntimeError(f"Native public-data pipeline failed: {[(r.workflow, str(r.errors)) for r in results]}")
    receipt = export_persisted_sources(Path(config.output.base_dir))
    receipt.update({"workflows": DATA_WORKFLOWS, "model_api_calls": 0, "framework_splitter_called": False})
    write_json(V3_ROOT / "provenance/data_pipeline_receipt.json", receipt)
    return receipt
