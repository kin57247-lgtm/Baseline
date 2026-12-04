"""Explicit entry point that registers the offline GraphRAG adapters."""

import argparse
import asyncio
import json
import os
import sys


def main():
    if len(sys.argv) > 1 and sys.argv[1] == "native":
        if os.environ.get("GRAPHRAG_EMBEDDING_DEVICE") == "cuda" and not any(arg in {"--help", "-h"} for arg in sys.argv[2:]):
            raise RuntimeError("Native CLI does not apply the CUDA runtime configuration; use prepare-data or the Python config/provider entry point. BUILD/ONLINE are still pending")
        from .registration import register
        register()
        from graphrag.cli.main import app
        app(args=sys.argv[2:], prog_name="graphrag-temporal native")
        return
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["configure", "prepare-data", "verify-data", "inspect"])
    args = parser.parse_args()
    if args.command == "configure":
        from .config import create_preparation_config
        config = create_preparation_config()
        print("V3 305/381 data configuration ready; BUILD/ONLINE are disabled.")
        print("Embedding:", config.embed_text.model_id, "names:", config.embed_text.names)
    elif args.command == "prepare-data":
        from .data import prepare_native_data
        print(json.dumps(asyncio.run(prepare_native_data()), ensure_ascii=False, indent=2))
    elif args.command == "verify-data":
        from .data import export_persisted_sources
        print(json.dumps(export_persisted_sources(), ensure_ascii=False, indent=2))
    else:
        from .config import load_config
        from .common import PROFILE
        from .queries import read_queries
        config = load_config()
        print(json.dumps({"embedding_type": config.models["default_embedding_model"].type,
                          "embedding_device": os.environ.get("GRAPHRAG_EMBEDDING_DEVICE", "cuda"),
                          "embedding_model": config.models["default_embedding_model"].model,
                          "embedding_names": config.embed_text.names,
                          "vector_size": config.vector_store["default_vector_store"].embeddings_schema["entity.description"].vector_size,
                          "llm_dispatch_enabled": False,
                          "corpus_profile": PROFILE, "documents": 305, "windows": 381, "queries": len(read_queries()),
                          "window_policy": "EXACT_MANIFEST_WINDOWS_NO_RECHUNK",
                          "native_data_workflows": config.workflows,
                          "original_text_index": config.output.base_dir,
                          "chunk_size_field": "DISABLED", "chunk_overlap_field": "DISABLED",
                          "chunk_encoding": config.chunks.encoding_model}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
