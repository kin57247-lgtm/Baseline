"""Native GraphRAG configuration for completed offline preparation only."""

import json
import os
from pathlib import Path

import yaml

from .common import EXPERIMENT, PROFILE, REVISION, ROOT, V3_ROOT, sha256, write_json
from .embedding import PROVIDER_TYPE, STRATEGY_TYPE


DATA_WORKFLOWS = ["load_input_documents", "create_base_text_units", "create_final_documents"]


def with_embedding_device(config, device):
    """Apply one device to both native build and query paths, on a copy."""
    from .gpu_embedding import GPU_PROVIDER_TYPE

    if device not in {"cpu", "cuda"}:
        raise ValueError("GRAPHRAG_EMBEDDING_DEVICE must be cpu or cuda")
    config = config.model_copy(deep=True)
    provider_type = GPU_PROVIDER_TYPE if device == "cuda" else PROVIDER_TYPE
    # Replace every registered local encoder and its strategy copy, not just a model label.
    for model in config.models.values():
        if model.type in {PROVIDER_TYPE, GPU_PROVIDER_TYPE}:
            model.type = provider_type
    embedding = config.models[config.embed_text.model_id]
    if config.embed_text.strategy and config.embed_text.strategy.get("type") == STRATEGY_TYPE:
        config.embed_text.strategy["llm"] = embedding.model_dump(mode="json")
    if device == "cuda":
        store = config.vector_store[config.embed_text.vector_store_id]
        if not store.container_name.endswith("-cuda-fp32"):
            store.container_name += "-cuda-fp32"
    return config


def load_config():
    from graphrag.config.load_config import load_config as native_load
    from .registration import register

    register()
    shared = Path(os.environ.get("GRAPHRAG_CONFIG_ROOT", V3_ROOT / "shared"))
    config = native_load(shared, shared / "settings.yaml")
    from .data import validate_native_config
    validate_native_config(config)
    device = os.environ.get("GRAPHRAG_EMBEDDING_DEVICE", "cuda")
    return with_embedding_device(config, device)


def create_preparation_config():
    from graphrag.cli.initialize import initialize_project_at
    from .gpu_embedding import GPU_PROVIDER_TYPE
    from .registration import register

    register()
    shared = V3_ROOT / "shared"
    shared.mkdir(parents=True, exist_ok=True)
    settings = shared / "settings.yaml"
    if settings.exists():
        existing = yaml.safe_load(settings.read_text())
        if existing.get("models", {}).get("default_chat_model", {}).get("type") != "temporal_unconfigured_chat":
            raise ValueError("Refusing to overwrite a configuration from a later experiment stage")
    else:
        initialize_project_at(path=shared, force=False)
        (V3_ROOT / "provenance/settings.upstream.example.yaml").write_bytes(settings.read_bytes())
    models = {
        "default_chat_model": {"type": "temporal_unconfigured_chat", "model": "UNCONFIGURED_STEP4",
                               "api_key": "OFFLINE_PLACEHOLDER_NOT_A_KEY", "encoding_model": "o200k_base",
                               "max_retries": 0, "retry_strategy": "none", "concurrent_requests": 8},
        "default_embedding_model": {"type": GPU_PROVIDER_TYPE, "model": f"BAAI/bge-m3@{REVISION}",
                                    "api_key": "LOCAL_OFFLINE_NOT_A_KEY", "encoding_model": "o200k_base",
                                    "max_retries": 0, "retry_strategy": "none", "concurrent_requests": 1},
    }
    config = {
        "models": models,
        "input": {"storage": {"type": "file", "base_dir": str(V3_ROOT / "inputs/build")},
                  "file_type": "json", "file_pattern": r"windows_381\.jsonl", "text_column": "body"},
        "chunks": {"size": 0, "overlap": 0, "group_by_columns": ["id"], "encoding_model": "o200k_base",
                   "prepend_metadata": False, "chunk_size_includes_metadata": False},
        "output": {"type": "file", "base_dir": "output"},
        "cache": {"type": "none"}, "reporting": {"type": "file", "base_dir": "logs"},
        "vector_store": {"default_vector_store": {
            "type": "temporal_faiss_cosine", "url": str(shared / "vectors"), "container_name": "temporal583-v3-305-381-cuda-fp32",
            "embeddings_schema": {"entity.description": {"vector_size": 1024}}}},
        "embed_text": {"model_id": "default_embedding_model", "vector_store_id": "default_vector_store",
                       "batch_size": 1, "names": ["entity.description"],
                       "strategy": {"type": STRATEGY_TYPE, "llm": models["default_embedding_model"]}},
        "workflows": DATA_WORKFLOWS,
        "extract_graph": {"max_gleanings": 0}, "extract_claims": {"enabled": False},
        "cluster_graph": {"max_cluster_size": 10, "use_lcc": True, "seed": 3735928559},
        "local_search": {"top_k_entities": 10, "top_k_relationships": 10, "text_unit_prop": 0.5,
                         "community_prop": 0.15, "conversation_history_max_turns": 0, "max_context_tokens": 65536},
        "global_search": {"max_context_tokens": 12000, "data_max_tokens": 65536},
    }
    settings.write_text("# V3 exact 305 articles / 381 manifest windows. Data workflows only; BUILD/ONLINE pending.\n"
                        "# chunks.size=0 means DISABLED; no framework splitter is called by the registered workflow.\n" +
                        yaml.safe_dump(config, allow_unicode=True, sort_keys=False), encoding="utf-8")
    resolved = load_config()
    write_json(V3_ROOT / "provenance/resolved_data_config.json", {
        "status": "V3_DATA_PREPARATION_ONLY_NOT_A_FINAL_EXPERIMENT_CONFIG",
        "corpus_profile": PROFILE, "llm_dispatch_enabled": False,
        "document_count": 305, "window_count": 381, "question_count": 583,
        "window_policy": "EXACT_FROZEN_WINDOWS_NO_FRAMEWORK_RECHUNK",
        "chunk_size_field_disabled": True, "data_workflows": DATA_WORKFLOWS,
        "pending": ["BUILD/ONLINE providers", "final query/capacity configuration", "API pilot", "graph build", "583-question runs", "evaluation"],
        "native_settings_sha256": sha256(settings), "native_resolved": resolved.model_dump(mode="json"),
        "embedding": json.loads((ROOT / "models/bge-m3/embedding_config_gpu.json").read_text()),
        "embedding_objects": ["entity.description"],
        "omitted_unused_native_default_embedding_objects": ["community.full_content", "text_unit.text"],
        "vector_store": {"type": "FAISS IndexFlatIP", "metric": "cosine_on_normalized_vectors",
                         "dimension": 1024, "precision": "float32", "tie_break": "native entity ID ascending"},
        "workflow_overrides": ["load_input_documents", "create_base_text_units"],
        "embedding_native_snippet_splitting": False,
    })
    prompts = {str(path.relative_to(shared)): sha256(path) for path in sorted((shared / "prompts").glob("*")) if path.is_file()}
    write_json(V3_ROOT / "provenance/prompt_manifest.json", {"source": "official v2.7.0 init, unchanged", "files": prompts})
    return resolved
