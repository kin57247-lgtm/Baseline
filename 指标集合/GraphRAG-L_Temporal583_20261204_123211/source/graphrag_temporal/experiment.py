"""Resolve role-specific model configuration and reproducible stage identities."""
import json
from pathlib import Path

import yaml

from .common import ROOT, V3_ROOT, PROFILE, now, sha256, write_json
from .config import load_config
from .llm import BUILD_TYPE, ONLINE_TYPE


STANDARD = ["load_input_documents", "create_base_text_units", "create_final_documents", "extract_graph",
            "finalize_graph", "extract_covariates", "create_communities", "create_final_text_units",
            "create_community_reports", "generate_text_embeddings"]
SHORT_RESPONSE = ("A short final answer only. Preserve every subquestion in its original order, separated by semicolons. "
                  "Use the answer labels explicitly offered in the question; otherwise use Yes, No, or Insufficient evidence for Boolean questions. "
                  "For an open question give a concise answer. Keep source references separate from the final answer.")


def experiment_config():
    from graphrag.config.models.language_model_config import LanguageModelConfig
    config = load_config()
    common = {"api_key": "READ_FROM_PRIVATE_API_ENV_AT_DISPATCH", "encoding_model": "o200k_base",
              "max_retries": 0, "retry_strategy": "none", "concurrent_requests": 8, "async_mode": "asyncio"}
    config.models["default_chat_model"] = LanguageModelConfig(type=BUILD_TYPE, model="glm-5.3-flash", **common)
    config.models["online_model"] = LanguageModelConfig(type=ONLINE_TYPE, model="gpt-5.6-terra", **common)
    config.local_search.chat_model_id = "online_model"
    config.global_search.chat_model_id = "online_model"
    config.workflows = list(STANDARD)
    config.snapshots.raw_graph = True
    config.snapshots.graphml = True
    config.snapshots.embeddings = True
    return config


def dependencies(config, purpose):
    import importlib.metadata
    import subprocess
    files = sorted((ROOT / "experiments/graphrag/src/graphrag_temporal").glob("*.py"))
    prompts = sorted((V3_ROOT / "shared/prompts").glob("*.txt"))
    patch = subprocess.check_output(["git", "-C", str(ROOT / "GraphRAG"), "diff"], text=True)
    (V3_ROOT / "provenance/source_runtime.patch").write_text(patch)
    result = {"profile": PROFILE, "purpose": purpose,
              "source_commit": subprocess.check_output(["git", "-C", str(ROOT / "GraphRAG"), "rev-parse", "HEAD"], text=True).strip(),
              "source_patch_sha256": sha256(V3_ROOT / "provenance/source_runtime.patch"),
              "adapter_files": {str(p.relative_to(ROOT)): sha256(p) for p in files},
              "prompt_files": {p.name: sha256(p) for p in prompts},
              "native_config": config.model_dump(mode="json"),
              "packages": {name: importlib.metadata.version(name) for name in
                           ["graphrag", "torch", "sentence-transformers", "transformers", "numpy", "tiktoken", "httpx", "socksio"]},
              "build_scope_sha256": sha256(V3_ROOT / "provenance/build_inputs.json"),
              "embedding_config_sha256": sha256(ROOT / "models/bge-m3/embedding_config_gpu.json")}
    return result


def freeze(config):
    config_path = V3_ROOT / "shared/settings.experiment.yaml"
    config_path.write_text(yaml.safe_dump(config.model_dump(mode="json"), allow_unicode=True, sort_keys=False))
    resolved = {"recorded_at": now(), "profile": PROFILE, "status": "CONFIGURED_PENDING_API_AND_BUILD",
                "shared_build": True, "models": {"build": "glm-5.3-flash", "online": "gpt-5.6-terra"},
                "reasoning_effort": "low", "answer_response_type": SHORT_RESPONSE,
                "wire": {"build_output_field": "max_tokens", "build_output": 65536, "global_map_output": 8192,
                         "answer_reduce_output": 65536, "online_output_field": "max_completion_tokens",
                         "omit_online_fields": ["temperature", "top_p", "max_tokens", "thinking"], "stream": False},
                "concurrency_limit": 8, "automatic_retries": 0, "judge": False,
                "evidence_proxy_limit": 65536, "full_request_proxy_limit": 81920,
                "global": {"community_level_requested": 2, "dynamic_selection": False, "random_state": 86,
                           "shuffle_data": True, "allow_general_knowledge": False},
                "native": config.model_dump(mode="json"), "api_credentials_included": False}
    for method in ["GraphRAG-L", "GraphRAG-G"]:
        write_json(V3_ROOT / method / "resolved_config.json", {**resolved, "method": method})
    return resolved
