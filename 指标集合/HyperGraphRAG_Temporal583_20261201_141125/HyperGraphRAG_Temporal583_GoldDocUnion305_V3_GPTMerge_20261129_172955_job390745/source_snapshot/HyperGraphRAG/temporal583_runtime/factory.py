"""Inject local embeddings into the official implementation explicitly."""

from pathlib import Path

from .config import LLM_MAX_ASYNC
from .embedding import embedding_batch_size, make_embedding_func


def create_rag(working_dir, *, llm_model_func=None, api_config=None, transport=None,
               llm_role_routing=None, addon_params=None):
    from hypergraphrag import HyperGraphRAG
    from .llm import make_llm_func

    batch_size = embedding_batch_size()
    if llm_model_func is not None and (api_config is not None or transport is not None):
        raise ValueError('Use either a custom callback or the shared API router configuration')
    use_role_routing = llm_model_func is None if llm_role_routing is None else bool(llm_role_routing)
    if llm_model_func is None:
        llm_model_func = make_llm_func(working_dir, config=api_config, transport=transport)

    return HyperGraphRAG(
        working_dir=str(Path(working_dir).resolve()),
        kv_storage="JsonKVStorage",
        graph_storage="NetworkXStorage",
        vector_storage="NanoVectorDBStorage",
        embedding_func=make_embedding_func(),
        embedding_batch_num=batch_size,
        embedding_func_max_async=1,
        llm_model_func=llm_model_func,
        llm_model_name=("BUILD=glm-5.3-flash;ONLINE=gpt-5.6-terra" if use_role_routing else "custom_callback"),
        llm_model_max_async=LLM_MAX_ASYNC,
        enable_llm_cache=False,
        chunk_token_size=1200,
        chunk_overlap_token_size=100,
        entity_extract_max_gleaning=0,
        entity_summary_to_max_tokens=500,
        addon_params={**(addon_params or {}), "llm_role_routing": use_role_routing},
    )
