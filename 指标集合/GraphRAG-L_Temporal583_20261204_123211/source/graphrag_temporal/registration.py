"""Register preparation adapters explicitly, without modifying upstream files."""

import importlib

from .data import load_documents_workflow, text_units_workflow
from .embedding import PROVIDER_TYPE, STRATEGY_TYPE, LocalBGEM3, full_text_strategy
from .gpu_embedding import GPU_PROVIDER_TYPE, CUDABGEM3
from .vector_store import CosineFAISSStore
from .llm import BUILD_TYPE, ONLINE_TYPE, AuditedChat


class UnconfiguredChat:
    """Prevent an unfinished preparation config from dispatching model requests."""

    def __init__(self, *, config, **kwargs):
        self.config = config

    @staticmethod
    def _fail():
        raise RuntimeError("BUILD/ONLINE transport is not configured: only preparation steps 1-3 are complete")

    def chat(self, *args, **kwargs):
        self._fail()

    async def achat(self, *args, **kwargs):
        self._fail()

    def chat_stream(self, *args, **kwargs):
        self._fail()
        yield ""

    async def achat_stream(self, *args, **kwargs):
        self._fail()
        yield ""


def register():
    from graphrag.config.models.language_model_config import LanguageModelConfig
    from graphrag.index.workflows.factory import PipelineFactory
    from graphrag.language_model.factory import ModelFactory
    from graphrag.vector_stores.factory import VectorStoreFactory

    ModelFactory.register_embedding(PROVIDER_TYPE, LocalBGEM3)
    ModelFactory.register_embedding(GPU_PROVIDER_TYPE, CUDABGEM3)
    ModelFactory.register_chat("temporal_unconfigured_chat", UnconfiguredChat)
    ModelFactory.register_chat(BUILD_TYPE, AuditedChat)
    ModelFactory.register_chat(ONLINE_TYPE, AuditedChat)
    VectorStoreFactory.register("temporal_faiss_cosine", CosineFAISSStore)
    PipelineFactory.register("load_input_documents", load_documents_workflow)
    PipelineFactory.register("create_base_text_units", text_units_workflow)
    # v2.7.0 rejects zero even with retry_strategy='none'. Allow it only for
    # our local/disabled providers; leave all other provider validation intact.
    if not getattr(LanguageModelConfig._validate_max_retries, "_temporal_registered", False):
        original_retry_validation = LanguageModelConfig._validate_max_retries

        def validate_retries(self):
            if self.type in {PROVIDER_TYPE, GPU_PROVIDER_TYPE, BUILD_TYPE, ONLINE_TYPE, "temporal_unconfigured_chat"} and self.retry_strategy == "none" and self.max_retries == 0:
                return
            original_retry_validation(self)

        validate_retries._temporal_registered = True
        LanguageModelConfig._validate_max_retries = validate_retries
    module = importlib.import_module("graphrag.index.operations.embed_text.embed_text")
    if not getattr(module.load_strategy, "_temporal_registered", False):
        original = module.load_strategy

        def load_strategy(strategy):
            return full_text_strategy if strategy == STRATEGY_TYPE else original(strategy)

        load_strategy._temporal_registered = True
        module.load_strategy = load_strategy
    from .native_hooks import register_hooks
    register_hooks()
