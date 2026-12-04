"""One pinned CPU encoder shared by native index and query providers."""

import asyncio
import os
import sys
import threading

from .common import REVISION, ROOT


PROVIDER_TYPE = "temporal_bge_m3_cpu"
STRATEGY_TYPE = "temporal_bge_m3_full_text"
_encoder = None
_load_lock = threading.Lock()
_encode_lock = threading.Lock()


def get_encoder():
    global _encoder
    with _load_lock:
        if _encoder is None:
            # Reuse the existing standalone encoder, without importing TH-RAG.
            if str(ROOT) not in sys.path:
                sys.path.append(str(ROOT))
            from preparation.cpu_bge_m3 import CPUBGEM3

            _encoder = CPUBGEM3(threads=int(os.environ.get("GRAPHRAG_CPU_THREADS", "8")))
            if _encoder.config["revision"] != REVISION:
                raise ValueError("BGE revision differs from the frozen GraphRAG experiment")
    return _encoder


class LocalBGEM3:
    def __init__(self, *, config, **kwargs):
        if config.type != PROVIDER_TYPE or config.model != f"BAAI/bge-m3@{REVISION}":
            raise ValueError("Unexpected embedding provider/model")
        self.config = config

    def embed_batch(self, text_list, **kwargs):
        texts = list(text_list)
        encoder = get_encoder()
        with _encode_lock:
            return encoder.encode(texts, batch_size=1).tolist()

    def embed(self, text, **kwargs):
        return self.embed_batch([text], **kwargs)[0]

    async def aembed_batch(self, text_list, **kwargs):
        return await asyncio.to_thread(self.embed_batch, text_list, **kwargs)

    async def aembed(self, text, **kwargs):
        return (await self.aembed_batch([text], **kwargs))[0]


async def full_text_strategy(input, callbacks, cache, args):
    """Bypass native snippet splitting/averaging; BGE checks its own 8192 limit."""
    from graphrag.config.models.language_model_config import LanguageModelConfig
    from graphrag.index.operations.embed_text.strategies.typing import TextEmbeddingResult
    from graphrag.language_model.manager import ModelManager

    config = LanguageModelConfig(**args["llm"])
    model = ModelManager().get_or_create_embedding_model(
        name="text_embedding", model_type=config.type, config=config,
        callbacks=callbacks, cache=cache,
    )
    return TextEmbeddingResult(embeddings=await model.aembed_batch(input))
