"""One explicit CPU/CUDA FP32 BGE-M3 encoder shared by all index/query calls."""

import asyncio
import os
import sys
import threading

from .config import MODEL_REVISION, WORKSPACE

_LOCK = threading.RLock()
_ENCODER = None
_DEVICE = None


def embedding_batch_size():
    """One explicit batch limit for native vector upserts and BGE forwards."""
    value = os.environ.get("HYPERGRAPHRAG_EMBEDDING_BATCH_SIZE", "16")
    if not value.isascii() or not value.isdecimal() or int(value) < 1:
        raise ValueError("HYPERGRAPHRAG_EMBEDDING_BATCH_SIZE must be a positive integer")
    return int(value)


def requested_device():
    device = os.environ.get("HYPERGRAPHRAG_EMBEDDING_DEVICE", "cpu").strip().lower()
    if device not in {"cpu", "cuda"}:
        raise ValueError("HYPERGRAPHRAG_EMBEDDING_DEVICE must be cpu or cuda")
    return device


def get_encoder():
    global _ENCODER, _DEVICE
    with _LOCK:
        device = requested_device()
        if _ENCODER is not None and device != _DEVICE:
            raise RuntimeError("Embedding device changed inside one process; start a new run")
        if _ENCODER is None:
            if str(WORKSPACE) not in sys.path:
                sys.path.insert(0, str(WORKSPACE))
            threads = int(os.environ.get("SLURM_CPUS_PER_TASK", "8"))
            if device == "cuda":
                # Reuse exactly the encoder validated for the TH-RAG GPU experiment.
                # It raises when CUDA is absent; CPU fallback is never automatic.
                from preparation.gpu_bge_m3 import GPUBGEM3
                candidate = GPUBGEM3(threads=threads)
            else:
                from preparation.cpu_bge_m3 import CPUBGEM3
                candidate = CPUBGEM3(threads=threads)
            if candidate.config["revision"] != MODEL_REVISION:
                raise ValueError("Unexpected BGE-M3 revision")
            _ENCODER = candidate
            _DEVICE = device
        return _ENCODER


def encode(texts):
    batch_size = embedding_batch_size()
    with _LOCK:
        return get_encoder().encode(texts, batch_size=batch_size)


async def _async_encode(texts):
    return await asyncio.to_thread(encode, texts)


def make_embedding_func():
    from hypergraphrag.utils import EmbeddingFunc

    # Inference is serialized by _LOCK, including calls across event loops.
    return EmbeddingFunc(
        embedding_dim=1024, max_token_size=8192, func=_async_encode, concurrent_limit=0,
    )
