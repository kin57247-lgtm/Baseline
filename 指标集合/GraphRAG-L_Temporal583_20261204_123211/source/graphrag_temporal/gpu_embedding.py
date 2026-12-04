"""Pinned CUDA FP32 BGE-M3 implementing the GraphRAG embedding protocol."""

import os
import sys
import threading

from .common import REVISION, ROOT
from .embedding import LocalBGEM3


GPU_PROVIDER_TYPE = "temporal_bge_m3_cuda"
_encoder = None
_load_lock = threading.Lock()
_encode_lock = threading.Lock()


def get_gpu_encoder():
    global _encoder
    with _load_lock:
        if _encoder is None:
            os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
            import torch
            if not torch.cuda.is_available():
                raise RuntimeError("GraphRAG GPU encoding requires CUDA; submit with --partition=4090 --gres=gpu:1; CPU fallback is disabled")
            if str(ROOT) not in sys.path:
                sys.path.append(str(ROOT))
            from preparation.gpu_bge_m3 import GPUBGEM3
            _encoder = GPUBGEM3(threads=int(os.environ.get("GRAPHRAG_CPU_THREADS", "8")))
            if _encoder.config["revision"] != REVISION:
                raise ValueError("BGE revision differs from the frozen GraphRAG experiment")
            if _encoder.model.device.type != "cuda":
                raise RuntimeError("GraphRAG CUDA provider loaded a non-CUDA model")
    return _encoder


class CUDABGEM3(LocalBGEM3):
    def __init__(self, *, config, **kwargs):
        if config.type != GPU_PROVIDER_TYPE or config.model != f"BAAI/bge-m3@{REVISION}":
            raise ValueError("Unexpected CUDA embedding provider/model")
        self.config = config

    def embed_batch(self, text_list, **kwargs):
        if isinstance(text_list, str):
            raise TypeError("Pass a list of strings, not a single string")
        with _encode_lock:
            encoder = get_gpu_encoder()
            import torch
            # Preserve FP32 even if an embedding caller enables autocast.
            with torch.autocast(device_type="cuda", enabled=False):
                return encoder.encode(list(text_list), batch_size=1).tolist()
