"""Pinned local BGE-M3 dense CLS embedding, with truncation rejected."""

from __future__ import annotations

import asyncio
from pathlib import Path
from threading import Lock

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer

from graphrag._utils import wrap_embedding_func_with_attrs

from .config_loader import load_config


CONFIG = load_config()
EMBED_CONFIG = CONFIG["models"]["embedding"]
MODEL_PATH = Path(EMBED_CONFIG["local_path"])
_tokenizer = None
_model = None
_device = "cuda" if torch.cuda.is_available() else "cpu"
_model_lock = Lock()
_BATCH_SIZE = 16


def _load_model():
    global _tokenizer, _model
    if _model is None:
        _tokenizer = AutoTokenizer.from_pretrained(
            str(MODEL_PATH), local_files_only=True, trust_remote_code=False,
            use_fast=True,
        )
        _model = AutoModel.from_pretrained(
            str(MODEL_PATH), local_files_only=True, trust_remote_code=False,
            dtype=torch.float32,
        ).to(_device)
        _model.eval()
    return _tokenizer, _model


def encode_dense_cls(texts: list[str], batch_size: int = _BATCH_SIZE) -> np.ndarray:
    if not texts:
        return np.empty((0, EMBED_CONFIG["dimension"]), dtype=np.float32)
    if any(not isinstance(text, str) for text in texts):
        raise TypeError("BGE-M3 inputs must all be strings")

    tokenizer, model = _load_model()
    result_batches = []
    with _model_lock, torch.inference_mode():
        for start in range(0, len(texts), batch_size):
            batch = texts[start:start + batch_size]
            encoded = tokenizer(
                batch,
                padding=True,
                truncation=False,
                add_special_tokens=True,
                return_tensors="pt",
            )
            lengths = encoded["attention_mask"].sum(dim=1)
            max_length = int(lengths.max().item())
            if max_length > EMBED_CONFIG["max_seq_length"]:
                raise ValueError(
                    f"BGE-M3 input has {max_length} tokens, exceeding the frozen "
                    f"{EMBED_CONFIG['max_seq_length']} token limit. No truncation was applied."
                )
            encoded = {key: value.to(_device) for key, value in encoded.items()}
            output = model(**encoded)
            cls = output.last_hidden_state[:, 0, :].to(dtype=torch.float32)
            vectors = F.normalize(cls, p=2, dim=1)
            result_batches.append(vectors.cpu().numpy().astype(np.float32, copy=False))

    vectors = np.concatenate(result_batches, axis=0)
    if vectors.shape != (len(texts), EMBED_CONFIG["dimension"]):
        raise RuntimeError(f"Unexpected BGE-M3 output shape {vectors.shape}")
    if vectors.dtype != np.float32 or not np.isfinite(vectors).all():
        raise RuntimeError("BGE-M3 output must be finite float32 vectors")
    return vectors


@wrap_embedding_func_with_attrs(embedding_dim=1024, max_token_size=8192)
async def local_bge_m3_embedding(texts: list[str]) -> np.ndarray:
    return await asyncio.to_thread(encode_dense_cls, texts, _BATCH_SIZE)
