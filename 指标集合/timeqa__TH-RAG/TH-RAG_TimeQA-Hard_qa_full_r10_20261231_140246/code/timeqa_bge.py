"""Process-wide offline dense encoder for TimeQA-Hard."""

import hashlib
import timeqa_data as data
from threading import Lock

import numpy as np

from complextr_log import ROOT

REVISION = "5617a9f61b028005a4858fdac845db406aefb181"
MODEL_DIR = ROOT.parent / "models" / "BAAI" / "bge-m3" / REVISION
_lock = Lock()
_model = None


def check_snapshot() -> None:
    spec = data.CONFIG["common"]["model_roles"]["embedding"]
    if spec["revision"] != REVISION or spec["repo_id"] != "BAAI/bge-m3":
        raise ValueError("Unexpected BGE-M3 revision")
    for name, key in [
        ("pytorch_model.bin", "pytorch_model_bin_sha256"),
        ("1_Pooling/config.json", "pooling_config_sha256"),
    ]:
        with (MODEL_DIR / name).open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != spec[key]:
                raise ValueError(f"Invalid BGE-M3 file: {name}")


def _load():
    import torch
    from sentence_transformers import SentenceTransformer

    check_snapshot()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = (
        SentenceTransformer(str(MODEL_DIR), device=device, local_files_only=True, trust_remote_code=False)
        .float()
        .eval()
    )
    if model.max_seq_length != 8192 or not model[1].pooling_mode_cls_token:
        raise ValueError("BGE-M3 requires CLS pooling with 8192 tokens")
    return model


def encode(texts: list[str], batch_size: int = 16) -> np.ndarray:
    """Use the same normalized FP32 CLS vectors for edges and questions."""
    global _model
    if not texts:
        return np.empty((0, 1024), dtype=np.float32)
    with _lock:
        if _model is None:
            _model = _load()
        tokens = _model.tokenizer(texts, truncation=False, padding=False, return_length=True)
        if max(tokens["length"]) > _model.max_seq_length:
            raise ValueError("BGE-M3 input exceeds 8192 tokens. Truncation is disabled.")
        vectors = _model.encode(
            texts,
            batch_size=batch_size,
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        if (
            vectors.shape != (len(texts), 1024)
            or vectors.dtype != np.float32
            or not np.allclose(np.linalg.norm(vectors, axis=1), 1.0, atol=1e-5)
        ):
            raise ValueError("Invalid BGE-M3 output")
        return vectors
