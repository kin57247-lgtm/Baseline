"""Local-only CPU dense encoder, ready for the later TH-RAG adapter."""

import json
from pathlib import Path

import numpy as np
import torch
from sentence_transformers import SentenceTransformer

try:
    from .common import ROOT, sha256
except ImportError:  # Direct preparation script entry points.
    from common import ROOT, sha256


class InputTooLongError(ValueError):
    pass


class CPUBGEM3:
    def __init__(self, *, threads=8):
        model_root = ROOT / "models" / "bge-m3"
        self.config = json.loads((model_root / "embedding_config.json").read_text())
        manifest = json.loads((model_root / "download_manifest.json").read_text())
        snapshot = Path(self.config["local_model_path"])
        if manifest["revision"] != self.config["revision"]:
            raise ValueError("Model revision/manifest mismatch")
        for name, record in manifest["files"].items():
            if sha256(snapshot / name) != record["sha256"]:
                raise ValueError(f"Model file changed: {name}")
        if threads < 1:
            raise ValueError("threads must be positive")
        torch.set_num_threads(threads)
        torch.set_num_interop_threads(1)
        torch.manual_seed(0)
        torch.use_deterministic_algorithms(True)
        torch.set_float32_matmul_precision("highest")
        self.model = SentenceTransformer(
            str(snapshot), device="cpu", trust_remote_code=False, local_files_only=True,
            model_kwargs={"use_safetensors": False, "torch_dtype": torch.float32},
        )
        self.model.float().eval()
        self.model.max_seq_length = self.config["max_seq_length"]
        if self.model.get_sentence_embedding_dimension() != 1024:
            raise ValueError("Unexpected embedding dimension")
        if self.model.prompts or self.model.default_prompt_name:
            raise ValueError("Unexpected query/document instruction")
        pooling = self.model[1].get_config_dict()
        if not pooling.get("pooling_mode_cls_token") or any(
            value for key, value in pooling.items()
            if key.startswith("pooling_mode_") and key != "pooling_mode_cls_token"
        ):
            raise ValueError("Expected native CLS-only pooling")
        if any(parameter.dtype != torch.float32 or parameter.device.type != "cpu"
               for parameter in self.model.parameters()):
            raise ValueError("Expected FP32 parameters on CPU")

    def token_lengths(self, texts):
        # SentenceTransformer's Transformer module strips strings before tokenizing.
        tokens = self.model.tokenizer(
            [text.strip() for text in texts], truncation=False, padding=False,
            add_special_tokens=True, return_attention_mask=False,
            return_token_type_ids=False, verbose=False,
        )["input_ids"]
        return [len(row) for row in tokens]

    def encode(self, texts, *, batch_size=1):
        if isinstance(texts, str):
            raise TypeError("Pass a list of strings, not a single string")
        texts = list(texts)
        if any(not isinstance(text, str) for text in texts):
            raise TypeError("All encoder inputs must be strings")
        if batch_size < 1:
            raise ValueError("batch_size must be positive")
        if not texts:
            return np.empty((0, 1024), dtype=np.float32)
        lengths = self.token_lengths(texts)
        oversized = [(i, length) for i, length in enumerate(lengths)
                     if length > self.config["max_seq_length"]]
        if oversized:
            raise InputTooLongError(f"BGE input exceeds 8192 tokens (row, tokens): {oversized}")
        with torch.inference_mode():
            vectors = self.model.encode(
                texts, batch_size=batch_size, normalize_embeddings=False,
                convert_to_numpy=True, show_progress_bar=False,
            )
        vectors = np.ascontiguousarray(vectors, dtype=np.float32)
        if vectors.shape != (len(texts), 1024) or not np.isfinite(vectors).all():
            raise ValueError("Unexpected dense embedding output")
        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        if np.any(norms <= 0):
            raise ValueError("Cannot normalize a zero embedding")
        vectors /= norms
        return vectors
