"""Pinned, local dense encoder implementing GraphRAG's EmbeddingModel protocol."""
from threading import Lock

import numpy as np
import torch
from sentence_transformers import SentenceTransformer

from .common import EMBED, ROOT, require, sha

MODEL_TYPE = "ect_bge_m3"
SNAPSHOT = ROOT.parent / "models" / EMBED["repo_id"] / EMBED["revision"]


class LocalBGE:
    def __init__(self, config=None, batch_size=1, **kwargs):
        self.config = config
        self.batch_size = batch_size
        self.lock = Lock()
        require(1 <= batch_size <= 16, "Invalid batch size")
        require(torch.cuda.is_available(), "CUDA required")
        self.weights = sha(SNAPSHOT / "pytorch_model.bin")
        self.pool_hash = sha(SNAPSHOT / "1_Pooling" / "config.json")
        require(self.weights == EMBED["pytorch_model_bin_sha256"], "BGE weight checksum")
        require(self.pool_hash == EMBED["pooling_config_sha256"], "BGE pooling checksum")
        require(not (SNAPSHOT / "model.safetensors").exists(), "Unexpected alternate weights")
        torch.set_float32_matmul_precision("highest")
        self.model = SentenceTransformer(str(SNAPSHOT), device="cuda", trust_remote_code=False,
                                         local_files_only=True).float().eval()
        require(self.model.max_seq_length == 8192 and self.model[1].pooling_mode_cls_token,
                "BGE length/pooling mismatch")
        require(all(p.dtype == torch.float32 and p.is_cuda for p in self.model.parameters()),
                "Require CUDA FP32")
        require(self.model.get_sentence_embedding_dimension() == 1024, "BGE dimension")

    def lengths(self, texts):
        ids = self.model.tokenizer([s.strip() for s in texts], add_special_tokens=True,
                                   padding=False, truncation=False, verbose=False)["input_ids"]
        lengths = list(map(len, ids))
        if max(lengths, default=0) > 8192:
            raise ValueError(f"BGE input too long: {max(lengths)} > 8192")
        return lengths

    def encode(self, texts, batch_size):
        require(1 <= batch_size <= 16, "Invalid batch size")
        with self.lock:
            self.lengths(texts)
            vectors = self.model.encode(texts, batch_size=batch_size, normalize_embeddings=True,
                                        convert_to_numpy=True, show_progress_bar=False)
        require(vectors.shape == (len(texts), 1024) and vectors.dtype == np.float32,
                "BGE shape/dtype")
        require(np.isfinite(vectors).all() and
                np.allclose(np.linalg.norm(vectors, axis=1), 1, atol=1e-5, rtol=0),
                "Invalid dense vectors")
        return vectors

    def embed_batch(self, text_list, **kwargs):
        return self.encode(text_list, self.batch_size).tolist() if text_list else []

    def embed(self, text, **kwargs):
        return self.embed_batch([text])[0]

    async def aembed_batch(self, text_list, **kwargs):
        return self.embed_batch(text_list)

    async def aembed(self, text, **kwargs):
        return self.embed(text)


def register_embedding():
    from graphrag.language_model.factory import ModelFactory
    ModelFactory.register_embedding(MODEL_TYPE, LocalBGE)
