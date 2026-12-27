"""Pinned BGE-M3, local files only. The same encoder serves all three vector stores."""
import hashlib
import os

from complextr_data import ROOT, check


def local_embedding(config, batch_size=4):
    os.environ.update(HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', HF_HUB_DISABLE_TELEMETRY='1')
    import torch
    from sentence_transformers import SentenceTransformer
    from hypergraphrag.utils import EmbeddingFunc

    folder = ROOT.parent / 'models' / config['repo_id'] / config['revision']
    for name, field in [('pytorch_model.bin', 'pytorch_model_bin_sha256'),
                        ('1_Pooling/config.json', 'pooling_config_sha256')]:
        with (folder / name).open('rb') as f:
            check(hashlib.file_digest(f, 'sha256').hexdigest() == config[field], name)
    model = SentenceTransformer(str(folder), device='cuda', local_files_only=True,
                                trust_remote_code=False).float().eval()
    check(model.max_seq_length == 8192 and model[1].pooling_mode_cls_token, 'Invalid BGE configuration')
    check(not model.default_prompt_name, 'Embedding prefix enabled')

    async def embed(texts):
        lengths = model.tokenizer(list(texts), padding=False, truncation=False)['input_ids']
        check(all(len(tokens) <= 8192 for tokens in lengths), 'BGE input exceeds 8192 tokens')
        v = model.encode(list(texts), batch_size=batch_size, normalize_embeddings=True,
                         show_progress_bar=False, convert_to_tensor=True)
        check(v.dtype == torch.float32 and v.is_cuda and v.shape == (len(texts), 1024), 'BGE vectors')
        check(torch.isfinite(v).all() and torch.allclose(v.norm(dim=1), torch.ones_like(v[:, 0]),
                                                        atol=1e-6), 'Invalid embedding norm')
        return v.cpu().numpy()

    return EmbeddingFunc(1024, 8192, embed, concurrent_limit=1)
