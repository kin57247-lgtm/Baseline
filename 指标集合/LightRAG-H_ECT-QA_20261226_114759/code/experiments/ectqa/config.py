"""Pinned, local-only resources. Corpus loading never opens the question file."""
import asyncio
import hashlib
import importlib.metadata as metadata
import json
import os
import subprocess
import sys
import tempfile
from collections import defaultdict
from pathlib import Path
from threading import Lock

os.environ.update(
    HF_HUB_OFFLINE="1",
    TRANSFORMERS_OFFLINE="1",
    HF_HUB_DISABLE_TELEMETRY="1",
    PYTHON_DOTENV_DISABLED="1",
    TOKENIZERS_PARALLELISM="false",
)
from ..complextr329 import ledger as log, ssl_compat  # noqa: F401
import numpy as np
import tiktoken

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
TASK = "ect__LightRAG-H"
RUN = ROOT / "results" / TASK / "ect384_v2"
GRAPH = RUN / "provenance" / "shared_graph"
LEDGER = RUN / "ledger"
NS = "ect384"
PACK = ROOT.parent / "baseline_handoff_3057212701c8"
DATA = PACK / "data" / NS
PIN = "3057212701c83e5f68fb9d37d9942fe5decc2a2816eda56b1491d16a1314b78e"


def check(ok: bool, message: str) -> None:
    if not ok:
        raise ValueError(message)


check(log.checksum(PACK / "manifest.json") == PIN, "Handoff manifest changed")
HASHES = log.read(PACK / "manifest.json")


def verified(name: str) -> Path:
    path = PACK / name
    check(log.checksum(path) == HASHES[name], "Input changed: " + name)
    return path


SPEC = log.read(verified("config.json"))
COMMON = SPEC["common"]
METHOD = SPEC["methods"]["LightRAG-H"]
ROLES = COMMON["model_roles"]
BGE = ROLES["embedding"]
MODEL = ROOT.parent / "models" / BGE["repo_id"] / BGE["revision"]
BATCH = 4
LIMITS = {
    k: METHOD[k]
    for k in (
        "top_k",
        "chunk_top_k",
        "max_entity_tokens",
        "max_relation_tokens",
        "max_total_tokens",
    )
}
QUERY = {**LIMITS, **{k: METHOD[k] for k in ("mode", "response_type", "enable_rerank")}}
INPUTS = {
    f: HASHES["data/ect384/" + f] for f in ("windows.jsonl", "documents.jsonl", "queries.jsonl")
}


def tokenizer():
    name = "fb374d419588a4632f3f557e76b4b70aebbca790"
    expected = "446a9538cb6c348e3516120d7c08b09f57c36495e2acfffe59a5bf8b0cfb1a2d"
    for root in (
        os.getenv("TIKTOKEN_CACHE_DIR"),
        Path.home() / "AppData/Local/Temp/data-gym-cache",
        Path(tempfile.gettempdir()) / "data-gym-cache",
    ):
        if root and (Path(root) / name).is_file() and log.checksum(Path(root) / name) == expected:
            os.environ["TIKTOKEN_CACHE_DIR"] = str(root)
            return tiktoken.get_encoding("o200k_base")
    raise FileNotFoundError("Set TIKTOKEN_CACHE_DIR to a verified local o200k_base cache")


def rows(path: Path) -> list:
    return [json.loads(s) for s in path.read_bytes().splitlines() if s.strip()]


def corpus() -> tuple:
    from lightrag.utils_pipeline import make_custom_chunk_id
    from lightrag.chunk_schema import strip_internal_multimodal_markup_for_extraction
    from lightrag.utils import sanitize_text_for_encoding

    docs = {d["document_id"]: d for d in rows(verified("data/ect384/documents.jsonl"))}
    groups = defaultdict(list)
    ids = set()
    keys = set()
    for w in rows(verified("data/ect384/windows.jsonl")):
        did = w["document_id"]
        text = w["text"]
        check(text and docs[did]["text"][w["start"] : w["end"]] == text, "Window offset mismatch")
        cid = make_custom_chunk_id(did, text)
        check(cid not in ids and w["chunk_id"] not in keys, "Duplicate chunk")
        ids.add(cid)
        keys.add(w["chunk_id"])
        fragment = sanitize_text_for_encoding(
            strip_internal_multimodal_markup_for_extraction(text), strip=False
        )
        groups[did].append(
            dict(
                **w,
                native_id=cid,
                fragment=fragment,
                source_sha256=hashlib.sha256(text.encode()).hexdigest(),
            )
        )
    check(
        len(docs) == 384 and len(ids) == 697 and groups.keys() == docs.keys(), "Incomplete corpus"
    )
    return docs, groups


def sources(groups: dict) -> list:
    return [
        dict(
            **{k: v for k, v in w.items() if k not in {"text", "fragment"}},
            extraction_text_sha256=hashlib.sha256(w["fragment"].encode()).hexdigest(),
        )
        for group in groups.values()
        for w in group
    ]


def runtime() -> dict:
    from lightrag import LightRAG, QueryParam
    from lightrag.prompt import PROMPTS
    import inspect

    def git(*args):
        return subprocess.check_output(
            ["git", "-c", "safe.directory=" + ROOT.as_posix(), *args], cwd=ROOT, text=True
        ).strip()

    check(
        git("rev-parse", "HEAD") == METHOD["commit"]
        and not git("status", "--porcelain", "--", "lightrag"),
        "Unexpected LightRAG checkout",
    )
    check(
        Path(inspect.getfile(LightRAG)).resolve().parent == ROOT / "lightrag", "Unexpected import"
    )
    versions = {}
    for line in (HERE / "requirements.lock").read_text(encoding="utf-8-sig").splitlines():
        name, v = line.split("==")
        versions[name] = metadata.version(name)
        check(versions[name] == v, "Version mismatch: " + name)
    for name, v in BGE["reference_encoding_environment"].items():
        if name != "batch_size":
            check(versions[name] == v, name)
    check(versions["tiktoken"] == COMMON["tiktoken_version"], "Tokenizer mismatch")
    params = QueryParam(**QUERY, stream=False)
    check(all(getattr(params, k) == v for k, v in QUERY.items()), "Unexpected query parameters")
    check(
        COMMON["automatic_retries"] == 0
        and METHOD["gleaning"] == 0
        and not METHOD["enable_rerank"],
        "Protocol changed",
    )
    files = [
        *HERE.glob("*.py"),
        HERE / "requirements.lock",
        Path(log.__file__),
        Path(ssl_compat.__file__),
    ]
    model_files = {
        f.relative_to(MODEL).as_posix(): log.checksum(f) for f in MODEL.rglob("*") if f.is_file()
    }
    for name, key in [
        ("pytorch_model.bin", "pytorch_model_bin_sha256"),
        ("1_Pooling/config.json", "pooling_config_sha256"),
    ]:
        check(model_files.get(name) == BGE[key], "BGE snapshot mismatch: " + name)
    return dict(
        python=sys.version,
        packages=versions,
        model_files=model_files,
        protocol_sha256=PIN,
        task_id=TASK,
        method=METHOD,
        common=COMMON,
        embedding_batch_size=BATCH,
        code={f.relative_to(ROOT).as_posix(): log.checksum(f) for f in files},
        prompt_hashes={k: log.digest(v) for k, v in PROMPTS.items()},
    )


_lock = Lock()
_model = None


def model():
    global _model
    if _model is None:
        import torch
        from sentence_transformers import SentenceTransformer

        encoder = (
            SentenceTransformer(
                str(MODEL),
                device="cuda" if torch.cuda.is_available() else "cpu",
                local_files_only=True,
                trust_remote_code=False,
            )
            .float()
            .eval()
        )
        check(
            encoder.max_seq_length == 8192
            and encoder[1].pooling_mode_cls_token
            and encoder.get_sentence_embedding_dimension() == 1024
            and not encoder.default_prompt_name,
            "Unexpected BGE settings",
        )
        _model = encoder
    return _model


def lengths(texts: list) -> list:
    counts = model().tokenizer(texts, truncation=False, padding=False, return_length=True)["length"]
    check(max(counts) <= 8192, "BGE input exceeds 8192 tokens; refusing truncation")
    return counts


def encode(texts: list, batch: int = BATCH) -> np.ndarray:
    with _lock:
        lengths(texts)
        v = model().encode(
            texts,
            batch_size=batch,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )
        check(
            v.shape == (len(texts), 1024)
            and v.dtype == np.float32
            and np.allclose(np.linalg.norm(v, axis=1), 1, atol=1e-5),
            "Invalid BGE vectors",
        )
        return v


async def embed(texts: list, **kwargs):
    return await asyncio.to_thread(encode, texts)
