"""TG-RAG runtime. No credentials are read or network requests made at import."""
import asyncio
import json
import os
import time
import uuid
from dataclasses import asdict

import httpx
import tiktoken

from tgrag.src.config.prompts import get_prompts
from tgrag.src.core.types import QueryParam
from tgrag.src.temporal.normalization import get_temporal_normalizer
from tgrag.src.temporal_graphrag import TemporalGraphRAG
from tgrag.src.utils.types import EmbeddingFunc

from .materials import ROOT, check, digest, read, sha
from .ledger import BuildLedger
from .providers import resolve

TEMPLATES = {
    "build": ("temporal_entity_extraction_new", "summarize_entity_descriptions", "community_report"),
    "online": ("extract_timestamp_in_query", "extract_temporal_hierarchy", "local_rag_response"),
}


def log(path, record):
    with path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(record, ensure_ascii=False) + "\n")


def local_bge(spec, device="cpu"):
    import torch
    from transformers import AutoTokenizer, AutoModel

    folder = ROOT.parent / "models" / spec["repo_id"] / spec["revision"]
    hashes = {}
    for name, key in (("pytorch_model.bin", "pytorch_model_bin_sha256"),
                      ("1_Pooling/config.json", "pooling_config_sha256")):
        hashes[name] = sha(folder / name)
        check(hashes[name] == spec[key], f"BGE checksum mismatch: {name}")
    check(read(folder / "1_Pooling/config.json")["pooling_mode_cls_token"], "Expected CLS")
    options = dict(local_files_only=True, trust_remote_code=False)
    tokenizer = AutoTokenizer.from_pretrained(folder, **options)
    model = AutoModel.from_pretrained(folder, **options, use_safetensors=False,
                                      dtype=torch.float32).to(device).eval()
    limit = spec["max_seq_length_bge_tokens"]
    check(model.config.hidden_size == spec["dimension"] == 1024, "BGE size")
    check(model.dtype == torch.float32 and limit == 8192, "BGE precision or length")

    async def encode(texts):
        batch = tokenizer(texts, padding=True, truncation=False, return_tensors="pt")
        check(batch["input_ids"].shape[1] <= limit, "BGE limit exceeded, truncation disabled")
        with torch.inference_mode():
            cls = model(**batch.to(device)).last_hidden_state[:, 0]
            return torch.nn.functional.normalize(cls, dim=1).cpu().numpy()

    return EmbeddingFunc(spec["dimension"], limit, encode), hashes


def proxy(value):
    text = json.dumps(value, ensure_ascii=False, sort_keys=True)
    return len(tiktoken.get_encoding("o200k_base").encode(text, disallowed_special=())) + 32


def completion(common, stage, ledger, *, live=False, transport=None):
    """Live clients resolve the selected role. Offline clients never load credentials."""
    mock = isinstance(transport, httpx.MockTransport)
    check((mock and not live) or (transport is None and live), "Select live or mock transport")
    spec = common["model_roles"][stage]
    endpoint, key = resolve(common, stage) if live else (spec["chat_completions_url"], None)
    prompts = get_prompts()
    slots = asyncio.Semaphore(common["max_concurrent_api_calls_per_account"])
    headers = {} if mock else {"Authorization": "Bearer " + key}
    client = httpx.AsyncClient(transport=transport or httpx.AsyncHTTPTransport(retries=0, trust_env=False),
                               headers=headers, timeout=600, trust_env=False, follow_redirects=False)

    async def call(prompt, system_prompt=None, history_messages=None, hashing_kv=None,
                   max_tokens=None, response_format=None, build_source=None):
        # The pinned templates have unique literal first two lines. Reject unknown prompts.
        rendered = system_prompt or prompt
        matches = [name for name in TEMPLATES[stage]
                   if rendered.startswith("\n".join(prompts[name].splitlines()[:2]))]
        check(len(matches) == 1, "Unexpected or ambiguous native prompt")
        name = matches[0]
        messages = [{"role": "system", "content": system_prompt}] if system_prompt else []
        messages.extend(history_messages or [])
        messages.append({"role": "user", "content": prompt})
        body = dict(model=spec["model"], reasoning_effort=spec["reasoning_effort"],
                    n=spec["n"], stream=spec["stream"], messages=messages)
        if stage == "build":
            body.update(max_tokens=spec["physical_output_limit"], thinking=spec["thinking"])
            if response_format:
                body["response_format"] = response_format
        else:
            body["max_completion_tokens"] = (common["answer_output_limit"] if system_prompt
                                              else common["planning_output_limit"])
        req = client.build_request("POST", endpoint, json=body)
        wire = json.loads(req.content)
        size = proxy(wire)
        if system_prompt:
            check(size <= common["answer_request_proxy_limit"], "Answer request over limit")
        rid = uuid.uuid4().hex
        meta = dict(id=rid, event="prepared", stage=stage, mock=mock, template=name,
                    template_sha256=digest(prompts[name].encode()),
                    entity_types=prompts["DEFAULT_ENTITY_TYPES"], source=build_source,
                    native_summary_target=max_tokens, url=str(req.url), body=wire,
                    body_sha256=digest(req.content), proxy_tokens=size)
        if isinstance(ledger, BuildLedger):
            check(build_source is not None, "Missing build source")
            return await ledger.send(client, req, meta)
        async with slots:
            log(ledger, meta)
            started = time.monotonic()
            try:
                response = await client.send(req)
                raw = response.text.replace(key, "[REDACTED]") if key else response.text
                log(ledger, dict(id=rid, event="receipt", http_status=response.status_code,
                                 elapsed=time.monotonic() - started, raw=raw, mock=mock))
                response.raise_for_status()
                result = json.loads(raw)
                choice = result["choices"][0]
                check(choice["finish_reason"] == "stop", "Incomplete completion")
                text = choice["message"]["content"]
                check(isinstance(text, str) and text.strip(), "Missing completion")
                return text
            except Exception as error:
                log(ledger, dict(id=rid, event="error", kind=type(error).__name__, mock=mock))
                raise

    return call, client


def create_graph(cfg, directory, embed, call):
    method = cfg["methods"]["TG-RAG"]
    os.environ["TEMPORAL_RAG_ENABLE_SEASONAL_MATCHING"] = "0"
    check(get_temporal_normalizer()._enhanced_normalizer.enable_seasonal_matching is False,
          "Unexpected seasonal matching")
    limit = cfg["common"]["max_concurrent_api_calls_per_account"]
    return TemporalGraphRAG(
        working_dir=str(directory), embedding_func=embed, embedding_batch_num=16,
        embedding_func_max_async=1, best_model_func=call, cheap_model_func=call,
        best_model_max_async=limit, cheap_model_max_async=limit, enable_llm_cache=False,
        entity_extract_max_gleaning=method["entity_extract_max_gleaning"],
        enable_community_summary=method["enable_community_summary"],
        enable_incremental=method["enable_incremental"], chunk_token_size=3000,
        chunk_overlap_token_size=300,
        addon_params=dict(build_attempts=1, trace_build=True,
                          use_enhanced_retrieval=method["use_enhanced_retrieval"]),
    )


async def insert_corpus(graph, docs, chunks):
    check(len(docs) == 305 and len(chunks) == 381, "Invalid Temporal305 input")
    await graph.ainsert(docs, fixed_chunks=chunks)


async def ask(graph, cfg, item, trace):
    params = QueryParam.from_config(cfg["methods"]["TG-RAG"])
    check(params.mode == "local" and params.sub_graph and not params.mix_relation
          and params.seed_node_method == "relations", "Expected native relation PPR")
    log(trace, dict(query_id=item["query_id"], query_param=asdict(params),
                    community_summary=graph.enable_community_summary))
    return await graph.aquery(item["question"], param=params)
