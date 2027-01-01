"""Build the native shared TH-RAG graph and its local sentence index from checkpoints."""
from collections import Counter, defaultdict
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
import time
import re
import timeqa_api as api
import timeqa_job as job
from index.graph_construction import EXTRACTION_PROMPT, call_model, parse_triples_response

import faiss
import numpy as np
from tqdm import tqdm

import complextr_log as log
import timeqa_data as data
import timeqa_bge as bge_m3
from index.edge_embedding import EdgeEmbedderFAISS
from index.json_to_gexf import clean_id, convert_json_to_gexf

PREFIX = "TH-RAG_TimeQA-Hard"
SUFFIXES = (
    "graph.json",
    "graph.gexf",
    "kv_store.json",
    "edge_index.faiss",
    "edge_payloads.npy",
    "documents.json",
    "vector_sources.jsonl",
)


def paths(directory):
    return [directory / f"{PREFIX}_{s}" for s in SUFFIXES]


def verify(directory, dependency):
    info = log.read(directory / "shared_graph.json")
    if info["dependency"] != dependency:
        raise RuntimeError("Graph dependency changed")
    for path in paths(directory):
        if log.checksum(path) != info["files"][path.name]:
            raise RuntimeError("Shared graph artifact changed: " + path.name)
    return info


def source_map(blocks, windows, payloads):
    # Native GEXF is undirected and combines repeated edges. Preserve the actual
    # contributing windows even when the same sentence occurs in several places.
    origins = defaultdict(dict)
    for block in blocks:
        cid = block["chunk_id"]
        for n, t in enumerate(block["triples"]):
            left, _, right = t["triple"]
            pair = frozenset("entity_" + clean_id(label) for label in (left, right))
            sentence = t["sentence"]
            if isinstance(sentence, list):
                sentence = " ".join(s.strip() for s in sentence)
            for part in sentence.strip().split(" / "):
                origins[pair, part.strip()].setdefault(cid, []).append(n)
    for i, edge in enumerate(payloads):
        pair = frozenset((edge["source_id"], edge["target_id"]))
        sentence = edge["sentence"]
        refs = []
        for cid, numbers in origins[pair, sentence].items():
            w = windows[cid]
            pos = w["content"].find(sentence)
            exact = pos >= 0 and w["content"].count(sentence) == 1
            a = w["start"] + pos if exact else w["start"]
            refs.append(
                dict(
                    chunk_id=cid,
                    document_id=w["document_id"],
                    triple_indices=numbers,
                    start=a,
                    end=a + len(sentence) if exact else w["end"],
                    source_sha256=data.text_hash(sentence) if exact else w["source_sha256"],
                    granularity="sentence" if exact else "window",
                )
            )
        if not refs:
            raise ValueError(f"Missing original source of vector {i}")
        # Preserve the native choice if verified. Avoid mapping a sentence to an
        # unrelated edge when the sentence-only lookup collides or returns None.
        if edge.get("chunk_id") not in {ref["chunk_id"] for ref in refs}:
            edge["chunk_id"] = refs[0]["chunk_id"]
        yield dict(vector_id=i, selected_chunk_id=edge["chunk_id"], sources=refs)


def cached_embeddings(previous, edges):
    """Only reuse FP32 vectors for byte-identical BGE inputs from a verified index."""
    if previous is None:
        return {}, None
    folder, key = previous
    info = verify(folder, key)
    _, _, _, vectors, payload, _, _ = paths(folder)
    old = faiss.deserialize_index(np.fromfile(vectors, dtype=np.uint8))
    items = np.load(payload, allow_pickle=True)
    if not (old.ntotal == len(items) == info["vectors"] and old.d == 1024):
        raise ValueError("Inconsistent cached index")
    lookup = {v["sentence"]: i for i, v in enumerate(items)}
    return {i: lookup[e["sentence"]] for i, e in enumerate(edges) if e["sentence"] in lookup}, old


def publish(directory, docs, windows, records, dependency, batch_size, previous=None):
    root = directory.parents[1]
    if (directory / "shared_graph.json").exists():
        return verify(directory, dependency)
    if set(records) != set(windows):
        raise RuntimeError("Pending windows. Refusing to publish a pilot as the shared graph.")
    blocks = [{k: v for k, v in records[cid]["result"].items() if k != "content"} for cid in windows]
    failures = [cid for cid in windows if records[cid]["failed"]]
    if not any(b["triples"] for b in blocks):
        raise RuntimeError("No usable triples. See ledger and failed_windows.jsonl.")
    directory.mkdir(parents=True, exist_ok=True)
    graph, gexf, kv, vectors, payload, documents, mapping = paths(directory)
    log.write(documents, docs)
    log.write(kv, windows)
    log.write(graph, blocks)
    convert_json_to_gexf(str(graph), str(gexf))
    index = EdgeEmbedderFAISS(str(gexf), str(graph), "BAAI/bge-m3", None, str(vectors), str(payload))
    edges = index.edge_records
    if not edges:
        raise RuntimeError("No predicate sentences for FAISS")
    log.write(mapping, source_map(blocks, windows, edges), lines=True)
    cache, old = cached_embeddings(previous, edges)
    job.event(f"复用 {len(cache)} 个向量，待编码 {len(edges)-len(cache)} 条句边", "BGE-M3 索引")
    flat = faiss.IndexFlatIP(1024)
    last_update = time.monotonic()
    pending = [i for i in range(len(edges)) if i not in cache]
    matrix = np.empty((len(edges), 1024), dtype=np.float32)
    for i, j in cache.items():
        matrix[i] = old.reconstruct(j)
    for offset in tqdm(range(0, len(pending), batch_size), desc="BGE-M3 batches"):
        ids = pending[offset:offset+batch_size]
        matrix[ids] = bge_m3.encode([edges[i]["sentence"] for i in ids], batch_size=batch_size)
        if time.monotonic() - last_update >= 30:
            job.event(f"新增编码 {offset+len(ids)}/{len(pending)} 条句边")
            last_update = time.monotonic()
    if not np.allclose(np.linalg.norm(matrix, axis=1), 1.0, atol=1e-5):
        raise ValueError("Invalid embedding during merge")
    flat.add(matrix)
    del matrix, old
    job.event(f"已编码 {flat.ntotal}/{len(edges)} 条句边，保存并复核索引", "FAISS 写盘")
    faiss.serialize_index(flat).tofile(str(vectors))
    np.save(str(payload), np.array(edges, dtype=object))
    index.load_index()
    if index.index.ntotal != len(edges) or index.payloads != edges:
        raise RuntimeError("FAISS reload mismatch")
    info = dict(
        dependency=dependency,
        task_id=data.TASK,
        run_id=root.name,
        documents=len(docs),
        windows=len(windows),
        successful=len(windows) - len(failures),
        failed_windows=failures,
        complete=not failures,
        batch_size=batch_size,
        successful_by_model=Counter(r["model"] for r in records.values() if not r["failed"]),
        triples=sum(len(b["triples"]) for b in blocks),
        nodes=index.graph.number_of_nodes(),
        edges=index.graph.number_of_edges(),
        vectors=index.index.ntotal,
        reused_vectors=len(cache),
        encoded_vectors=len(pending),
        previous_index=previous[1] if previous else None,
        offline_empty=[cid for cid, r in records.items() if r.get("offline_empty")],
        dimension=index.index.d,
        files={p.name: log.checksum(p) for p in paths(directory)},
    )
    log.write(directory / "shared_graph.json", info)
    return verify(directory, dependency)


def item_path(root, cid):
    return root / "ledger" / "build" / (log.digest(cid) + ".json")


def verify_call(row, item, dep, text, stage):
    req = row["request"]
    messages = req["messages"]
    if not (
        row["item"] == item
        and row["stage"] == "build"
        and row["request_id"] == log.digest([item, "build", None])
        and row["fingerprint"] == log.digest([dep, req])
        and req == api.payload(stage, messages)
        and messages[0]
        == {"role": "system", "content": "You extract factual triples from text and return valid JSON."}
        and len(messages) == 2
        and messages[1]["role"] == "user"
        and messages[1]["content"] == EXTRACTION_PROMPT.replace("{{document}}", text)
    ):
        raise RuntimeError("Incompatible saved request: " + item)


def rejected(row):
    raw = row.get("receipt")
    error = raw.get("error") if isinstance(raw, dict) else None
    return row["status"] == "REFUSED" or (
        row.get("http_status") == 400 and isinstance(error, dict) and str(error.get("code")) == "1301"
    )


def extract(root, cid, text, dep, allow_terra):
    ledger = root / "ledger"
    attempts = []
    block = None
    row = None
    stages = ("build",)
    if allow_terra:
        saved = log.read(item_path(root, cid))
        attempts = list(saved["attempts"])
        if len(attempts) != 1 or not saved["failed"] or saved["dependency"] != dep:
            raise RuntimeError("Not a saved refusal")
        row = log.read(ledger / "requests" / (attempts[0]["request_id"] + ".json"))
        verify_call(row, cid, dep, text, "build")
        if not rejected(row):
            raise RuntimeError("Only a verified provider refusal is eligible")
        stages = ("answer",)
    for stage in stages:
        supplement = stage == "answer"
        item = cid + ("/terra-1" if supplement else "")
        rid = log.digest([item, "build", None])
        path = ledger / "requests" / (rid + ".json")
        model = api.ROLES["online" if supplement else "build"]["model"]
        if path.exists():
            verify_call(log.read(path), item, dep, text, stage)
        with log.scope(ledger, item, dep) as state:
            try:
                if supplement:
                    state["construction_refusal"] = row["request_id"]
                    raw = api.client_for("online").complete(
                        "answer", row["request"]["messages"], evidence=text
                    )
                    result = dict(
                        chunk_id=cid, content=text, triples=parse_triples_response(raw, strict=True)
                    )
                else:
                    result = call_model(api.client_for("build"), model, text, cid, preserve_window=True)
                error = None
            except (RuntimeError, ValueError, TypeError, KeyError, AttributeError, IndexError) as exc:
                if not path.exists():
                    raise
                error = type(exc).__name__
            row = log.read(path)
            verify_call(row, item, dep, text, stage)
            if error is None:
                if row["receipt"].get("model", model) != model:
                    error = "MODEL_MISMATCH"
                elif not result["triples"]:
                    error = "NO_TRIPLES"
                else:
                    for triple in result["triples"]:
                        s = triple.get("sentence")
                        sentences = s if isinstance(s, list) else [s]
                        if not sentences or not all(
                            isinstance(v, str) and v.strip() for v in triple["triple"] + sentences
                        ):
                            error = "INVALID_EDGE"
                            break
                        triple.pop("chunk_id", None)  # Source identity comes only from the fixed input.
            if error is None:
                block = result
            attempts.append(
                dict(
                    request_id=rid,
                    attempt_id=row.get("attempt_id"),
                    request_attempts=row.get("attempt", 1),
                    request_sha256=log.digest(row["request"]),
                    receipt_file_sha256=log.checksum(path),
                    model=model,
                    status=row["status"],
                    http_status=row.get("http_status"),
                    previous_request_id=state.get("construction_refusal"),
                    reason=row.get("reason") or error,
                    refusal=rejected(row),
                    format=state.get("format"),
                )
            )
        if block is not None:
            break
    if block is not None:
        block.pop("content", None)
    record = dict(
        item=cid,
        source_sha256=data.text_hash(text),
        model=attempts[-1]["model"],
        attempts=attempts,
        dependency=dep,
        calls={a["request_id"]: "build" for a in attempts},
        failed=block is None,
        result=block
        or dict(
            chunk_id=cid,
            triples=[],
            error=attempts[-1]["status"] if attempts[-1]["status"] != "OK" else attempts[-1]["reason"],
        ),
    )
    record["result_sha256"] = log.digest(record["result"])
    log.write(item_path(root, cid), record)
    return record


def empty_year_list(root, rec, window):
    """An empty list is valid for a bare list of years. Never infer events from a title."""
    if not re.fullmatch(r"(?:\s*-\s*[0-9]{4})+\s*", window["content"]):
        return False
    if len(rec["attempts"]) != 1 or rec["result"]["triples"] != []:
        return False
    attempt = rec["attempts"][0]
    path = root / "ledger" / "requests" / (attempt["request_id"] + ".json")
    row = log.read(path)
    if (row.get("http_status") != 200 or row.get("finish_reason") != "stop"
            or row["status"] != "MALFORMED" or row.get("attempt_id") != attempt["attempt_id"]):
        return False
    return row["receipt"]["choices"][0]["message"]["content"].strip() == "[]"


def recover_empty(root, records, windows):
    for cid, rec in records.items():
        if rec["failed"] and empty_year_list(root, rec, windows[cid]):
            rec["offline_empty"] = dict(reason="years_only", original_error=rec["result"]["error"],
                                         attempt_id=rec["attempts"][0]["attempt_id"])
            rec["failed"] = False
            rec["result"] = dict(chunk_id=cid, triples=[], extraction="verified_empty")
            rec["result_sha256"] = log.digest(rec["result"])
            log.write(item_path(root, cid), rec)
            job.event(f"{cid} 离线核验通过，原文仅含年份，保留空三元组列表")
    return [cid for cid, r in records.items() if r.get("offline_empty")]


def restore(root, windows, dep):
    records = {}
    for cid, w in windows.items():
        p = item_path(root, cid)
        if not p.exists():
            continue
        r = log.read(p)
        if (
            r["item"] != cid
            or r["dependency"] != dep
            or r["result"]["chunk_id"] != cid
            or r["source_sha256"] != w["source_sha256"]
            or log.digest(r["result"]) != r["result_sha256"]
            or (r.get("offline_empty") and not empty_year_list(root, r, w))
            or r["failed"] == bool(r["result"]["triples"] or r.get("offline_empty"))
        ):
            raise RuntimeError("Invalid saved window: " + cid)
        for i, a in enumerate(r["attempts"]):
            rp = root / "ledger" / "requests" / (a["request_id"] + ".json")
            if log.checksum(rp) != a["receipt_file_sha256"]:
                raise RuntimeError("Saved receipt changed: " + cid)
            verify_call(
                log.read(rp), cid + ("/terra-1" if i else ""), dep, w["content"], "answer" if i else "build"
            )
        records[cid] = r
    return records


def collect(root, windows, records, dep, args):
    selected = list(windows)[: args.limit]

    def needs_work(cid):
        record = records.get(cid)
        if not record:
            return not args.terra_on_refusal
        return (
            args.terra_on_refusal
            and record["failed"]
            and len(record["attempts"]) == 1
            and record["attempts"][0]["refusal"]
        )

    stopped = False
    consecutive_unknown = 0
    jobs = {}
    queued = [cid for cid in selected if needs_work(cid)]
    todo = iter(queued)
    if job.CURRENT:
        pending = set(queued)
        saved = [cid for cid in selected if cid not in pending]
        held = sum(records[c]["failed"] for c in saved)
        for cid in saved:
            job.CURRENT.record(cid, records[cid])
        job.CURRENT.begin("构图提取", len(selected), len(saved) - held, held)
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        while True:
            while not stopped and len(jobs) < args.workers:
                cid = next(todo, None)
                if cid is None:
                    break
                future = pool.submit(
                    extract, root, cid, windows[cid]["content"], dep, args.terra_on_refusal
                )
                jobs[future] = (cid, time.monotonic())
            if not jobs:
                break
            done, _ = wait(jobs, timeout=30, return_when=FIRST_COMPLETED)
            for future in done:
                cid, started = jobs.pop(future)
                r = records[cid] = future.result()
                if job.CURRENT:
                    job.CURRENT.record(cid, r, time.monotonic() - started)
                a = r["attempts"][-1]
                consecutive_unknown = consecutive_unknown + 1 if a["status"] == "UNKNOWN" else 0
                if not api.RETRIES and (
                    a["http_status"] in (401, 402, 403, 429)
                    or a["status"] == "MODEL_MISMATCH"
                    or consecutive_unknown >= 3
                ):
                    stopped = True
    if stopped:
        raise RuntimeError(
            "Paused after account, quota, model or repeated network errors. Check ledger before resuming."
        )
