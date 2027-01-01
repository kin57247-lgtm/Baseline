"""TimeQA-Hard adapter for TH-RAG's native GraphRAG.answer and Retriever.retrieve."""
import json
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
import re
import time
from types import SimpleNamespace

import timeqa_api as api
import timeqa_job as job
import complextr_log as log
import timeqa_data as data
import timeqa_graph as shared
from generate.graph_based_rag_short import GraphRAG, ANSWER_PROMPT, SHORT_SYSTEM_PROMPT
from generate.Retriever import Retriever


class TracedIndex:
    """Record FAISS scores before the native entity filter and K1 cutoff."""

    def __init__(self, index):
        self.index = index
        self.ntotal = index.ntotal

    def search(self, vector, k):
        scores, ids = self.index.search(vector, k)
        log.CURRENT.get().setdefault("faiss", []).append(
            [
                dict(edge_index=int(idx), score=float(score), rank=rank)
                for rank, (idx, score) in enumerate(zip(ids[0], scores[0], strict=True), 1)
                if idx >= 0
            ]
        )
        return scores, ids


class TracedRetriever(Retriever):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.embedder._embed = lambda text: shared.bge_m3.encode([text], batch_size=1)[0]
        self.embedder.index = TracedIndex(self.embedder.index)

    def retrieve(self, *args, **kwargs):
        state = log.CURRENT.get()
        started = time.perf_counter()
        try:
            state["retrieval"] = super().retrieve(*args, **kwargs)
            return state["retrieval"]
        finally:
            state["retrieval_s"] = time.perf_counter() - started


class ShortAnswer(GraphRAG):
    """Use the original short-answer entry, injecting paths and the logged online transport."""

    def __init__(self, retriever, windows):
        self.dataset_name = data.DATASET
        self.retriever = retriever
        self.config = retriever.experiment
        self.default_top_k1, self.default_top_k2 = self.config.top_k1, self.config.top_k2
        self.answer_prompt, self.system_prompt = ANSWER_PROMPT, SHORT_SYSTEM_PROMPT
        self.temperature, self.max_output_tokens = None, self.config.answer_max_tokens
        self.chunk_map = {cid: w["content"] for cid, w in windows.items()}
        self.client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=self.send)))

    def compose_context(self, chunk_ids, edges_meta):
        context = super().compose_context(chunk_ids, edges_meta)
        log.CURRENT.get()["context"] = context
        return context

    def send(self, *, messages, model, temperature, max_tokens):
        if model != self.config.chat_model or max_tokens != api.LIMITS["answer"] or temperature is not None:
            raise ValueError("Unexpected answer parameters")
        # Only the pinned online fields go on the wire. Retain the unstripped response.
        content = self.retriever.client.complete("answer", messages, evidence=log.CURRENT.get()["context"])
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=content))])

    def _count_tokens(self, text):
        return api.proxy_tokens(text)


def open_retriever(directory, workers, client):
    graph, gexf, kv, vectors, payloads, _, _ = shared.paths(directory)
    cfg = SimpleNamespace()
    api.configure(cfg)
    return TracedRetriever(
        gexf_path=str(gexf),
        json_path=str(graph),
        kv_json_path=str(kv),
        index_path=str(vectors),
        payload_path=str(payloads),
        embedding_model=cfg.embed_model,
        openai_api_key=None,
        client=client,
        thread_workers=workers,
        experiment=cfg,
    )


def source_table(directory, docs, windows, expected):
    mapping = shared.paths(directory)[-1]
    rows = [json.loads(line) for line in mapping.read_bytes().splitlines()]
    if len(rows) != expected:
        raise ValueError("Invalid vector source count")
    for i, row in enumerate(rows):
        if row["vector_id"] != i or row["selected_chunk_id"] not in {s["chunk_id"] for s in row["sources"]}:
            raise ValueError(f"Invalid source mapping for vector {i}")
        for src in row["sources"]:
            doc = src["document_id"]
            w = windows[src["chunk_id"]]
            a, b = src["start"], src["end"]
            if not (
                doc == w["document_id"]
                and w["start"] <= a < b <= w["end"]
                and data.text_hash(docs[doc]["text"][a:b]) == src["source_sha256"]
            ):
                raise ValueError(f"Source mismatch for vector {i}")
    return rows


def evidence(state, windows, sources, sent):
    """Keep the ranked edge list distinct from the chunks-first prompt order."""
    retrieval = state.get("retrieval")
    if not retrieval:
        return [], [], ""
    edges, chunks = retrieval["edges"], retrieval["chunks"]
    selected = (
        [c["edge_index"] for c in state["searches"][-1]["candidates"] if c["decision"] == "selected"]
        if edges
        else []
    )
    ranked = []
    for i, (edge, vector_id) in enumerate(zip(edges, selected, strict=True), 1):
        row = sources[vector_id]
        if edge["rank"] != i or edge["chunk_id"] != row["selected_chunk_id"]:
            raise ValueError("Retrieval order or provenance mismatch")
        ranked.append(
            dict(
                rank=i,
                unit_id=f"edge:{vector_id}",
                kind="edge",
                score=edge["score"],
                sources=row["sources"],
                source=edge["source"],
                target=edge["target"],
                label=edge["label"],
                sentence=edge["sentence"],
            )
        )
    if not sent:
        return ranked, [], ""
    context = state["context"]
    delivered = []
    cursor = 0

    def add(unit, text):
        nonlocal cursor
        if delivered:
            if context[cursor : cursor + 2] != "\n\n":
                raise ValueError("Unexpected context delimiter")
            cursor += 2
        end = cursor + len(text)
        if context[cursor:end] != text:
            raise ValueError("Evidence differs from native prompt")
        delivered.append(
            dict(unit, rank=len(delivered) + 1, context_start=cursor, context_end=end, text=text)
        )
        cursor = end

    for i, cid in enumerate(chunks, 1):
        w = windows[cid]
        src = {k: w[k] for k in ("document_id", "chunk_id", "start", "end", "source_sha256")}
        add(dict(unit_id=cid, kind="chunk", score=None, sources=[src]), f"[Chunk {i}]\n{w['content']}")
    for unit in ranked:
        add(
            unit,
            f"[Evidence {unit['rank']}]\n{unit['source']} --{unit['label']}--> {unit['target']}\n{unit['sentence']}",
        )
    if cursor != len(context):
        raise ValueError("Unmapped answer context")
    return ranked, delivered, context


ABSTAIN = re.compile(
    r"^(?:i (?:do not|don't|cannot|can't|am unable to) (?:know|determine|answer|find|infer|tell|have enough)|"
    r"(?:there is )?(?:insufficient|not enough) (?:information|evidence|data|context)|"
    r"(?:the )?(?:provided |given )?(?:context|evidence|information|documents?|text|passages?) "
    r"(?:does not|doesn't|do not|don't) (?:contain|provide|mention|state|specify|include|indicate)|"
    r"(?:not (?:mentioned|specified|provided|stated|available|disclosed|given|found)|"
    r"unknown|unanswerable|cannot be determined)(?:[.!]?$| (?:in|from|by|based on) )|无法回答|信息不足)",
    re.I,
)


def visible_response(row):
    try:
        message = row["receipt"]["choices"][0]["message"]
        value = message.get("content") or message.get("refusal")
        return value if isinstance(value, str) else ""
    except (KeyError, IndexError, AttributeError, TypeError):
        return ""


def process(root, query, dependency, retriever, windows, sources):
    qid, question = query["query_id"], query["query"]
    ledger = root / "ledger"
    start = time.perf_counter()
    with log.scope(ledger, qid, dependency) as state:
        try:
            value, _, _ = ShortAnswer(retriever, windows).answer(question)
            error = None
        except (RuntimeError, ValueError, TypeError, KeyError, IndexError) as exc:
            value = ""
            error = type(exc).__name__
            # Fail fast for local faults such as encoder load errors. No extra model calls.
            if not any(
                (ledger / "requests" / (rid + ".json")).exists()
                and log.read(ledger / "requests" / (rid + ".json"))["status"] != "OK"
                for rid in state["calls"]
            ):
                raise
    elapsed = time.perf_counter() - start
    requests = []
    references = []
    for rid, stage in state["calls"].items():
        path = ledger / "requests" / (rid + ".json")
        row = log.read(path)
        if (
            row["item"] != qid
            or row["stage"] != stage
            or row["fingerprint"] != log.digest([dependency, row["request"]])
            or row["request"] != api.payload(stage, row["request"]["messages"])
        ):
            raise RuntimeError("Changed request or cache dependency")
        references.append(
            dict(
                stage=stage,
                request_id=rid,
                attempt_id=row.get("attempt_id"),
                request_attempts=row.get("attempt", 1),
                record=path.relative_to(root).as_posix(),
                request_sha256=log.digest(row["request"]),
                file_sha256=log.checksum(path),
                status=row["status"],
                http_status=row.get("http_status"),
                reason=row.get("reason"),
            )
        )
        requests.append(row)
    answer = next((r for r in requests if r["stage"] == "answer"), None)
    bad = [r for r in requests if r["status"] != "OK"]
    raw = visible_response(answer) if answer else value
    if bad:
        status = "NO_RECEIPT" if any(r["status"] == "UNKNOWN" for r in bad) else "FAILED"
        error = ", ".join(
            f"{r['stage']} {r['status']} {r.get('reason') or r.get('http_status') or ''}".strip()
            for r in bad
        )
    elif error or not raw.strip():
        status, error = "FAILED", error or "Empty answer"
    else:
        status = "ABSTAIN" if not answer or ABSTAIN.match(raw.strip()) else "OK"
    sent = bool(answer and answer.get("started_at") and answer["status"] != "NOT_SENT")
    ranked, delivered, context = evidence(state, windows, sources, sent)
    reason = None
    if not delivered:
        reason = (
            "capacity_rejected"
            if answer and answer["status"] == "NOT_SENT"
            else "empty_retrieval"
            if state.get("retrieval")
            else "retrieval_failed"
        )
    position = None
    if sent:
        prompt = answer["request"]["messages"][-1]["content"]
        if prompt != ANSWER_PROMPT.replace("{{question}}", question).replace("{{context}}", context):
            raise ValueError("Unexpected final prompt")
        position = dict(
            message_index=1, start=prompt.index(context), end=prompt.index(context) + len(context)
        )
    ref = f"ledger/questions/{log.digest(qid)}.json"
    trace = f"provenance/queries/{log.digest(qid)}.json"
    receipt = answer.get("receipt") if answer else None
    usage = receipt.get("usage") if isinstance(receipt, dict) else None
    result = dict(
        task_id=data.TASK,
        query_id=qid,
        question=question,
        status=status,
        raw_response=raw,
        answer=raw if status in ("OK", "ABSTAIN") else "",
        answer_items=None,
        ledger_ref=ref,
        error=error,
        answer_context=context,
        context_sha256=data.text_hash(context),
        context_position=position,
        ranked=ranked,
        delivered=delivered,
        no_delivery_reason=reason,
        no_ranking_reason=None if ranked else reason,
        usage=usage,
        latency_ms=round(elapsed * 1000, 3),
        retrieval_status="OK" if state.get("retrieval") else "FAILED",
        trace_ref=trace,
        answer_http_status=answer.get("http_status") if answer else None,
        delivery_confirmed=bool(answer and answer.get("http_status") == 200),
    )
    log.write(
        root / trace,
        dict(
            query_id=qid,
            publication_date=None,
            time_module=None,
            retrieval=state.get("retrieval"),
            retrieval_s=state.get("retrieval_s"),
            searches=state.get("searches", []),
            faiss=state.get("faiss", []),
            local_fallbacks=state["local_fallbacks"],
            evidence_tokens=answer.get("evidence_tokens") if answer else None,
            request_tokens=answer.get("request_tokens") if answer else None,
            capacity_rejection=reason == "capacity_rejected",
        ),
    )
    stop = not api.RETRIES and any(
        r["status"] == "MODEL_MISMATCH" or r.get("http_status") in (401, 402, 403, 429) for r in requests
    )
    log.write(
        root / ref,
        dict(
            query_id=qid,
            dependency=dependency,
            calls=references,
            result=result,
            trace_sha256=log.checksum(root / trace),
            result_sha256=log.digest(result),
        ),
    )
    return result, stop


def restore(root, questions, dep):
    rows = {}
    for q in questions:
        qid = q["query_id"]
        path = root / "ledger" / "questions" / (log.digest(qid) + ".json")
        if not path.exists():
            continue
        rec = log.read(path)
        result = rec["result"]
        if (
            rec["dependency"] != dep
            or rec["query_id"] != qid
            or result["query_id"] != qid
            or result["question"] != q["query"]
            or rec["result_sha256"] != log.digest(result)
            or log.checksum(root / result["trace_ref"]) != rec["trace_sha256"]
        ):
            raise RuntimeError("Changed saved question: " + qid)
        for c in rec["calls"]:
            p = root / c["record"]
            if log.checksum(p) != c["file_sha256"]:
                raise RuntimeError("Changed saved receipt: " + qid)
            row = log.read(p)
            if (
                row["fingerprint"] != log.digest([dep, row["request"]])
                or row["item"] != qid
                or row["request_id"] != log.digest([qid, row["stage"], row["branch"]])
                or row["request"] != api.payload(row["stage"], row["request"]["messages"])
            ):
                raise RuntimeError("Wrong saved request: " + qid)
        rows[qid] = result
    return rows


def collect(root, selected, rows, dep, retriever, windows, sources, workers):
    todo = iter(q for q in selected if q["query_id"] not in rows)
    jobs = set()
    stopped = False
    unknown = 0
    if job.CURRENT:
        saved = [q["query_id"] for q in selected if q["query_id"] in rows]
        held = sum(rows[k]["status"] in ("FAILED", "NO_RECEIPT") for k in saved)
        for qid in saved:
            job.CURRENT.record(qid, rows[qid])
        job.CURRENT.begin("逐题问答", len(selected), len(saved) - held, held)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        while True:
            while not stopped and len(jobs) < workers:
                q = next(todo, None)
                if q is None:
                    break
                jobs.add(pool.submit(process, root, q, dep, retriever, windows, sources))
            if not jobs:
                break
            done, jobs = wait(jobs, timeout=30, return_when=FIRST_COMPLETED)
            for future in done:
                row, halt = future.result()
                rows[row["query_id"]] = row
                if job.CURRENT:
                    job.CURRENT.record(row["query_id"], row, row["latency_ms"] / 1000)
                unknown = unknown + 1 if row["status"] == "NO_RECEIPT" else 0
                stopped = stopped or halt or (not api.RETRIES and unknown >= 3)
    return stopped
