"""Sequential online calls, durable send reservations, and native evidence tracing."""
import asyncio
import json
import time
import uuid
from dataclasses import asdict

import httpx

from temporal583.ledger import classify, retry_delay, shared_slot
from temporal583.materials import check, digest, read, save
from temporal583.runtime import QueryParam, TEMPLATES, get_prompts, proxy
from .parser import VERSION, parse

ANSWER = "local_rag_response"
ONLINE_RETRIES = 10


def atomic(path, obj):
    temp = path.with_suffix(path.suffix + ".tmp")
    save(temp, obj)
    temp.replace(path)


def receipt_fields(row):
    try:
        data = json.loads(row.get("receipt") or "{}")
        if not isinstance(data, dict):
            return {}
        choice = (data.get("choices") or [{}])[0]
        msg = choice.get("message") or {}
        return dict(actual_model=data.get("model"), usage=data.get("usage"),
                    response_id=data.get("id"), finish_reason=choice.get("finish_reason"),
                    content=msg.get("content"), refusal=msg.get("refusal"),
                    reasoning=msg.get("reasoning_content", msg.get("reasoning")))
    except (ValueError, TypeError, AttributeError, IndexError, KeyError):
        return {}


class Online:
    """One active question at a time. Native code catches model exceptions."""
    def __init__(self, common, client, directory, url, key, slots=shared_slot, log=None):
        self.common, self.client, self.directory = common, client, directory
        self.url, self.key, self.slots = url, key, slots
        self.spec = common["model_roles"]["online"]
        self.prompts = get_prompts()
        self.log = log

    def begin(self, item):
        self.item, self.calls, self.trace = item, [], {}
        self.attempts = []
        self.error = None
        self.rejection = None
        self.graph_seconds = None
        self.graph_start = None

    @property
    def call(self):
        # TemporalGraphRAG deep-copies dataclass fields, including bound methods.
        # Pass a function so the client and the active trace stay in one session.
        async def complete(prompt, system_prompt=None, hashing_kv=None):
            return await self._dispatch(prompt, system_prompt)
        return complete

    async def _dispatch(self, prompt, system_prompt):
        if self.error or (self.calls and self.calls[-1]["state"] != "SUCCESS"):
            raise RuntimeError("Incomplete planning")
        try:
            return await self._call(prompt, system_prompt)
        except Exception as exc:
            # Never let native fallback text masquerade as an actual receipt.
            if not self.rejection:
                self.error = type(exc).__name__
            raise

    async def _call(self, prompt, system):
        name = TEMPLATES["online"][len(self.calls)]
        template = self.prompts[name]
        check((system or prompt).startswith("\n".join(template.splitlines()[:2])),
              "Unexpected native template")
        answer = name == ANSWER
        check(bool(system) == answer, "Unexpected system message")
        messages = []
        evidence_size = None
        if answer:
            self.graph_seconds = time.monotonic() - self.graph_start
            context = self.trace["context"]
            check(prompt == self.item["question"] and
                  system == template.format(context_data=context, response_type="Multiple Paragraphs"),
                  "Mismatch between native context and final request")
            evidence_size = proxy(context)
            messages.append(dict(role="system", content=system))
        messages.append(dict(role="user", content=prompt))
        body = {k: self.spec[k] for k in ("model", "reasoning_effort", "stream", "n")}
        body.update(messages=messages, max_completion_tokens=self.common[
            "answer_output_limit" if answer else "planning_output_limit"])
        request = self.client.build_request("POST", self.url, json=body,
                                            headers={"Authorization": "Bearer " + self.key})
        wire = json.loads(request.content)
        check(body == wire and str(request.url) == self.spec["chat_completions_url"], "Wire drift")
        size = proxy(wire)
        if answer and (size > self.common["answer_request_proxy_limit"] or
                       evidence_size > self.common["evidence_proxy_limit"]):
            self.rejection = dict(reason="pre_send_capacity", request_tokens=size,
                                  evidence_tokens=evidence_size)
            raise ValueError("Over capacity")
        qid = self.item["query_id"]
        request_hash = digest(request.content)
        # A step has one terminal result, but every physical send has its own receipt.
        previous = None
        for number in range(ONLINE_RETRIES + 1):
            suffix = f"_retry_{number:02d}" if number else ""
            path = self.directory / f"{qid}_{name}{suffix}.json"
            if path.exists():
                row = read(path)
                check(row["body_sha256"] == request_hash and row["body"] == wire, "Request drift")
                if row["state"] == "SENDING":
                    row.update(state="NO_RECEIPT", error="interrupted")
                    atomic(path, row)
            else:
                delay = 0
                if previous:
                    delay = retry_delay(number-1, previous.get("retry_after"))
                    if self.log:
                        self.log(f"样本 {qid} | {name} | {previous['state']} | "
                                 f"{delay:.1f} 秒后重试 {number}/{ONLINE_RETRIES}")
                    await asyncio.sleep(delay)
                row = await self._send(path, request, dict(
                    id=uuid.uuid4().hex, query_id=qid, stage="online", template=name,
                    template_sha256=digest(template.encode()), url=self.url, body=wire,
                    body_sha256=request_hash, proxy_tokens=size, evidence_proxy_tokens=evidence_size,
                    retry_number=number, retry_limit=ONLINE_RETRIES, backoff_seconds=delay,
                    parent=previous["id"] if previous else None))
            self.attempts.append(row)
            if row["state"] == "SUCCESS":
                break
            previous = row
        self.calls.append(row)
        if row["state"] != "SUCCESS":
            if self.log:
                self.log(f"样本 {qid} | {name} | {row['state']} | 重试已用尽，记录失败并继续")
            return ""
        if len(self.calls) == 2:
            self.graph_start = time.monotonic()
        return row["content"]

    async def _send(self, path, request, row):
        """Reserve a single send before I/O, release the shared slot before backoff."""
        queued = time.monotonic()
        async with self.slots() as slot:
            row.update(state="SENDING", slot=slot, queue_seconds=time.monotonic()-queued,
                       started=time.time())
            atomic(path, row)
            start = time.monotonic()
            try:
                response = await self.client.send(request)
            except Exception as exc:
                row.update(state="TIMEOUT" if isinstance(exc, (httpx.TimeoutException, TimeoutError))
                           else "NO_RECEIPT", error=type(exc).__name__)
            else:
                row.update(state=classify(response), http_status=response.status_code,
                           receipt=response.text.replace(self.key, "[REDACTED]"),
                           provider_id=response.headers.get("x-request-id", "").replace(self.key, "[REDACTED]"),
                           retry_after=response.headers.get("retry-after"))
                row.update(receipt_fields(row))
            row["elapsed"] = time.monotonic()-start
            atomic(path, row)
        return row

    async def ask(self, graph, method, item, chunks):
        self.begin(item)
        params = QueryParam.from_config(method)
        effective = asdict(params)
        params.retrieval_details = self.trace
        started = time.monotonic()
        response, counts = None, {}
        try:
            response, counts = await graph.aquery(item["question"], param=params)
        except Exception as exc:
            self.error = self.error or type(exc).__name__
        final = next((r for r in self.calls if r["template"] == ANSWER), None)
        last = self.calls[-1] if self.calls else {}
        state = "NOT_SENT" if self.rejection else last.get("state", "FAILED")
        raw = (final or {}).get("content") or ""
        qid = item["query_id"]
        rid = (final or {}).get("id")
        trace = self.trace if final or self.rejection else {}
        try:
            native, delivered, capacity = evidence(trace, params.top_k, chunks, final, self.rejection)
        except Exception as exc:
            self.error = "evidence_" + type(exc).__name__
            native, delivered, capacity = evidence({}, params.top_k, chunks, final, self.rejection)
            delivered["status"] = "UNKNOWN"
        if state == "SUCCESS" and (self.error or not final or response != raw):
            self.error = self.error or ("missing_answer" if not final else "receipt_mismatch")
            state = "FAILED"
        if state == "SUCCESS":
            try:
                span = parse(item["question"], raw)
            except Exception as exc:
                self.error, state = "parser_" + type(exc).__name__, "FAILED"
        if state != "SUCCESS":
            span = dict(status="NOT_SENT" if self.rejection else "FAILED", rule=self.error or state,
                        parse_rule_version=VERSION, start=None, end=None, final_answer="")
        prediction = dict(**item, raw_response_id=rid, raw_response=raw, status=state,
                          request_ids=[r["id"] for r in self.attempts],
                          retry_count=sum(r.get("retry_number", 0) > 0 for r in self.attempts),
                          failure_stage=last.get("template") if state != "SUCCESS" and
                          last.get("state") != "SUCCESS" else None,
                          failure_reason=self.error or (self.rejection or {}).get("reason") or
                          (None if state == "SUCCESS" else state),
                          **{k: (final or {}).get(k) for k in ("response_id", "actual_model",
                             "finish_reason", "usage", "reasoning", "refusal")})
        return dict(query_id=qid, query_param=effective, elapsed=time.monotonic()-started,
                    graph_retrieval_seconds=self.graph_seconds, native_counts=counts, raw=prediction,
                    answer=dict(query_id=qid, raw_response_id=rid, raw_response=raw, **span),
                    native=dict(query_id=qid, **native), delivered=dict(query_id=qid, **delivered),
                    capacity=dict(query_id=qid, **capacity))


def evidence(trace, k, chunks, final, rejection):
    ranked = trace.get("ranked", [])
    selected = trace.get("selected", [])
    context = trace.get("context", "")
    sent = final is not None
    uncertain = sent and final["state"] in {"TIMEOUT", "NO_RECEIPT"}
    candidates, kept = [], []
    drops = dict(native_top_k=[cid for cid, _ in ranked[k:]], text_quota=[],
                 missing_source=[], duplicate_document=[], common_capacity=[], pre_send_rejection=[])
    docs = []
    for i, (cid, score) in enumerate(ranked[:k]):
        chunk = chunks.get(cid)
        obj = dict(rank=i+1, window_id=cid, score=score)
        if chunk:
            obj.update({key: chunk[key] for key in ("document_id", "start", "end")})
            if chunk["document_id"] in docs:
                drops["duplicate_document"].append(cid)
            else:
                docs.append(chunk["document_id"])
        candidates.append(obj)
        if i >= trace.get("quota_stop", k):
            drops["text_quota"].append(cid)
        elif cid not in selected:
            drops["missing_source"].append(cid)
    if rejection:
        drops["pre_send_rejection"] = selected
    cursor = 0
    if sent:
        for cid in selected:
            chunk = chunks[cid]
            content = chunk["content"]
            pos = context.index(content, cursor)
            cursor = pos + len(content)
            kept.append(dict(window_id=cid, document_id=chunk["document_id"], start=chunk["start"],
                             end=chunk["end"], text=content, context_start=pos, context_end=cursor))
    native = dict(status="KNOWN" if "context" in trace and all("document_id" in r for r in candidates)
                  else "UNKNOWN", document_ids=docs, native_source_ranking=candidates,
                  **{key: trace.get(key, []) for key in ("aligned_timestamps", "seed_nodes",
                                                         "relation_ids", "ppr_nodes")})
    delivered = dict(status="UNKNOWN" if uncertain else "KNOWN", sent=sent,
                     request_id=(final or {}).get("id"), context=context if sent else "",
                     evidence=kept, document_ids=list(dict.fromkeys(r["document_id"] for r in kept)))
    capacity = dict(scored=len(ranked), native_kept=len(candidates), selected=selected,
                    delivered=len(kept), rejection=rejection, drops=drops,
                    dropped_counts={key: len(value) for key, value in drops.items()},
                    evidence_proxy_tokens=(final or {}).get("evidence_proxy_tokens"),
                    request_proxy_tokens=(final or {}).get("proxy_tokens"),
                    provider_input_tokens=((final or {}).get("usage") or {}).get("prompt_tokens"))
    return native, delivered, capacity
