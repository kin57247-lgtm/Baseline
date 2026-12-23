"""ComplexTR329 online process. No access to evaluation files."""
import argparse
import asyncio
import json
import os
import sqlite3
import subprocess
import sys
import threading
import time
import uuid
from collections import Counter
from contextlib import closing
from dataclasses import asdict
from datetime import datetime
from pathlib import Path


def guard(event, args):
    if event == "open" and isinstance(args[0], (str, bytes)):
        p = os.fsdecode(args[0]).replace("\\", "/").lower()
        if p.endswith("_labels.jsonl") or (
            "evaluation" in p.split("/") and "/tgrag/src/evaluation/" not in p
        ):
            raise PermissionError("QA cannot open evaluation data")


if __name__ == "__main__":
    sys.addaudithook(guard)
os.environ.update(
    HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", TEMPORAL_RAG_ENABLE_SEASONAL_MATCHING="0"
)

import httpx
import tiktoken
from filelock import FileLock
from temporal583.materials import ROOT, check, digest, read, sha
from temporal583.providers import resolve
from temporal583.corpus import verify_storage
from temporal583.runtime import QueryParam, TEMPLATES, create_graph, get_prompts, local_bge, proxy
from tgqa.online import ANSWER, Online, atomic, evidence, receipt_fields
from tgqa.reports import breakdown, latency, lines
from . import answers
from .build import FREEZE
from .corpus import RUN, load_corpus, questions, validate
from .progress import hms

BASE = RUN / FREEZE
RESULTS = ROOT / "results"
PREFIX = "TG-RAG_ComplexTR329_QA_"
MANIFEST = BASE / "build/complete.json"
DB = BASE / "build/requests.sqlite3"
PARSER = Path(answers.__file__)
RAW_FILES = dict(
    raw="raw_predictions.jsonl",
    native="native_ranking.jsonl",
    delivered="delivered_evidence.jsonl",
    capacity="capacity_drops.jsonl",
)
N = 329


def token(qid):
    return digest(qid.encode())[:24]


def dependencies(device):
    folder, cfg, expected = validate(FREEZE, stage="online")
    lock = read(folder / "freeze.json")
    check(
        sha(MANIFEST) == "00b798f8cd8b41c2f211b2b9cc722d809a4f00e0be6b170a6a3f42b70f885dec",
        "Unrecognized completed graph",
    )
    check(
        sha(DB) == "13b23ee2a8abe17e9e50ece3b85f3ddf845b5b59e0ebe05cf72dbb0fc267f6a1",
        "Build ledger changed",
    )
    build = read(MANIFEST)
    graph = Path(build["graph_path"])
    check(
        build["status"] == "COMPLETE"
        and not build["mock"]
        and not build["failed_window_count"]
        and build["freeze"] == FREEZE
        and build["dataset"] == "ComplexTR329",
        "Graph not accepted",
    )
    check(
        {p.name: sha(p) for p in graph.iterdir() if p.suffix in (".json", ".graphml")}
        == build["graph_sha256"],
        "Graph drift",
    )
    method = cfg["methods"]["TG-RAG"]
    common = cfg["common"]
    params = asdict(QueryParam.from_config(method))
    check(
        params == read(folder / "report.json")["query"]["query_param"]
        and params == read(folder / "resolved_config.json")["query_param"],
        "QueryParam drift",
    )
    check(
        tiktoken.__version__ == common["tiktoken_version"] and common["automatic_retries"] == 0,
        "Runtime mismatch",
    )
    prompts = read(folder / "prompt_manifest.json")
    for p in prompts:
        check(p["template_sha256"] == digest(get_prompts()[p["role"]].encode()), p["role"])
        p[
            "expanded_system_and_user_messages_reference"
        ] = "request_ledger.jsonl -> template, body.messages"
    files = dict(lock["source_sha256"])
    for path in [
        *(ROOT / "complextr329").glob("*.py"),
        *(ROOT / "tgqa").glob("*.py"),
        ROOT / "qa_complextr329.ps1",
        ROOT / "resume_complextr329.ps1",
        ROOT / "build_complextr329.ps1",
    ]:
        files[path.relative_to(ROOT).as_posix()] = sha(path)
    config = dict(
        dataset="ComplexTR329",
        method="TG-RAG",
        freeze=FREEZE,
        common=common,
        method_config=method,
        query_param=params,
        source_sha256=files,
        build=build,
        input_sha256=lock["files"],
        ledger_sha256=sha(DB),
        embedding_device=device,
        embedding_batch_size=1,
        online_concurrency=1,
        automatic_retries=0,
        parser_version=answers.VERSION,
        parser_sha256=sha(PARSER),
        hash_seed=0,
        corpus="All questions share all 112 documents and 160 fixed windows.",
        notes=[
            "Mixed construction with Terra refusal recovery. Accounted separately.",
            "Native Multiple Paragraphs. Prompt, answer and delivered context lengths vary.",
            "Context-document diagnostics only. Local answers use original text chunks.",
            "Proxy = o200k_base JSON + 32. Provider usage is separate.",
        ],
    )
    return cfg, config, prompts, expected


def patch_bytes(config):
    # The native patch was captured at construction freeze. Include the adapter sources as new files.
    lock = read(BASE / "freeze.json")
    git = ["git", "-c", "safe.directory=" + ROOT.as_posix()]
    head = subprocess.check_output(git + ["rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    check(head == lock["official_commit"], "Wrong official revision")
    output = [f"Official commit {head}\n".encode(), (BASE / "native.patch").read_bytes()]
    for name in sorted(config["source_sha256"]):
        if name.startswith(("temporal583/", "tgqa/", "complextr329/")) or name.endswith(".ps1"):
            data = (ROOT / name).read_text(encoding="utf-8-sig").splitlines()
            header = f"diff --git a/{name} b/{name}\nnew file mode 100644\n--- /dev/null\n+++ b/{name}\n@@ -0,0 +1,{len(data)} @@\n"
            output.append((header + "".join("+" + s + "\n" for s in data)).encode())
    return b"\n".join(output)


def construction():
    with closing(sqlite3.connect(DB.as_uri() + "?mode=ro", uri=True)) as db:
        db.row_factory = sqlite3.Row
        check(
            tuple(db.execute("SELECT freeze,mock FROM binding").fetchone()) == (FREEZE, 0),
            "Wrong build DB",
        )
        rows = []
        for x in db.execute("SELECT * FROM attempts ORDER BY id"):
            row = dict(x)
            meta = json.loads(row.pop("request"))
            row.update(meta, attempt_id=x["id"], **receipt_fields(row))
            rows.append(row)
    runs = {r["run"] for r in rows}
    reports = [read(p) for p in RESULTS.glob("TG-RAG_ComplexTR329_full_*/*_metrics.json")]
    elapsed = {
        r["run_id"]: dict(seconds=r["elapsed_seconds"], peak=r["details"]["ledger"]["peak_this_run"])
        for r in reports
        if r["run_id"] in runs
    }
    check(runs == elapsed.keys() and read(MANIFEST)["run_id"] in runs, "Construction metrics missing")
    return rows, dict(
        **breakdown(rows),
        runs=elapsed,
        elapsed_seconds=sum(x["seconds"] for x in elapsed.values()),
        automatic_retries=0,
        mixed_build=True,
        included_in_online_cost=False,
        reused_graph=True,
        accepted_graph_usage=read(MANIFEST)["provider_usage"],
        fallback_attempts=[r["attempt_id"] for r in rows if r["parent"] is not None],
    )


class Client(Online):
    """Use the frozen zero-retry policy for all three native online stages."""

    async def _call(self, prompt, system):
        name = TEMPLATES["online"][len(self.calls)]
        template = self.prompts[name]
        final = name == ANSWER
        check(
            bool(system) == final
            and (system or prompt).startswith("\n".join(template.splitlines()[:2])),
            "Unexpected stage",
        )
        messages = []
        evidence_size = None
        if final:
            self.graph_seconds = time.monotonic() - self.graph_start
            context = self.trace["context"]
            check(
                prompt == self.item["question"]
                and system == template.format(context_data=context, response_type="Multiple Paragraphs"),
                "Native prompt mismatch",
            )
            evidence_size = proxy(context)
            messages.append(dict(role="system", content=system))
        messages.append(dict(role="user", content=prompt))
        body = {k: self.spec[k] for k in ("model", "reasoning_effort", "stream", "n")}
        body.update(
            messages=messages,
            max_completion_tokens=self.common[
                "answer_output_limit" if final else "planning_output_limit"
            ],
        )
        req = self.client.build_request(
            "POST", self.url, json=body, headers={"Authorization": "Bearer " + self.key}
        )
        check(
            json.loads(req.content) == body and str(req.url) == self.spec["chat_completions_url"],
            "Wire mismatch",
        )
        size = proxy(body)
        if final and (
            size > self.common["answer_request_proxy_limit"]
            or evidence_size > self.common["evidence_proxy_limit"]
        ):
            self.rejection = dict(
                reason="pre_send_capacity", request_tokens=size, evidence_tokens=evidence_size
            )
            raise ValueError("Capacity exceeded")
        qid = self.item["query_id"]
        path = self.directory / (token(qid) + "_" + name + ".json")
        if path.exists():
            row = read(path)
            if (
                row["body_sha256"] != digest(req.content)
                or row["query_id"] != qid
                or row["body"] != body
            ):
                self.drift = True
                raise ValueError("Interrupted request changed")
            if row["state"] == "SENDING":
                row.update(state="NO_RECEIPT", error="interrupted")
                atomic(path, row)
        else:
            row = await self._send(
                path,
                req,
                dict(
                    id=uuid.uuid4().hex,
                    query_id=qid,
                    stage="online",
                    template=name,
                    template_sha256=digest(template.encode()),
                    url=self.url,
                    body=body,
                    body_sha256=digest(req.content),
                    proxy_tokens=size,
                    evidence_proxy_tokens=evidence_size,
                    retry_number=0,
                    retry_limit=0,
                ),
            )
        self.attempts.append(row)
        self.calls.append(row)
        if row["state"] != "SUCCESS":
            return ""
        if len(self.calls) == 2:
            self.graph_start = time.monotonic()
        return row["content"]

    async def ask(self, graph, method, item, chunks):
        self.begin(item)
        self.drift = False
        param = QueryParam.from_config(method)
        effective = asdict(param)
        param.retrieval_details = self.trace
        start = time.monotonic()
        response, counts = None, {}
        try:
            response, counts = await graph.aquery(item["question"], param=param)
        except Exception as exc:
            self.error = self.error or type(exc).__name__
        check(not self.drift, "Cached request changed. Stop without resending.")
        last = self.calls[-1] if self.calls else {}
        final = last if last.get("template") == ANSWER else None
        content = (final or {}).get("content")
        raw = content if isinstance(content, str) else ""
        status = "NOT_SENT" if self.rejection else last.get("state", "FAILED")
        if status == "SUCCESS" and (self.error or not final or raw != response):
            self.error = self.error or "receipt_mismatch"
            status = "FAILED"
        try:
            native, delivered, capacity = evidence(
                self.trace if final or self.rejection else {}, param.top_k, chunks, final, self.rejection
            )
        except (ValueError, KeyError, TypeError, IndexError) as exc:
            native, delivered, capacity = evidence({}, param.top_k, chunks, final, self.rejection)
            delivered.update(status="UNKNOWN", trace_error=type(exc).__name__)
            capacity["trace_error"] = type(exc).__name__
        if self.rejection:
            capacity.update(
                evidence_proxy_tokens=self.rejection["evidence_tokens"],
                request_proxy_tokens=self.rejection["request_tokens"],
            )
        if not final and not self.rejection:
            delivered["status"] = "UNKNOWN"
        qid = item["query_id"]
        prediction = dict(
            **item,
            raw_response_id=(final or {}).get("id"),
            raw_response=raw,
            status=status,
            request_ids=[r["id"] for r in self.attempts],
            retry_count=0,
            failure_reason=self.error
            or (self.rejection or {}).get("reason")
            or (status if status != "SUCCESS" else None),
            failure_stage=ANSWER
            if self.rejection
            else last.get("template")
            if status != "SUCCESS"
            else None,
            **{
                k: (final or {}).get(k)
                for k in (
                    "response_id",
                    "actual_model",
                    "finish_reason",
                    "usage",
                    "reasoning",
                    "refusal",
                )
            },
        )
        return dict(
            query_id=qid,
            raw=prediction,
            query_param=effective,
            elapsed=time.monotonic() - start,
            graph_retrieval_seconds=self.graph_seconds,
            native_counts=counts,
            native=dict(query_id=qid, **native),
            delivered=dict(query_id=qid, **delivered),
            capacity=dict(query_id=qid, **capacity),
        )


class Log:
    def __init__(self, folder, start):
        self.path = folder / (folder.name + "_progress.log")
        self.start = start
        self.lock = threading.RLock()
        self.done = threading.Event()
        self.reused = self.ok = self.failed = self.seconds = 0
        self.stage = "初始化"

    def __call__(self, message):
        with self.lock:
            new = self.ok + self.failed
            n = new + self.reused
            eta = hms(self.seconds / new * (N - n)) if new else "估算中"
            line = (
                f"{datetime.now():%Y-%m-%d %H:%M:%S} | {self.stage} | {message} | {n}/{N} ({n/N:.2%}) "
                f"| 复用 {self.reused} 本次成功 {self.ok} 失败 {self.failed} | 已用 {hms(time.monotonic()-self.start)} | 预计剩余 {eta}"
            )
            print(line, flush=True)
            with self.path.open("a", encoding="utf-8") as stream:
                stream.write(line + "\n")

    def pulse(self):
        while not self.done.wait(30):
            self("运行中")


async def query(folder, cfg, config, expected, items, log):
    log.stage = "加载图与本地向量模型"
    log(str(folder))
    common = cfg["common"]
    url, key = resolve(common, "online")
    docs, chunks, _ = load_corpus(BASE, expected)
    embed, _ = local_bge(common["model_roles"]["embedding"], config["embedding_device"])
    async with httpx.AsyncClient(
        transport=httpx.AsyncHTTPTransport(retries=0, trust_env=False),
        trust_env=False,
        follow_redirects=False,
        timeout=600,
    ) as client:
        api = Client(common, client, folder / "requests", url, key, log=log)
        graph = create_graph(cfg, Path(config["build"]["graph_path"]), embed, api.call)
        await verify_storage(graph, docs, chunks)
        counts = config["build"]["graph_counts"]
        check(
            len(graph.relations_vdb._embeddings) == counts["relation_vectors"]
            and len(graph.chunk_entity_relation_graph._graph) == counts["entities"]
            and len(await graph.get_temporal_hierarchy()) == counts["time_nodes"]
            and len(await graph.community_reports.all_keys()) == counts["reports"],
            "Graph reload failed",
        )
        log.stage = "检索与回答"
        log("在线模型 gpt-5.6-terra，自动重试 0")
        for item in items:
            qid = item["query_id"]
            path = folder / "records" / (token(qid) + ".json")
            if path.exists():
                cached = read(path)
                check(
                    cached["query_id"] == qid and cached["raw"]["question"] == item["question"],
                    "Record mismatch",
                )
                log.reused += 1
                continue
            record = await api.ask(graph, config["method_config"], item, chunks)
            atomic(path, record)
            status = record["raw"]["status"]
            log.ok += int(status == "SUCCESS")
            log.failed += int(status != "SUCCESS")
            log.seconds += record["elapsed"]
            log(f"样本 {qid} | {status} | 单条耗时 {record['elapsed']:.2f} 秒")
            if status in {"AUTH", "FORBIDDEN", "RATE_LIMIT"}:
                raise RuntimeError(
                    "Account or rate limit error. Receipt recorded. No automatic resends."
                )


def verify_requests(q, row, idx, common, prompts):
    raw = row["raw"]
    sequence = [idx[rid] for rid in raw["request_ids"]]
    check(
        tuple(r["template"] for r in sequence) == TEMPLATES["online"][: len(sequence)],
        "Unexpected online sequence",
    )
    spec = common["model_roles"]["online"]
    final = None
    for i, rpc in enumerate(sequence):
        name = rpc["template"]
        check(
            rpc["query_id"] == q["query_id"]
            and rpc["state"] != "SENDING"
            and (i == 0 or sequence[i - 1]["state"] == "SUCCESS")
            and rpc["retry_limit"] == rpc["retry_number"] == 0
            and rpc["url"] == spec["chat_completions_url"]
            and rpc["template_sha256"] == digest(prompts[name].encode()),
            "Receipt mismatch",
        )
        # Rebuild in the original wire order. Saved JSON objects have sorted keys.
        messages = [dict(role=m["role"], content=m["content"]) for m in rpc["body"]["messages"]]
        if name == ANSWER:
            final = rpc
            check(
                len(messages) == 2
                and messages[1] == dict(role="user", content=q["question"])
                and messages[0]["role"] == "system",
                "Answer question mismatch",
            )
            if row["delivered"]["status"] == "KNOWN":
                check(
                    messages[0]["content"]
                    == prompts[name].format(
                        context_data=row["delivered"]["context"], response_type="Multiple Paragraphs"
                    ),
                    "Delivered context mismatch",
                )
        else:
            check(len(messages) == 1 and messages[0]["role"] == "user", "Planning prompt mismatch")
        expected = {k: spec[k] for k in ("model", "reasoning_effort", "stream", "n")}
        expected.update(
            messages=messages,
            max_completion_tokens=common[
                "answer_output_limit" if name == ANSWER else "planning_output_limit"
            ],
        )
        check(
            rpc["body"] == expected
            and rpc["body_sha256"] == digest(httpx.Request("POST", rpc["url"], json=expected).content),
            "Request body mismatch",
        )
        if rpc["state"] == "SUCCESS":
            check(receipt_fields(rpc).get("content") == rpc["content"], "Invalid receipt content")
    check(raw["raw_response_id"] == (final or {}).get("id"), "Wrong response ID")
    if raw["status"] == "SUCCESS":
        check(
            final and final["state"] == "SUCCESS" and final["content"] == raw["raw_response"],
            "Invalid visible reply",
        )


def freeze(folder, items, config, started, start, prior, cost):
    records = [read(folder / "records" / (token(q["query_id"]) + ".json")) for q in items]
    check(
        len(records) == N and len({x["query_id"] for x in records}) == N,
        "Missing or duplicate questions",
    )
    calls = [read(p) for p in (folder / "requests").glob("*.json")]
    order = [i for r in records for i in r["raw"]["request_ids"]]
    idx = {r["id"]: r for r in calls}
    check(
        len(idx) == len(calls) == len(order) == len(set(order)) and set(order) == idx.keys(),
        "Orphaned or missing request",
    )
    calls = [idx[k] for k in order]
    prompts = get_prompts()
    for q, row in zip(items, records):
        raw = row["raw"]
        check(
            row["query_param"] == config["query_param"]
            and raw["question"] == q["question"]
            and raw["query_id"] == row["query_id"] == q["query_id"],
            "Question or parameter drift",
        )
        verify_requests(q, row, idx, config["common"], prompts)
    for key, name in RAW_FILES.items():
        lines(folder / name, (r[key] for r in records))
    lines(
        folder / "query_runtime.jsonl",
        (
            {
                k: r[k]
                for k in (
                    "query_id",
                    "query_param",
                    "native_counts",
                    "elapsed",
                    "graph_retrieval_seconds",
                )
            }
            for r in records
        ),
    )
    lines(folder / "request_ledger.jsonl", [*prior, *calls])
    atomic(folder / "construction_cost.json", cost)
    hashes = {
        name: sha(folder / name)
        for name in [
            *RAW_FILES.values(),
            "request_ledger.jsonl",
            "query_runtime.jsonl",
            "official_commit_and_patch.diff",
            "resolved_config.json",
            "prompt_manifest.json",
            "construction_cost.json",
            "parser_snapshot.py",
        ]
    }
    check(sha(PARSER) == config["parser_sha256"] == hashes["parser_snapshot.py"], "Parser changed")
    atomic(folder / "raw_frozen.json", dict(sha256=hashes, labels_read=False, frozen_at=time.time()))
    # No labels, reference passages or hidden reasoning are passed into the parser.
    spans = [answers.answer(r["raw"]) for r in records]
    lines(folder / "final_answers_with_spans.jsonl", spans)
    lines(
        folder / "failures.jsonl",
        (
            dict(
                query_id=x["query_id"],
                status=x["status"],
                rule=x["rule"],
                reason=r["raw"]["failure_reason"],
                requests=r["raw"]["request_ids"],
                abstention_text=x.get("abstention_text"),
            )
            for x, r in zip(spans, records)
            if x["status"] != "PARSED"
        ),
    )
    counts = Counter(x["status"] for x in spans)
    usage = dict(
        **breakdown(calls),
        automatic_retries=0,
        status_counts=counts,
        status_rates={k: v / N for k, v in counts.items()},
        parse_rules=Counter(x["rule"] for x in spans),
        visible_complete=sum(r["raw"]["status"] == "SUCCESS" for r in records),
        visible_characters=latency(len(r["raw"]["raw_response"]) for r in records),
        final_answer_characters=latency(len(x["final_answer"]) for x in spans),
        trace_errors=sum("trace_error" in r["delivered"] for r in records),
        storage_verified=dict(documents=112, windows=160, document_coverage=1.0, window_coverage=1.0),
        native_format="NA: no mandatory structured schema, Multiple Paragraphs",
        graph_retrieval_seconds=latency(r["graph_retrieval_seconds"] for r in records),
        per_question_seconds=latency(r["elapsed"] for r in records),
        evidence_proxy=latency(r["capacity"]["evidence_proxy_tokens"] for r in records),
        answer_request_proxy=latency(r["capacity"]["request_proxy_tokens"] for r in records),
        actual_online_peak=int(bool(calls)),
        includes_construction=False,
        wall_seconds_including_interruptions=time.time() - started,
        final_session_seconds=time.monotonic() - start,
    )
    atomic(folder / "provider_usage_and_latency.json", usage)
    for name in (
        "raw_frozen.json",
        "final_answers_with_spans.jsonl",
        "failures.jsonl",
        "provider_usage_and_latency.json",
    ):
        hashes[name] = sha(folder / name)
    manifest = dict(
        method="TG-RAG",
        dataset="ComplexTR329",
        status="PREDICTIONS_FROZEN",
        freeze=FREEZE,
        questions=N,
        labels_read=False,
        parser_sha256=sha(PARSER),
        started=started,
        frozen_at=time.time(),
        statuses=counts,
        sha256=hashes,
    )
    atomic(folder / "predictions_frozen.json", manifest)
    atomic(folder / "run_manifest.json", manifest)
    return counts


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--live", action="store_true")
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    args = parser.parse_args()
    start = time.monotonic()
    cfg, config, prompts, expected = dependencies(args.device)
    items = questions(BASE)
    check(len({token(q["query_id"]) for q in items}) == N, "Filename collision")
    prior, cost = construction()
    patch = patch_bytes(config)
    if not args.live:
        print(
            "READY | 329 questions | frozen graph and configuration verified | no model calls or labels"
        )
        return
    check(os.getenv("PYTHONHASHSEED") == "0", "Use qa_complextr329.ps1")
    with FileLock(BASE / "qa.lock", timeout=0):
        existing = sorted(RESULTS.glob(PREFIX + "*"))
        folder = (
            existing[-1] if existing else RESULTS / (PREFIX + datetime.now().strftime("%Y%m%d_%H%M%S"))
        )
        if (folder / "predictions_frozen.json").exists():
            print("Already frozen. No new requests.", folder)
            return
        for sub in ("records", "requests"):
            (folder / sub).mkdir(parents=True, exist_ok=True)
        config_path = folder / "resolved_config.json"
        if config_path.exists():
            check(config == read(config_path), "Resume requires the same code, graph, model and device")
        log = Log(folder, start)
        state = folder / "run_manifest.json"
        started = read(state)["started"] if state.exists() else time.time() - (time.monotonic() - start)
        log("启动或续跑 " + str(folder))
        pulse = threading.Thread(target=log.pulse, daemon=True)
        pulse.start()
        try:
            atomic(config_path, config)
            atomic(folder / "prompt_manifest.json", prompts)
            atomic(folder / (folder.name + "_samples.json"), items)
            (folder / "official_commit_and_patch.diff").write_bytes(patch)
            (folder / "parser_snapshot.py").write_bytes(PARSER.read_bytes())
            atomic(state, dict(status="RUNNING", started=started, labels_read=False))
            asyncio.run(query(folder, cfg, config, expected, items, log))
            log.stage = "冻结回复与解析"
            log("核对图、请求与解析器")
            check(dependencies(args.device)[1] == config, "QA dependencies changed")
            counts = freeze(folder, items, config, started, start, prior, cost)
            log(f"PREDICTIONS_FROZEN {dict(counts)} | 总耗时 {time.monotonic()-start:.2f} 秒")
        except BaseException as exc:
            log(f"中断 {type(exc).__name__} | 总耗时 {time.monotonic()-start:.2f} 秒")
            if not (folder / "predictions_frozen.json").exists():
                atomic(
                    state,
                    dict(
                        status="INTERRUPTED",
                        started=started,
                        labels_read=False,
                        error=type(exc).__name__,
                    ),
                )
            raise
        finally:
            log.done.set()
            pulse.join()


if __name__ == "__main__":
    main()
