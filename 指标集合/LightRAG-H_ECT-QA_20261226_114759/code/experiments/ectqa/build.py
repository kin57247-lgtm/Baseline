"""Run with no arguments for offline preflight. Only explicit --live actions can send requests."""
import argparse
import asyncio
from collections import Counter
from datetime import datetime
from importlib import import_module
import inspect
from pathlib import Path
import runpy
import shutil
import sys
from tempfile import TemporaryDirectory
from time import monotonic
from unittest.mock import patch

from . import config as c
from .config import check, log, RUN, GRAPH, LEDGER
from .transport import Journal, credentials, payload, pending, httpx2

PREFLIGHT = RUN / "preflight.json"
STATE = RUN / "run.json"
MANIFEST = GRAPH / "build_manifest.json"
STORE = GRAPH / "storage"
PROGRESS = RUN / "build_progress.json"
OPTIONS = dict(
    workspace=c.NS,
    llm_model_name=c.ROLES["build"]["model"],
    llm_model_max_async=1,
    embedding_batch_num=c.BATCH,
    embedding_func_max_async=1,
    default_embedding_timeout=600,
    enable_llm_cache=False,
    enable_llm_cache_for_entity_extract=True,
    chunk_token_size=c.COMMON["actual_max_window_tokens"],
    chunk_overlap_token_size=c.COMMON["actual_overlap_tokens"],
    cosine_better_than_threshold=c.METHOD["cosine_threshold"],
    entity_extract_max_gleaning=c.METHOD["gleaning"],
    entity_extraction_use_json=False,
    rerank_model_func=None,
    **c.LIMITS,
)


def now() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


async def forbidden(*args, **kwargs):
    raise RuntimeError("Only the native extraction and merge role is allowed")


def arguments(callback, *, storage: Path = STORE) -> dict:
    from lightrag.utils import EmbeddingFunc

    # LightRAG calls dataclasses.asdict repeatedly. A bound method would deep-copy
    # its adapter and HTTP client (including locks), and lose live document state.
    async def extract(prompt, *args, **kwargs):
        return await callback(prompt, *args, **kwargs)

    return dict(
        **OPTIONS,
        working_dir=str(storage),
        llm_model_func=forbidden,
        role_llm_configs={"extract": dict(func=extract, max_async=1, timeout=1800)},
        embedding_func=EmbeddingFunc(
            embedding_dim=1024, max_token_size=8192, func=c.embed, model_name="BAAI/bge-m3"
        ),
    )


def binding() -> dict:
    from lightrag import LightRAG

    signature = inspect.signature(LightRAG)
    signature.bind(**arguments(forbidden))
    defaults = {
        key: signature.parameters[key].default
        for key in (
            "entity_extract_max_records",
            "entity_extract_max_entities",
            "summary_max_tokens",
            "summary_context_size",
            "summary_length_recommended",
            "force_llm_summary_on_merge",
        )
    }
    return dict(**c.runtime(), native=OPTIONS, defaults=defaults)


def offline(event, args):
    if event in {"socket.connect", "socket.getaddrinfo", "socket.sendto"}:
        raise PermissionError("Offline preflight prohibits network access")


async def check_startup() -> None:
    """Check the actual adapter and client with empty, disposable stores only."""
    from lightrag import LightRAG

    def reject(request):
        raise AssertionError("Unexpected HTTP request in startup check")

    with TemporaryDirectory(prefix="ect-init-") as tmp, httpx2.Client(
        transport=httpx2.MockTransport(reject)
    ) as client:
        connection = (c.ROLES["build"]["chat_completions_url"], "offline-placeholder")
        adapter = Adapter(Journal(Path(tmp) / "ledger", "preflight", connection, client))
        rag = LightRAG(**arguments(adapter.invoke, storage=Path(tmp) / "storage"))
        await rag.initialize_storages()
        try:
            active = rag._build_global_config()["role_llm_funcs"]["extract"]
            check(callable(active), "Missing native extraction callback")
        finally:
            await rag.finalize_storages()


def preflight(runner: asyncio.Runner) -> dict:
    import nano_vectordb  # noqa: F401
    import networkx  # noqa: F401
    from lightrag.prompt import PROMPTS
    from lightrag.utils import sanitize_text_for_encoding

    tasks, data = runpy.run_path(str(c.verified("verify.py")))["verify"]()
    check(tasks[c.TASK]["dataset"] == c.NS and tasks[c.TASK]["questions"] == 656, "Unknown task")
    check(
        list(data[c.NS][2]) == [f"ectqa:local:base:{i}" for i in range(656)],
        "Question order mismatch",
    )
    del data
    rt = binding()
    dep = log.digest(rt)
    if STATE.exists():
        check(log.read(STATE)["dependency"] == dep, "A different build is already bound here")
    runner.run(check_startup())
    docs, groups = c.corpus()
    windows = [w for group in groups.values() for w in group]
    texts = [w["text"] for w in windows]
    enc = c.tokenizer()
    proxy = max(len(enc.encode(t, disallowed_special=())) for t in texts)
    check(proxy <= c.COMMON["actual_max_window_tokens"], "Window exceeds fixed token budget")
    check(len({w["fragment"] for w in windows}) == 697, "Ambiguous extraction input")
    for w in windows:
        prompt = PROMPTS["entity_extraction_user_prompt"].format(
            input_text=w["text"],
            language="English",
            max_total_records=rt["defaults"]["entity_extract_max_records"],
            max_entity_records=rt["defaults"]["entity_extract_max_entities"],
            heading_context_block="",
            completion_delimiter=PROMPTS["DEFAULT_COMPLETION_DELIMITER"],
        )
        check(w["fragment"] in sanitize_text_for_encoding(prompt), "Unexpected prompt sanitization")
        matches = sum(
            other["fragment"] in sanitize_text_for_encoding(prompt)
            for other in groups[w["document_id"]]
        )
        check(matches == 1, "Ambiguous within-document extraction prompt")
    for terra in (False, True):
        body = payload([], terra)
        check(
            body["stream"] is False and body["n"] == 1 and body["reasoning_effort"] == "low",
            "Invalid body",
        )
        if terra:
            check(
                body["max_completion_tokens"] == 65536
                and not set(body) & {"max_tokens", "thinking", "temperature", "top_p"},
                "Invalid Terra body",
            )
        else:
            check(
                body["max_tokens"] == 65536 and body["thinking"] == {"type": "enabled"},
                "Invalid GLM body",
            )
    # Tokenize every window without indexing any document. Encode synthetic inputs only.
    maximum = max(c.lengths(texts))
    probes = [f"Local embedding check {i}." for i in range(16)]
    a, b = c.encode(probes, 4), c.encode(probes, 16)
    similarity = float(c.np.min(c.np.sum(a * b, axis=1)))
    check(similarity > 0.99999, "Embedding batch parity failed")
    report = dict(
        ok=True,
        task_id=c.TASK,
        dependency=dep,
        checked=now(),
        paid_calls=0,
        network_calls=0,
        documents=len(docs),
        windows=len(windows),
        questions=656,
        unique_native_ids=len(windows),
        exact_window_text=True,
        boundary_whitespace=sum(t != t.strip() for t in texts),
        max_bge_tokens=maximum,
        max_o200k_tokens=proxy,
        embedding_device=str(c.model().device),
        embedding_shape=list(a.shape),
        embedding_dtype=str(a.dtype),
        batch_min_cosine=similarity,
        automatic_retries=0,
        pinned_packages=len(rt["packages"]),
        upstream_commit=c.METHOD["commit"],
        configuration="code/resolved_config.json",
        credential_check="not performed offline",
        native_startup_checked=True,
        graph_started=STATE.exists(),
    )
    log.write(RUN / "code/resolved_config.json", rt)
    log.write(RUN / "code/prompts.json", PROMPTS)
    for src, sha in rt["code"].items():
        dest = RUN / "code" / src
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(c.ROOT / src, dest)
        check(log.checksum(dest) == sha, "Source changed during preflight")
    log.write(PREFLIGHT, report)
    return report


def verify_binding() -> str:
    check(PREFLIGHT.is_file(), "Run offline preflight first")
    report = log.read(PREFLIGHT)
    dep = log.digest(binding())
    check(
        report["ok"]
        and report["dependency"] == dep
        and log.digest(log.read(RUN / "code/resolved_config.json")) == dep,
        "Preflight changed; check the environment",
    )
    if STATE.exists():
        check(log.read(STATE)["dependency"] == dep, "Incompatible build state")
    else:
        check(not GRAPH.exists() and not LEDGER.exists(), "Unbound output directory")
    return dep


class Adapter:
    def __init__(self, journal: Journal):
        self.journal = journal
        self.doc = None
        self.windows = []

    async def invoke(self, prompt, system_prompt=None, history_messages=None, **kwargs):
        check(
            self.doc and not kwargs.get("stream") and not history_messages, "Unexpected build role"
        )
        messages = []
        chunk = None
        if system_prompt:
            messages.append(dict(role="system", content=system_prompt))
            matches = [w["chunk_id"] for w in self.windows if w["fragment"] in prompt]
            check(len(matches) == 1, "Unmapped extraction prompt")
            chunk = matches[0]
        else:
            check("Description List:" in prompt, "Unrecognized native summary")
        messages.append(dict(role="user", content=prompt))
        return await asyncio.to_thread(self.journal.complete, self.doc, messages, chunk)


async def verify_doc(rag, doc: dict, group: list):
    did = doc["document_id"]
    stored = await rag.full_docs.get_by_id(did)
    state = await rag.doc_status.get_by_id(did)
    check(
        stored and stored["content"] == doc["text"] and state and state["status"] == "processed",
        "Document failed integrity check",
    )
    for w in group:
        row = await rag.text_chunks.get_by_id(w["native_id"])
        check(
            row and row["full_doc_id"] == did and row["content"] == w["text"],
            "Stored window mismatch",
        )


async def insert(rag, doc: dict, group: list):
    core = import_module("lightrag.lightrag")
    did = doc["document_id"]
    texts = [w["text"] for w in group]
    exact = set(texts + [doc["text"]])
    clean = core.sanitize_text_for_encoding
    normalize = core.normalize_document_file_path
    # Limit the adaptation to the custom-chunk entry point and current source identifiers.
    with patch.object(
        core,
        "sanitize_text_for_encoding",
        lambda s, *a, **kw: s if s in exact else clean(s, *a, **kw),
    ), patch.object(
        core, "normalize_document_file_path", lambda s: did if s == "" else normalize(s)
    ):
        await rag.ainsert_custom_chunks(doc["text"], texts, doc_id=did)
    await verify_doc(rag, doc, group)


async def construct(journal: Journal, docs: dict, groups: dict) -> dict:
    from lightrag import LightRAG

    adapter = Adapter(journal)
    rag = LightRAG(**arguments(adapter.invoke))
    progress = log.read(PROGRESS) if PROGRESS.exists() else {}
    await rag.initialize_storages()
    try:
        for i, (did, doc) in enumerate(docs.items(), 1):
            adapter.doc = did
            adapter.windows = groups[did]
            before = monotonic()
            previous = progress.get(did, {})
            if previous.get("status") == "processed":
                await verify_doc(rag, doc, groups[did])
                continue
            print(f"[{i}/384] {did} | {len(groups[did])} windows", flush=True)
            try:
                await insert(rag, doc, groups[did])
                row = dict(status="processed")
            except Exception as exc:
                row = dict(
                    status="FAILED",
                    error_type=type(exc).__name__,
                    error=str(exc).replace(journal.key, "[REDACTED]")[:600],
                )
            progress[did] = dict(**row, ended=now(), elapsed_s=monotonic() - before)
            log.write(PROGRESS, progress)
            done = sum(v["status"] == "processed" for v in progress.values())
            print(
                f"{now()} | {row['status']} | complete {done}/384 | failed {len(progress)-done}",
                flush=True,
            )
            if journal.blocked:
                raise RuntimeError("Authentication or account error. No further calls.")
    finally:
        await rag.finalize_storages()
    return progress


def publish(dep: str, groups: dict, progress: dict) -> dict:
    import networkx as nx

    root = STORE / c.NS

    def load(name):
        return log.read(root / (name + ".json"))

    check(
        len(progress) == 384 and all(v["status"] == "processed" for v in progress.values()),
        "Incomplete documents",
    )
    windows = c.sources(groups)
    ids = {w["native_id"] for w in windows}
    check(
        set(load("kv_store_full_docs")) == set(groups) and set(load("kv_store_text_chunks")) == ids,
        "Persisted corpus coverage mismatch",
    )
    sources = {
        cid
        for kind in ("entity", "relation")
        for row in load("kv_store_" + kind + "_chunks").values()
        for cid in row["chunk_ids"]
    }
    check(
        ids == sources and ids == {v["__id__"] for v in load("vdb_chunks")["data"]},
        "Incomplete graph sources or vectors",
    )
    graph = nx.read_graphml(root / "graph_chunk_entity_relation.graphml")
    check(
        set(graph) == {v["entity_name"] for v in load("vdb_entities")["data"]},
        "Entity vectors mismatch",
    )
    check(
        {tuple(sorted(e)) for e in graph.edges}
        == {tuple(sorted((x["src_id"], x["tgt_id"]))) for x in load("vdb_relationships")["data"]},
        "Relation vectors mismatch",
    )
    records = {
        r["chunk_id"]: r for r in log.ledger(LEDGER, {}) if r["status"] == "OK" and r["chunk_id"]
    }
    check(len(records) == 697, "Missing extraction receipts")
    for w in windows:
        r = records[w["chunk_id"]]
        check(r["item"] == w["document_id"], "Extraction source mismatch")
        w.update(
            request_id=r["request_id"],
            model=r["model"],
            status="EXTRACTED",
            original_refusal=r["construction_refusal"],
        )
    log.write(GRAPH / "windows.jsonl", windows, lines=True)
    files = {p.name: log.checksum(p) for p in sorted(root.iterdir()) if p.is_file()}
    manifest = dict(
        status="complete",
        ready_for_shared_query=True,
        task_id=c.TASK,
        dependency=dep,
        graph_id=log.digest(files),
        files=files,
        window_sha256=log.checksum(GRAPH / "windows.jsonl"),
        documents=384,
        windows=697,
        structured_windows=697,
        chunk_vectors=697,
        missing_extractions=[],
        nodes=len(graph),
        edges=graph.number_of_edges(),
        models=Counter(w["model"] for w in windows),
    )
    log.write(MANIFEST, manifest)
    return manifest


def execute(action: str) -> dict:
    if MANIFEST.exists():
        manifest = log.read(MANIFEST)
        check(
            manifest["files"]
            == {p.name: log.checksum(p) for p in (STORE / c.NS).iterdir() if p.is_file()}
            and manifest["window_sha256"] == log.checksum(GRAPH / "windows.jsonl"),
            "Published graph changed",
        )
        return manifest
    dep = verify_binding()
    terra = action == "adjudicate"
    todo = pending(LEDGER, dep)
    if terra and not todo:
        return {"pending_refusals": 0, "paid_calls": 0}
    docs, groups = c.corpus()
    if terra:
        print(f"Terra adjudications: {len(todo)} saved GLM refusals only.", flush=True)
    connection = credentials(terra)
    state = (
        log.read(STATE)
        if STATE.exists()
        else dict(
            task_id=c.TASK,
            run_id=RUN.name,
            dependency=dep,
            input_manifest=c.PIN,
            inputs=c.INPUTS,
            commit=c.METHOD["commit"],
            started=now(),
            configuration="code/resolved_config.json",
            automatic_retries=0,
        )
    )
    state.update(status="running", action=action)
    log.write(STATE, state)
    try:
        with httpx2.Client(
            transport=httpx2.HTTPTransport(retries=0), timeout=600, follow_redirects=False
        ) as client:
            journal = Journal(LEDGER, dep, connection, client, terra)
            if terra:
                for i, r in enumerate(todo, 1):
                    result = journal.attempt(
                        r["item"], r["request"]["messages"], r["chunk_id"], r["request_id"]
                    )
                    print(i, len(todo), result["status"], flush=True)
                    if journal.blocked:
                        break
                state.update(status="resume_build_required")
            else:
                log.write(GRAPH / "source_windows.jsonl", c.sources(groups), lines=True)
                log.write(
                    GRAPH / "documents.jsonl",
                    ({k: v for k, v in d.items() if k != "text"} for d in docs.values()),
                    lines=True,
                )
                progress = asyncio.run(construct(journal, docs, groups))
                if len(progress) == 384 and all(
                    v["status"] == "processed" for v in progress.values()
                ):
                    manifest = publish(dep, groups, progress)
                    state.update(status="complete", graph_id=manifest["graph_id"])
                else:
                    state.update(status="incomplete")
    finally:
        if state["status"] == "running":
            state["status"] = "interrupted_or_failed"
        usage = log.export(LEDGER)
        p = log.read(PROGRESS) if PROGRESS.exists() else {}
        state.update(
            last_exit=now(),
            documents=Counter(v["status"] for v in p.values()),
            requests=usage["total"]["requests"],
            models=usage["total"]["models"],
            mixed_build=c.ROLES["online"]["model"] in usage["total"]["models"],
            pending_refusals=len(pending(LEDGER, dep)),
        )
        log.write(STATE, state)
    return state


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "action", nargs="?", default="preflight", choices=["preflight", "build", "adjudicate"]
    )
    parser.add_argument(
        "--live", action="store_true", help="Explicitly enable paid calls for the selected stage"
    )
    args = parser.parse_args()
    if args.live != (args.action != "preflight"):
        parser.error("Use preflight alone, build --live or adjudicate --live")
    RUN.mkdir(parents=True, exist_ok=True)
    with log.FileLock(RUN / "stage.lock", timeout=0):
        if args.live:
            c.tokenizer()
            result = execute(args.action)
        else:
            # Windows asyncio creates a private loopback socket pair on entry.
            with asyncio.Runner() as runner:
                sys.addaudithook(offline)
                c.tokenizer()
                result = preflight(runner)
        print(log.encode(result), flush=True)
        if result.get("status") == "incomplete":
            raise SystemExit(2)


if __name__ == "__main__":
    main()
