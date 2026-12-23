"""Offline-only input staging, method lock and TG-RAG integration check."""
import argparse
import asyncio
import json
import os
import shutil
import subprocess
import sys
from uuid import uuid4
from contextlib import AsyncExitStack
from dataclasses import asdict
from pathlib import Path
from unittest.mock import patch

from temporal583.materials import ROOT, MANIFEST, check, read, sha, save, digest

HANDOFF = ROOT.parent / "Temporal583_ComplexTR329_基线补实验交接_20261207"


def guard(event, args):
    if event == "open" and isinstance(args[0], (str, bytes)):
        p = os.fsdecode(args[0]).replace("\\", "/").lower()
        if p.endswith(("/.env", "_labels.jsonl")) or p == ".env" or (
                "evaluation" in p.split("/") and "/tgrag/src/evaluation/" not in p):
            raise PermissionError("Evaluation and credentials are unavailable during preparation")
    if event == "socket.connect" and args[1][0] not in ("::1", "127.0.0.1"):
        raise PermissionError("Offline preparation")


def git(*args):
    return subprocess.check_output(["git", "-c", "safe.directory="+ROOT.as_posix(), *args], cwd=ROOT)


def sources():
    paths = [ROOT / p for p in ("build_graph.py", "query_graph.py", "requirements.txt",
                                "temporal583/__init__.py", "temporal583/materials.py",
                                "temporal583/corpus.py", "temporal583/runtime.py",
                                "temporal583/providers.py", "temporal583/ledger.py",
                                "temporal583/preflight.py", "complextr329/__init__.py",
                                "complextr329/corpus.py", "complextr329/prepare.py")]
    paths += [p for p in (ROOT / "tgrag").rglob("*") if p.suffix in (".py", ".yaml", ".yml")]
    return {p.relative_to(ROOT).as_posix(): sha(p) for p in sorted(paths)}


def stage_files(folder):
    import tiktoken
    from temporal583.runtime import QueryParam, TEMPLATES, get_prompts
    from .corpus import INPUTS

    manifest = HANDOFF / "manifest.json"
    check(sha(manifest) == MANIFEST, "Unexpected handoff manifest")
    bundle = read(manifest)
    records = bundle["files"]
    (folder / "input").mkdir()
    files = {}
    for name in (*INPUTS, "baseline_config.json"):
        path = "data/complextr112/"+name if name in INPUTS else name
        dest = "input/"+name if name in INPUTS else name
        data = (HANDOFF / path).read_bytes()
        check(len(data) == records[path]["bytes"] and digest(data) == records[path]["sha256"], path)
        (folder / dest).write_bytes(data)
        files[dest] = digest(data)
    cfg = read(folder / "baseline_config.json")
    method, common = cfg["methods"]["TG-RAG"], cfg["common"]
    expected = bundle["stats"]["ComplexTR329"]
    task, = [t for t in cfg["task_matrix"] if t["dataset"] == "ComplexTR329"]
    check("TG-RAG" in task["methods"] and all(task[k] == expected[k] for k in
          ("documents", "windows", "questions")), "Task mismatch")
    check(common["automatic_retries"] == 0 and tiktoken.__version__ == common["tiktoken_version"],
          "Retry / tokenizer drift")
    commit = git("rev-parse", "HEAD").decode().strip()
    check(commit == method["commit"], "TG-RAG commit mismatch")
    git("diff", "--exit-code", commit, "--", "tgrag/configs")
    (folder / "native.patch").write_bytes(git("diff", "--no-ext-diff", commit, "--",
                                             "build_graph.py", "query_graph.py", "tgrag"))
    prompts = get_prompts()
    templates = [dict(stage=stage, role=name, official_template_path="tgrag/configs/prompts.yaml",
                      official_commit=commit, template_sha256=digest(prompts[name].encode()),
                      native_response_type=method["response_type"] if name=="local_rag_response" else None,
                      allowed_adapter_diff="Unchanged native templates",
                      expanded_system_and_user_messages_reference="offline/mock_http.jsonl -> body.messages (mock only)")
                 for stage, roles in TEMPLATES.items() for name in roles]
    save(folder / "prompt_manifest.json", templates)
    params = asdict(QueryParam.from_config(method))
    check(all(value == method[k] for k, value in params.items() if k in method), "QueryParam mismatch")
    save(folder / "resolved_config.json", dict(
        dataset=task["dataset"], method="TG-RAG", official_commit=commit, common=common,
        method_config=method, query_param=params, entity_types=prompts["DEFAULT_ENTITY_TYPES"],
        entity_type_note="Official financial defaults retained. Biography coverage is unverified.",
        data=expected, build_inputs=list(INPUTS[:2]), online_fields=["query_id","question"],
        published_at=None, snapshot_date=None, inject_reference_date=False,
        retrieval_scope="One shared 112-document index. No question-specific source filtering.",
        secondary_chunking=False, sdk_retries=0, application_retries=0, build_attempts=1,
        scoring_protocol=cfg["complextr_answer_protocol"],
        scoring_families=["Common", "DyG_native", "OriginalReference_ANY_ALL_coverage"],
        status="PREPARATION_ONLY"))
    for name in ("native.patch", "prompt_manifest.json", "resolved_config.json"):
        files[name] = sha(folder / name)
    return dict(dataset="ComplexTR329", method="TG-RAG", official_commit=commit,
                manifest_sha256=MANIFEST, source_sha256=sources(), files=files, expected=expected,
                scoring_sha256={name:records[name]["sha256"] for name in
                    ("score_answers.py","native_dyg_evaluate.py","metrics_protocol_zh.txt","return_template.json")})


async def offline(folder, cfg, expected, work):
    import httpx
    import numpy as np
    from .corpus import load_corpus, questions, insert_corpus
    from temporal583 import preflight as probes
    from temporal583.runtime import local_bge, create_graph, completion
    from temporal583.corpus import verify_storage

    docs, chunks, stats = load_corpus(folder, expected)
    stats["questions"] = len(questions(folder))
    check(stats == expected, "Counts differ from manifest")
    common = cfg["common"]
    embed, hashes = local_bge(common["model_roles"]["embedding"], device="cpu")
    sample = "An offline embedding check."
    vectors = await embed([sample, sample])
    delta = float(np.max(np.abs(vectors[0]-vectors[1])))
    check(vectors.shape == (2,1024) and vectors.dtype == np.float32 and
          np.allclose(np.linalg.norm(vectors, axis=1), 1) and delta <= 1e-6, "Embedding parity")
    try:
        await embed([" test"*8200])
    except ValueError as exc:
        check("BGE limit" in str(exc), exc)
    else:
        raise ValueError("Embedding input silently truncated")

    # Use the shared offline probes with an isolated fixed-window insert function.
    replies = iter(['("entity"<|>"A"<|>"company"<|>"test")<|COMPLETE|>', "offline summary",
                    json.dumps(dict(title="offline",summary="test",rating=1,rating_explanation="test",findings=[])),
                    '("entity"<|>"at"<|>"2023"<|>"year")<|COMPLETE|>',
                    '("granularity"<|>"year")<|COMPLETE|>', "offline answer"])
    captured = []
    def respond(req):
        check("authorization" not in req.headers, "Unexpected credentials")
        captured.append((str(req.url), json.loads(req.content), digest(req.content)))
        return httpx.Response(200, json=dict(model="mock", choices=[
            dict(message=dict(content=next(replies)),finish_reason="stop")]))

    out = folder / "offline"
    out.mkdir()
    ledger = out / "mock_http.jsonl"
    async with AsyncExitStack() as stack:
        for stage in ("build", "online"):
            call, client = completion(common, stage, ledger, transport=httpx.MockTransport(respond))
            await stack.enter_async_context(client)
            graph = create_graph(cfg, work, embed, call)
            if stage == "build":
                with patch.object(probes, "insert_corpus", insert_corpus):
                    await probes.check_build(graph, docs, chunks)
            else:
                await verify_storage(graph, docs, chunks)
                query = await probes.check_query(graph, cfg, out, chunks)
    for name in ("kv_store_full_docs.json","kv_store_text_chunks.json"):
        shutil.copyfile(work/name, out/name)
    check(read(out/"kv_store_full_docs.json")==docs and read(out/"kv_store_text_chunks.json")==chunks,
          "KV export mismatch")
    sent = [json.loads(line) for line in ledger.read_text(encoding="utf-8").splitlines()]
    sent = [x for x in sent if x["event"]=="prepared"]
    templates = read(folder / "prompt_manifest.json")
    check(len(captured)==len(sent)==len(templates)==6, "Expected six mock requests")
    for row, wire, prompt in zip(sent, captured, templates):
        stage = prompt["stage"]
        spec = common["model_roles"][stage]
        url, body, body_hash = wire
        check((url,body,body_hash)==(row["url"],row["body"],row["body_sha256"]) and
              url==spec["chat_completions_url"] and row["mock"] and row["stage"]==stage and
              row["template"]==prompt["role"] and row["template_sha256"]==prompt["template_sha256"],
              "Mock template or wire drift")
        check(all(body[k]==spec[k] for k in ("model","reasoning_effort","stream","n")), "Model fields")
        if stage=="build":
            check(body["max_tokens"]==65536 and body["thinking"]=={"type":"enabled"}
                  and "max_completion_tokens" not in body, "Build fields")
        else:
            check(body["max_completion_tokens"]==(65536 if row["template"]=="local_rag_response" else 32768)
                  and not set(body).intersection({"temperature","top_p","thinking","max_tokens"}), "Online fields")
    resolved = read(folder / "resolved_config.json")
    source = chunks[query["delivered_chunk"]]["content"]
    check(query["query_param"]==resolved["query_param"], "Native params changed")
    check(source in sent[0]["body"]["messages"][0]["content"] and
          source in sent[-1]["body"]["messages"][0]["content"] and
          ",".join(resolved["entity_types"]) in sent[0]["body"]["messages"][0]["content"],
          "Source or native entity types missing")
    return dict(status="PASS", dataset="ComplexTR329", scope="offline preparation only",
                data=stats, remote_calls=0, formal_build=False, formal_questions_answered=0,
                evaluation_blocked=True, mock_http_requests=len(sent), source_reload_exact=True,
                query=query, bge_hashes=hashes, embedding="CPU FP32 CLS L2",
                bge_max_abs_difference=delta, long_input_rejected=True,
                offline_sha256={p.name:sha(p) for p in out.iterdir()})


def verify(freeze):
    from .corpus import validate, load_corpus, questions
    folder, cfg, expected = validate(freeze, stage="verify")
    lock = read(folder / "freeze.json")
    check(lock["source_sha256"]==sources() and git("rev-parse","HEAD").decode().strip()==lock["official_commit"],
          "Source or commit drift")
    report = read(folder / "report.json")
    check(report["freeze"]==freeze and report["freeze_sha256"]==sha(folder/"freeze.json")
          and report["status"]=="PASS" and report["remote_calls"]==0, "Preflight mismatch")
    for name, checksum in report["offline_sha256"].items():
        check(sha(folder/"offline"/name)==checksum, name)
    docs, chunks, stats = load_corpus(folder, expected)
    stats["questions"]=len(questions(folder))
    check(stats==report["data"]==expected and docs==read(folder/"offline/kv_store_full_docs.json")
          and chunks==read(folder/"offline/kv_store_text_chunks.json"), "Source reload failed")
    print("VERIFIED", folder, stats, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", metavar="FREEZE_ID")
    args = parser.parse_args()
    sys.addaudithook(guard)
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
                      TEMPORAL_RAG_ENABLE_SEASONAL_MATCHING="0")
    from .corpus import RUN
    if args.verify:
        verify(args.verify)
        return
    RUN.mkdir(exist_ok=True, parents=True)
    # On Windows, TemporaryDirectory's private ACL survives a directory rename.
    # Use the same inherited access as RUN and publish only the checked subtree.
    temp = RUN / (".prepare-" + uuid4().hex)
    temp.mkdir()
    try:
        folder = temp/"stage"
        folder.mkdir()
        lock = stage_files(folder)
        freeze = digest(json.dumps(lock,sort_keys=True).encode())[:16]
        target = RUN / freeze
        if not target.exists():
            save(folder/"freeze.json", lock)
            report = asyncio.run(offline(folder,read(folder/"baseline_config.json"),lock["expected"],
                                         temp/"mock_graph"))
            report.update(freeze=freeze, freeze_sha256=sha(folder/"freeze.json"))
            save(folder/"report.json",report)
            check(lock["source_sha256"]==sources(), "Sources changed during preflight")
            folder.rename(target)
    finally:
        shutil.rmtree(temp)
    verify(freeze)


if __name__=="__main__":
    main()
