"""Run both native construction stages for the pinned ComplexTR329 inputs."""
import argparse
import asyncio
from contextlib import closing
import json
import os
from pathlib import Path
import sqlite3
import sys
import time

from temporal583.materials import ROOT, check, read, save, sha
from temporal583.ledger import BuildLedger
from temporal583.providers import configured, resolve
from .corpus import validate, load_corpus, insert_corpus
from .progress import Progress

FREEZE = "6425000a5400dced"
PREFLIGHT = "00497a75cbdd669a1ade8d7f2f8ea42a868658de4d20ef28c7fd71a8951f8d55"
EXTRACT = "temporal_entity_extraction_new"
REPORT = "community_report"


def restrict_inputs(event, args):
    if event == "open" and isinstance(args[0], (str, bytes)):
        path = os.fsdecode(args[0]).replace("\\", "/").lower()
        if path.endswith(("queries.jsonl", "_labels.jsonl")) or (
            "evaluation" in path.split("/") and "/tgrag/src/evaluation/" not in path
        ):
            raise PermissionError("Queries and evaluation are excluded from graph construction")


def inputs():
    folder, cfg, expected = validate(FREEZE, stage="build")
    check(sha(folder / "report.json") == PREFLIGHT, "Unexpected preflight")
    check(
        cfg["common"]["automatic_retries"] == 0
        and cfg["common"]["max_concurrent_api_calls_per_account"] == 8,
        "Unexpected retry or account settings",
    )
    docs, chunks, stats = load_corpus(folder, expected)
    return folder, cfg, docs, chunks, stats


def status(folder):
    result = dict(dataset="ComplexTR329", freeze=FREEZE, status="NOT_STARTED", automatic_retries=0)
    db = folder / "requests.sqlite3"
    if db.exists():
        with closing(sqlite3.connect(db.resolve().as_uri() + "?mode=ro", uri=True)) as conn:
            result["status"] = "INCOMPLETE_OR_RUNNING"
            result["attempts"] = [
                dict(template=t, state=s, count=n)
                for t, s, n in conn.execute(
                    "SELECT template,state,count(*) FROM attempts GROUP BY template,state"
                )
            ]
    for state in ("complete", "partial"):
        path = folder / (state + ".json")
        if path.exists():
            result.update(read(path))
            break
    return result


class ConstructionLedger(BuildLedger):
    def __init__(self, folder, templates, concurrency, **kwargs):
        self.templates = {x["role"]: x["template_sha256"] for x in templates if x["stage"] == "build"}
        self.progress = None
        super().__init__(
            folder,
            FREEZE,
            concurrency=concurrency,
            automatic_retries=0,
            continue_after_failure=True,
            retry_existing=False,
            **kwargs
        )

    async def send(self, client, req, meta):
        body = meta["body"]
        check(
            meta["template_sha256"] == self.templates[meta["template"]]
            and body["model"] == "glm-5.3-flash"
            and body["reasoning_effort"] == "low"
            and body["max_tokens"] == 65536
            and body["thinking"] == {"type": "enabled"}
            and "max_completion_tokens" not in body,
            "Unfrozen build request",
        )
        return await super().send(client, req, meta)

    def _window_event(self, meta, success, reused, elapsed, state=None):
        super()._window_event(meta, success, reused, elapsed, state)
        if meta["template"] == REPORT and self.progress:
            self.progress.record(
                meta["source"],
                success=success,
                reused=reused,
                elapsed=elapsed,
                detail=state,
                community=True,
            )
        # Only isolated extraction errors may be skipped. Never churn on auth or limit errors.
        if not success and (meta["template"] != EXTRACT or state in ("AUTH", "FORBIDDEN", "RATE_LIMIT")):
            self.halted = True

    async def _send_once(self, *args, **kwargs):
        result = await super()._send_once(*args, **kwargs)
        _, response, error = result
        if error is not None or not response.is_success:
            # GLM 1301 is a content-specific refusal. Other HTTP errors can
            # affect every window and must not drain the remaining queue.
            try:
                refusal = (
                    response is not None
                    and response.status_code == 400
                    and str(response.json()["error"]["code"]) == "1301"
                )
            except (ValueError, KeyError, TypeError):
                refusal = False
            if not refusal:
                self.continue_after_failure = False
                self.halted = True
        return result


async def construct(graph, docs, chunks, progress, ledger):
    def window_done(cid, **kwargs):
        if ledger.halted and cid not in ledger.window_events:
            return
        progress.record(cid, **kwargs)
        if len(progress.windows) == len(chunks) and not ledger.halted:
            progress.stage("合并实体关系与构建向量索引")

    graph.window_callback = window_done
    graph.window_event_getter = lambda cid: ledger.window_events.get(cid, {})
    graph.addon_params["continue_on_window_error"] = True
    check(
        graph.addon_params["build_attempts"] == 1
        and graph.entity_extract_max_gleaning == 0
        and not graph.enable_incremental
        and graph.enable_community_summary,
        "Native config drift",
    )
    hierarchy = graph.building_temporal_hierarchy_func

    async def timed_hierarchy(*args, **kwargs):
        check(not ledger.halted, "Provider stopped, inspect ledger")
        progress.stage("构建时间层级图")
        result = await hierarchy(*args, **kwargs)
        progress.report_total = len(graph.temporal_hierarchy_graph._graph)
        check(progress.report_total > 0, "No time nodes")
        progress.stage("社区摘要请求")
        return result

    graph.building_temporal_hierarchy_func = timed_hierarchy
    progress.stage("实体关系抽取")
    await insert_corpus(graph, docs, chunks)
    check(not ledger.halted, "Provider stopped, inspect ledger")


async def verify_graph(graph, docs, chunks, progress, ledger):
    from temporal583.corpus import verify_storage

    await verify_storage(graph, docs, chunks)
    kg = graph.chunk_entity_relation_graph._graph
    times = graph.temporal_hierarchy_graph._graph
    reports = set(await graph.community_reports.all_keys())
    check(not kg.is_directed() and times.is_directed(), "Invalid graph layers")
    check(
        reports == set(times) == set(progress.reports) and "FAILED" not in progress.reports.values(),
        "Incomplete community coverage",
    )
    for key in reports:
        report = await graph.community_reports.get_by_id(key)
        check(
            report.get("report_string") and isinstance(report.get("report_json"), dict),
            "Invalid saved community report",
        )
    counts = dict(
        documents=len(docs),
        windows=len(chunks),
        entities=len(kg),
        relations=kg.number_of_edges(),
        time_nodes=len(times),
        time_edges=times.number_of_edges(),
        reports=len(reports),
        relation_vectors=len(graph.relations_vdb._embeddings),
    )
    check(all(n > 0 for k, n in counts.items() if k != "time_edges"), "Empty graph or index")
    check(set(progress.windows) == set(chunks) and not ledger.halted, "Incomplete window processing")
    failed = sorted(k for k, state in progress.windows.items() if state == "FAILED")
    receipts = {
        x[0]
        for x in ledger.db.execute(
            "SELECT source FROM attempts WHERE template=? AND state='SUCCESS'", (EXTRACT,)
        )
    }
    check(set(chunks) - set(failed) <= receipts, "Missing successful extraction receipts")
    check(
        all(x["template"] == EXTRACT and x["source"] in failed for x in ledger.pending()),
        "Unresolved non-window calls",
    )
    return counts, failed


async def build(base, cfg, docs, chunks, stats, ledger, device):
    common = cfg["common"]
    output = ROOT / "results"
    plan = dict(
        freeze=FREEZE,
        method="TG-RAG",
        dataset="ComplexTR329",
        data=stats,
        model=common["model_roles"]["build"],
        embedding=common["model_roles"]["embedding"],
        method_config=cfg["methods"]["TG-RAG"],
        device=device,
        concurrency=ledger.concurrency,
        automatic_retries=0,
        hash_seed=0,
        preflight_sha256=PREFLIGHT,
        mock=ledger.mock,
        ledger_path=str(base / "build" / "requests.sqlite3"),
        build_code_sha256={
            p.name: sha(p)
            for p in [
                Path(__file__),
                Path(__file__).with_name("progress.py"),
                Path(__file__).resolve().parents[1] / "build_complextr329.ps1",
            ]
        },
    )
    progress = Progress(output, ledger.run, plan, chunks)
    ledger.progress = progress
    path = progress.path / "graph"
    state = "FAILED"
    details = dict(graph_path=str(path))
    try:
        progress.stage("加载本地 BGE-M3")
        from temporal583.runtime import local_bge, completion, create_graph

        embed, hashes = local_bge(common["model_roles"]["embedding"], device)
        details["embedding_sha256"] = hashes
        call, client = completion(common, "build", ledger, live=True)
        async with client:
            graph = create_graph(cfg, path, embed, call)
            await construct(graph, docs, chunks, progress, ledger)
            progress.stage("重载并验收双层图与社区报告")
            loaded = create_graph(cfg, path, embed, call)
            counts, failed = await verify_graph(loaded, docs, chunks, progress, ledger)
        details.update(
            graph_counts=counts,
            failed_window_ids=failed,
            failed_window_count=len(failed),
            graph_sha256={p.name: sha(p) for p in path.iterdir() if p.is_file()},
        )
        state = "PARTIAL" if failed else "COMPLETE"
    except BaseException as exc:
        if isinstance(exc, (KeyboardInterrupt, SystemExit, asyncio.CancelledError)):
            state = "INTERRUPTED"
        progress.errors.append(
            dict(stage=progress.phase, error_type=type(exc).__name__, message=str(exc))
        )
        raise
    finally:
        details["ledger"] = ledger.summary()
        progress.finish(state, details)
    manifest = dict(
        status=state,
        freeze=FREEZE,
        run_id=ledger.run,
        output_directory=str(progress.path),
        graph_path=str(path),
        graph_counts=counts,
        failed_window_ids=failed,
        failed_window_count=len(failed),
        graph_sha256=details["graph_sha256"],
        completed_local=time.strftime("%Y-%m-%d %H:%M:%S"),
        automatic_retries=0,
    )
    save(progress.file("manifest.json"), manifest)
    tmp = base / "build" / "manifest.tmp"
    save(tmp, manifest)
    tmp.replace(tmp.with_name(state.lower() + ".json"))
    print("GRAPH =", path, flush=True)
    return state


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live", action="store_true", help="Send paid construction requests")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--concurrency", type=int, choices=range(1, 9), default=1)
    args = parser.parse_args()
    sys.addaudithook(restrict_inputs)
    os.environ.update(
        HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", TEMPORAL_RAG_ENABLE_SEASONAL_MATCHING="0"
    )
    base, cfg, docs, chunks, stats = inputs()
    folder = base / "build"
    if not args.live:
        print(
            json.dumps(
                dict(
                    status(folder),
                    data=stats,
                    credential_configured=configured(cfg["common"], "build"),
                    mode="READ_ONLY",
                    network_calls=0,
                ),
                ensure_ascii=False,
                indent=2,
            )
        )
        return
    check(os.environ.get("PYTHONHASHSEED") == "0", "Use build_complextr329.ps1")
    if (folder / "complete.json").is_file():
        print("Already complete:", read(folder / "complete.json")["graph_path"])
        return
    resolve(cfg["common"], "build")
    with closing(
        ConstructionLedger(folder, read(base / "prompt_manifest.json"), args.concurrency)
    ) as ledger:
        check(
            not any((folder / name).exists() for name in ("complete.json", "partial.json")),
            "Existing build manifest. Inspect status before further work.",
        )
        check(
            not ledger.pending(),
            "Unresolved attempts isolated. No automatic resend. Inspect requests.sqlite3.",
        )
        result = asyncio.run(build(base, cfg, docs, chunks, stats, ledger, args.device))
        if result != "COMPLETE":
            raise SystemExit("PARTIAL: check failures and graph manifest before evaluation.")


if __name__ == "__main__":
    main()
