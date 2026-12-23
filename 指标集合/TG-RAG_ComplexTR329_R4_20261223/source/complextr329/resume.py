"""Recover the pinned ComplexTR329 graph from recorded build receipts, offline by default."""
import argparse
import asyncio
from collections import Counter
from contextlib import closing
import json
import os
from pathlib import Path
import shutil
import sqlite3
import sys
import time
import uuid

import httpx

from temporal583.ledger import BuildLedger, shared_slot
from temporal583.materials import ROOT, check, digest, read, save, sha
from temporal583.providers import resolve
from . import build as job
from .corpus import RUN
from .progress import Progress

ORIGIN = "6cb40dd2e5944a3fb4ae54dae88d007d"
ORIGINAL_SHA = "10f3ef836c86ebe0d0a2209aa05d2afa8c3d8de06ff7005491db4ee950e14f26"
REFUSALS = {
    57: "complextr-chunk-0095",
    89: "complextr-chunk-0120",
    101: "complextr-chunk-0097",
    152: "complextr-chunk-0076",
    796: '"1989"',
}
BASE = RUN / job.FREEZE
FOLDER = BASE / "build"
DB = FOLDER / "requests.sqlite3"
BACKUP = FOLDER / "before_recovery_796.sqlite3"


def fingerprint(meta):
    return digest(
        json.dumps(
            [meta[k] for k in ("url", "source", "template_sha256", "body_sha256")], sort_keys=True
        ).encode()
    )


def refused(row):
    if row["state"] == "REFUSED":
        return True
    if row["state"] != "HTTP_ERROR" or row["http_status"] != 400:
        return False
    try:
        return str(json.loads(row["receipt"])["error"]["code"]) == "1301"
    except (TypeError, KeyError, ValueError):
        return False


def check_origin(db):
    row = db.execute("SELECT freeze,mock FROM binding WHERE id=1").fetchone()
    check(row and tuple(row) == (job.FREEZE, 0), "Wrong or simulated source ledger")
    rows = db.execute("SELECT * FROM attempts WHERE id<=796 ORDER BY id").fetchall()
    check(len(rows) == 796 and all(r["run"] == ORIGIN for r in rows), "Unexpected original run")
    check({r["id"]: r["source"] for r in rows if refused(r)} == REFUSALS, "Unexpected refusals")
    check(
        Counter(r["template"] for r in rows if r["state"] == "SUCCESS")
        == {job.EXTRACT: 156, job.REPORT: 635},
        "Unexpected receipt counts",
    )
    for row in rows:
        meta = json.loads(row["request"])
        check(
            row["fingerprint"] == fingerprint(meta)
            and row["source"] == meta["source"]
            and row["template"] == meta["template"]
            and meta["stage"] == "build"
            and not meta["mock"],
            "Ledger fingerprint mismatch",
        )
    return rows


def audit(snapshot=False):
    check(DB.is_file(), "Original ledger missing")
    source = BACKUP if BACKUP.exists() else DB
    check(sha(source) == ORIGINAL_SHA, "Original ledger has changed")
    # Never overwrite the preserved copy. Publication is atomic under the build lock.
    if snapshot and not BACKUP.exists():
        tmp = FOLDER / "before_recovery.tmp"
        shutil.copyfile(DB, tmp)
        check(sha(tmp) == ORIGINAL_SHA, "Ledger changed during snapshot")
        tmp.rename(BACKUP)
    with closing(sqlite3.connect(DB.resolve().as_uri() + "?mode=ro", uri=True)) as db:
        db.row_factory = sqlite3.Row
        rows = check_origin(db)
        if BACKUP.exists():
            with closing(sqlite3.connect(BACKUP.resolve().as_uri() + "?mode=ro", uri=True)) as backup:
                check(
                    [tuple(x) for x in rows]
                    == backup.execute("SELECT * FROM attempts ORDER BY id").fetchall(),
                    "Original rows changed after backup",
                )
        check(not db.execute("SELECT 1 FROM decisions LIMIT 1").fetchone(), "Review manual decisions")
        bad = [
            r["id"]
            for r in db.execute("SELECT * FROM attempts WHERE id>796 AND state!='SUCCESS'")
            if r["parent"] is not None or not refused(r)
        ]
        return dict(
            freeze=job.FREEZE,
            original_run=ORIGIN,
            original_windows_ok=156,
            original_community_ok=635,
            original_community_total=735,
            saved_refusals=REFUSALS,
            blocking_attempts=bad,
            added_attempts=db.execute("SELECT count(*) FROM attempts WHERE id>796").fetchone()[0],
            complete=(FOLDER / "complete.json").exists(),
        )


class RecoveryLedger(job.ConstructionLedger):
    """Each exact GLM refusal permits at most one linked, prompt-identical Terra attempt."""

    def __init__(self, folder, templates, common, terra, *, concurrency=1, **kwargs):
        self.common = common
        self.terra = terra
        self.used = {}
        self.superseded = []
        self.counts = Counter()
        super().__init__(folder, templates, concurrency, **kwargs)

    def terra_request(self, original, parent):
        from temporal583.runtime import proxy

        spec = self.common["model_roles"]["online"]
        data = original["body"]
        body = dict(
            model=spec["model"],
            reasoning_effort=spec["reasoning_effort"],
            n=1,
            stream=False,
            messages=data["messages"],
            max_completion_tokens=self.common["answer_output_limit"],
        )
        if "response_format" in data:
            body["response_format"] = data["response_format"]
        url = spec["chat_completions_url"]
        req = self.terra.build_request("POST", url, json=body)
        meta = dict(
            original,
            id=uuid.uuid4().hex,
            url=url,
            body=body,
            body_sha256=digest(req.content),
            proxy_tokens=proxy(body),
            fallback_for=parent,
            policy="saved_provider_refusal_once",
        )
        return req, meta

    async def transmit(self, client, req, meta, parent=None):
        async with self.slots:
            check(not self.halted, "Recovery paused")
            async with shared_slot(self.pools) as idx:
                check(not self.halted, "Recovery paused")
                attempt, _, error = await BuildLedger._send_once(
                    self,
                    client,
                    req,
                    fingerprint(meta),
                    dict(meta, retry_number=0, retry_limit=0),
                    parent,
                    idx,
                )
            if error:
                self.halted = True
                raise error
            return self.db.execute("SELECT * FROM attempts WHERE id=?", (attempt,)).fetchone()

    async def obtain(self, client, req, meta):
        key = fingerprint(meta)
        row = self.db.execute(
            "SELECT * FROM attempts WHERE fingerprint=? ORDER BY id DESC LIMIT 1", (key,)
        ).fetchone()
        cached = row is not None
        if row is None:
            # All 160 extraction requests must be identical to the frozen originals.
            check(meta["template"] != job.EXTRACT, "Source window request drift: " + meta["source"])
            row = await self.transmit(client, req, meta)
        if refused(row):
            saved = json.loads(row["request"])
            check(
                saved["body"] == meta["body"] and saved["url"] == meta["url"] and row["parent"] is None,
                "Refusal not bound to this request",
            )
            parent = row["id"]
            request, fallback = self.terra_request(saved, parent)
            children = self.db.execute("SELECT * FROM attempts WHERE parent=?", (parent,)).fetchall()
            check(len(children) <= 1, "Multiple recovery decisions")
            if children:
                row = children[0]
                check(row["fingerprint"] == fingerprint(fallback), "Fallback request changed")
            else:
                cached = False
                row = await self.transmit(self.terra, request, fallback, parent)
        check(row["state"] == "SUCCESS", f"Attempt {row['id']} {row['state']} isolated, no resend")
        return row, cached

    async def send(self, client, req, meta):
        if (
            meta["template"] != job.EXTRACT
            and self.progress
            and "FAILED" in self.progress.windows.values()
        ):
            self.halted = True
            raise ValueError("Window parsing failed; summary generation stopped")
        check(
            meta["stage"] == "build"
            and self.mock == meta["mock"]
            and meta["template_sha256"] == self.templates[meta["template"]],
            "Unexpected prompt",
        )
        spec = self.common["model_roles"]["build"]
        body = meta["body"]
        check(
            meta["url"] == spec["chat_completions_url"]
            and all(body[k] == spec[k] for k in ("model", "reasoning_effort", "thinking", "n", "stream"))
            and body["max_tokens"] == 65536
            and digest(req.content) == meta["body_sha256"],
            "Build wire drift",
        )
        started = time.monotonic()
        async with self.keys.setdefault(fingerprint(meta), asyncio.Lock()):
            check(not self.halted, "Recovery paused")
            try:
                row, reused = await self.obtain(client, req, meta)
                content = json.loads(row["receipt"])["choices"][0]["message"]["content"]
                check(isinstance(content, str) and content.strip(), "Missing receipt body")
            except BaseException as exc:
                self.halted = True
                self._window_event(meta, False, False, time.monotonic() - started, type(exc).__name__)
                raise
            self.reused += int(reused)
            model = json.loads(row["request"])["body"]["model"]
            self.counts[(meta["template"], model, "reused" if reused else "new")] += 1
            self.used[(meta["template"], meta["source"])] = row["id"]
            self._window_event(meta, True, reused, time.monotonic() - started)
            return content

    def check_coverage(self, chunks, reports):
        for role, expected in ((job.EXTRACT, set(chunks)), (job.REPORT, set(reports))):
            check(
                {src for kind, src in self.used if kind == role} == expected, "Missing current receipts"
            )
        # Repair may alter a community's request or remove that community entirely.
        # Keep obsolete refusals for audit, but don't build a stale summary.
        for item in super().pending():
            old = self.db.execute("SELECT * FROM attempts WHERE id=?", (item["id"],)).fetchone()
            check(
                item["template"] == job.REPORT and refused(old) and old["parent"] is None,
                "Unresolved non-community attempt",
            )
            current = self.used.get((job.REPORT, item["source"]))
            check(current is not None or item["source"] not in reports, "Missing replacement")
            self.superseded.append(
                dict(
                    original_attempt=item["id"],
                    source=item["source"],
                    replaced_by=current,
                    reason="changed_or_removed_community",
                )
            )

    def pending(self):
        obsolete = {r["original_attempt"] for r in self.superseded}
        return [x for x in super().pending() if x["id"] not in obsolete]

    def summary(self):
        return dict(
            super().summary(),
            superseded=self.superseded,
            usage=[
                dict(template=t, model=m, kind=k, count=n)
                for (t, m, k), n in sorted(self.counts.items())
            ],
            receipts=[dict(template=t, source=s, attempt=i) for (t, s), i in self.used.items()],
        )


async def run(base, docs, chunks, stats, cfg, ledger, *, device="cpu", transport=None, embed=None):
    from temporal583.runtime import completion, create_graph, local_bge

    check((transport is not None) == ledger.mock, "Mock/live mismatch")
    common = cfg["common"]
    plan = dict(
        dataset="ComplexTR329",
        method="TG-RAG",
        freeze=job.FREEZE,
        mode="recovery",
        mock=ledger.mock,
        original_run=ORIGIN,
        original_sha256=ORIGINAL_SHA,
        data=stats,
        device=device,
        concurrency=ledger.concurrency,
        automatic_retries=0,
        build=common["model_roles"]["build"],
        refusal_only=common["model_roles"]["online"],
        policy=common["construction_fallback"],
        hash_seed=0,
        code_sha256={
            p.name: sha(p)
            for p in (
                Path(__file__),
                Path(job.__file__),
                Path(__file__).with_name("progress.py"),
                ROOT / "resume_complextr329.ps1",
            )
        },
    )
    progress = Progress(
        ROOT / "results" if not ledger.mock else base / "results", ledger.run, plan, chunks
    )
    ledger.progress = progress
    graph_dir = progress.path / "graph"
    state = "FAILED"
    details = dict(graph_path=str(graph_dir))
    try:
        progress.stage("加载本地 BGE-M3，核对续建来源")
        if not ledger.mock:
            embed, hashes = local_bge(common["model_roles"]["embedding"], device)
            details["embedding_sha256"] = hashes
        check(embed is not None, "Missing embedder")
        call, client = completion(common, "build", ledger, live=not ledger.mock, transport=transport)
        async with client:
            graph = create_graph(cfg, graph_dir, embed, call)
            await job.construct(graph, docs, chunks, progress, ledger)
            progress.stage("重载原文、窗口、双层图、向量与社区摘要")
            loaded = create_graph(cfg, graph_dir, embed, call)
            reports = set(await loaded.community_reports.all_keys())
            ledger.check_coverage(chunks, reports)
            counts, failed = await job.verify_graph(loaded, docs, chunks, progress, ledger)
            check(not failed and not ledger.pending(), "Incomplete recovery")
            check(
                counts["time_edges"] > 0 and len(loaded.entities_vdb._embeddings) > 0,
                "Missing time hierarchy edges or entity vectors",
            )
        details.update(
            graph_counts=counts,
            failed_window_count=0,
            failed_window_ids=[],
            graph_sha256={p.name: sha(p) for p in graph_dir.iterdir() if p.is_file()},
        )
        state = "COMPLETE"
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
    summary = details["ledger"]
    manifest = dict(
        status=state,
        method="TG-RAG",
        dataset="ComplexTR329",
        freeze=job.FREEZE,
        original_run=ORIGIN,
        run_id=ledger.run,
        output_directory=str(progress.path),
        completed_local=time.strftime("%Y-%m-%d %H:%M:%S"),
        automatic_retries=0,
        mixed_build=len({x["model"] for x in summary["usage"]}) > 1,
        backup_sha256=ORIGINAL_SHA,
        original_windows_failed=4,
        original_reports_ok=635,
        provider_usage=summary["usage"],
        superseded=summary["superseded"],
        ledger_path=str(base / "build" / "requests.sqlite3"),
        mock=ledger.mock,
        **{k: v for k, v in details.items() if k != "ledger"},
    )
    save(progress.file("manifest.json"), manifest)
    tmp = base / "build" / "recovered.tmp"
    save(tmp, manifest)
    tmp.rename(base / "build" / "complete.json")
    print("COMPLETE", counts, graph_dir, flush=True)
    return manifest


async def live(args):
    base, cfg, docs, chunks, stats = job.inputs()
    check(base == BASE and os.environ.get("PYTHONHASHSEED") == "0", "Use resume_complextr329.ps1")
    common = cfg["common"]
    resolve(common, "build")
    _, token = resolve(common, "online")
    with closing(
        RecoveryLedger(
            FOLDER, read(BASE / "prompt_manifest.json"), common, None, concurrency=args.concurrency
        )
    ) as ledger:
        check(
            not (FOLDER / "complete.json").exists() and not (FOLDER / "partial.json").exists(),
            "Unexpected prior completion",
        )
        check(not audit(snapshot=True)["blocking_attempts"], "Review isolated attempts first")
        async with httpx.AsyncClient(
            headers={"Authorization": "Bearer " + token},
            transport=httpx.AsyncHTTPTransport(retries=0, trust_env=False),
            trust_env=False,
            follow_redirects=False,
            timeout=600,
        ) as client:
            ledger.terra = client
            await run(base, docs, chunks, stats, cfg, ledger, device=args.device)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live", action="store_true")
    parser.add_argument(
        "--allow-terra", action="store_true", help="Authorize one Terra call per saved refusal"
    )
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--concurrency", choices=range(1, 9), type=int, default=1)
    args = parser.parse_args()
    sys.addaudithook(job.restrict_inputs)
    os.environ.update(
        HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", TEMPORAL_RAG_ENABLE_SEASONAL_MATCHING="0"
    )
    info = audit()
    if info["complete"]:
        print("Already complete:", read(FOLDER / "complete.json")["graph_path"])
        return
    if not args.live:
        print(json.dumps(dict(info, mode="READ_ONLY", network_calls=0), indent=2))
        return
    if not args.allow_terra:
        parser.error("Saved refusals require explicit --allow-terra")
    check(not info["blocking_attempts"], "Review isolated attempts. No automatic resends.")
    asyncio.run(live(args))


if __name__ == "__main__":
    main()
