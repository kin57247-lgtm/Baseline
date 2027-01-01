"""Per-invocation snapshots and synchronized local progress for TimeQA-Hard."""
from datetime import datetime
from pathlib import Path
import shutil
import threading
import time

import complextr_log as log

CURRENT = None


def event(message, phase=None):
    if CURRENT:
        CURRENT.emit(message, phase)


def clock(seconds):
    h, r = divmod(int(seconds), 3600)
    m, s = divmod(r, 60)
    return f"{h:02d}:{m:02d}:{s:02d}"


def allocate(parent, stage, limit, retries, stamp):
    scope = f"first{limit}" if limit else "full"
    base = f"TH-RAG_TimeQA-Hard_{stage}_{scope}_r{retries}_{stamp}"
    for i in range(10000):
        root = parent / (base if not i else f"{base}_{i:02d}")
        try:
            root.mkdir()
            return root
        except FileExistsError:
            continue
    raise RuntimeError("Job directory collision")


def named(root, file):
    return root / (root.name + "_" + file)


# Only the audited pre-repair build can be imported across this code change.
PRE_REPAIR = "ba38257dfce9107aad4248f60c68fc631f887a5f8c914226fe50e2328e449b2c"


def choose(parent, root, dep, args):
    if args.fresh and args.stage == "build":
        return None
    jobs = []
    for p in parent.glob("TH-RAG_TimeQA-Hard_*/run.json"):
        if p.parent == root:
            continue
        meta = log.read(p)
        legacy = (args.stage in ("index", "supplement") and args.retries == 10
                  and meta.get("stage") == "build" and meta["dependency"] == PRE_REPAIR)
        if (meta["dependency"] != dep and not legacy) or meta["run_id"] != p.parent.name or not meta.get("initialized"):
            continue
        stage = meta["stage"]
        if args.stage in ("build", "supplement", "index"):
            if stage not in ("build", "supplement", "index"):
                continue
        elif args.stage == "export":
            if stage != "qa" or not meta.get("qa_dependency") or meta.get("remaining") != 0:
                continue
        elif not meta.get("shared_graph") or stage == "export":
            continue
        jobs.append((meta["started_at"], p.parent, meta))
    if not jobs:
        if args.stage != "build":
            raise RuntimeError("未找到同配置、同重试策略的前置批次，请检查阶段和 --retries。")
        return None
    jobs.sort(reverse=True)
    if args.stage == "qa" and not args.fresh:
        index = jobs[0][2]["index_id"]
        for _, path, meta in jobs:
            if meta["index_id"] == index and meta["stage"] == "qa" and meta.get("qa_dependency"):
                return path
    return jobs[0][1]


def inherit(root, run, args):
    source = choose(root.parent, root, run["dependency"], args)
    if source is None:
        return
    meta = log.read(source / "run.json")
    if meta["dependency"] == PRE_REPAIR and args.stage in ("index", "supplement"):
        previous = meta["settings"]
        expected = dict(run["settings"])
        hashes = dict(expected["source_sha256"])
        for name in ("run_timeqa.py", "timeqa_graph.py", "timeqa_job.py", "timeqa_export.py"):
            hashes[name] = previous["source_sha256"][name]
        expected["source_sha256"] = hashes
        if (log.digest(previous) != PRE_REPAIR or previous != expected
                or meta["index_id"] != "005cdaae788c3667cc3088298b15a7c019b37ed06a7859ec7e9fe92161ac8d1e"):
            raise ValueError("Unverified pre-repair build")
        run["build_dependency"] = PRE_REPAIR
        log.write(root / "provenance" / "sessions" / "original_settings.json", previous)
    elif meta["settings"] != run["settings"]:
        raise ValueError("Snapshot settings changed")
    for key in ("build_dependency", "offline_empty", "supplement_retries"):
        if key in meta:
            run[key] = meta[key]
    if run.get("build_dependency"):
        run["differences"].append("Original request fingerprints retained for the audited build. "
                                  "Terra supplement uses the same prompts, zero automatic retries. "
                                  "Reviewed year-only lists with an empty JSON response contribute no edges.")
    with_qa = args.stage == "export" or (
        args.stage == "qa" and not args.fresh and meta.get("qa_dependency")
    )
    run["parent_run"] = source.name
    event(f"复制匹配断点 {source.name}", "恢复")
    if meta.get("shared_graph"):
        for k in ("index_id", "shared_graph", "graph_manifest_sha256", "construction"):
            run[k] = meta[k]
        run["graph_owner"] = meta.get("graph_owner", source.name)
        folder = Path(meta["shared_graph"]).parent
        if folder.parent != Path("provenance") or not folder.name.startswith("index_"):
            raise ValueError("Unexpected graph directory")
        shutil.copytree(source / folder, root / folder)
    if with_qa:
        run["qa_dependency"] = meta["qa_dependency"]
        run["partial_index_accepted"] = meta.get("partial_index_accepted", False)
    # Never leave an old failed aggregate pointing at a newly replaced receipt
    # if the retry is interrupted. Its source batch stays intact.
    selected = {s.get("query_id", s.get("chunk_id")) for s in log.read(named(root, "samples.json"))}
    for sub in (
        "ledger/requests",
        "ledger/history/requests",
        "ledger/build",
        "ledger/questions",
        "provenance/queries",
    ):
        if sub in ("ledger/questions", "provenance/queries") and not with_qa:
            continue
        dest = root / sub
        dest.mkdir(exist_ok=True, parents=True)
        for file in (source / sub).glob("*.json"):
            if sub.endswith("/requests") and not with_qa and log.read(file)["stage"] != "build":
                continue
            if args.retries and args.stage == "qa" and sub == "ledger/questions":
                rec = log.read(file)["result"]
                if rec["query_id"] in selected and rec["status"] in ("FAILED", "NO_RECEIPT"):
                    continue
            if args.retries and args.stage == "build" and sub == "ledger/build":
                rec = log.read(file)
                if (
                    rec["item"] in selected
                    and rec["failed"]
                    and len(rec["attempts"]) == 1
                    and not rec["attempts"][0]["refusal"]
                ):
                    continue
            shutil.copy2(file, dest / file.name)
    for name in ("failed_windows.jsonl",):
        if (source / name).exists():
            shutil.copy2(source / name, root / name)
    prev = source / "provenance" / "sessions"
    if prev.exists():
        shutil.copytree(prev, root / "provenance" / "sessions", dirs_exist_ok=True)
    log.write(
        root / "provenance" / "sessions" / (source.name + ".json"),
        dict(
            run_id=source.name,
            sessions=meta["sessions"],
            phase=meta["phase"],
            parent=meta.get("parent_run"),
        ),
    )


class Job:
    def __init__(self, root, started, total):
        self.root = root
        self.started = started
        self.phase = "初始化"
        self.total = total
        self.reused = self.good = self.failed = self.held = 0
        self.start_samples = None
        self.metrics = {}
        self.items = {}
        self.lock = threading.RLock()
        self.quit = threading.Event()
        self.path = named(root, "progress.log")
        self.thread = threading.Thread(target=self.heartbeat, daemon=True)
        self.emit(f"启动 | 目录 {root} | 日志 {self.path}")
        self.thread.start()

    def heartbeat(self):
        while not self.quit.wait(30):
            self.emit("处理中")

    def emit(self, message, phase=None):
        with self.lock:
            if phase:
                self.phase = phase
            done = self.reused + self.good + self.failed + self.held
            completed = self.good + self.failed
            now = time.monotonic()
            elapsed = now - self.started
            left = max(0, self.total - done)
            eta = (
                (now - self.start_samples) * left / completed
                if completed and self.start_samples is not None
                else None
            )
            if left == 0 and self.total:
                eta = 0
            stamp = datetime.now().astimezone()
            line = (
                f"{stamp:%Y-%m-%d %H:%M:%S} | {self.phase} | {message} | {done}/{self.total} "
                f"({done/max(1,self.total):.2%}) | 复用 {self.reused} | 保留失败 {self.held} | 本次成功 {self.good} 失败 {self.failed} "
                f"| 已用 {clock(elapsed)} | 预计剩余 {clock(eta) if eta is not None else '估算中'}"
            )
            print(line, flush=True)
            with self.path.open("a", encoding="utf8") as f:
                print(line, file=f, flush=True)
            log.write(
                self.root / "progress.json",
                dict(
                    run_id=self.root.name,
                    phase=self.phase,
                    updated_at=stamp.isoformat(),
                    processed=done,
                    total=self.total,
                    remaining=left,
                    resumed=self.reused,
                    retained_failures=self.held,
                    successful=self.good,
                    failed=self.failed,
                    elapsed_s=round(elapsed, 3),
                    eta_s=None if eta is None else round(eta),
                ),
            )

    def begin(self, phase, total, reused, held):
        with self.lock:
            self.total, self.reused, self.held = total, reused, held
            self.start_samples = time.monotonic()
            self.emit("开始逐条处理", phase)

    def record(self, item, record, duration=None):
        is_qa = "query_id" in record
        bad = record["status"] in ("FAILED", "NO_RECEIPT") if is_qa else record["failed"]
        error = record.get("error") if is_qa else record["result"].get("error")
        refs = record["calls"] if not is_qa else log.read(self.root / record["ledger_ref"])["calls"]
        ids = [r["request_id"] for r in refs] if is_qa else list(refs)
        details = []
        for rid in ids:
            row = log.read(self.root / "ledger" / "requests" / (rid + ".json"))
            details.append(
                dict(
                    request_id=rid,
                    attempt_id=row.get("attempt_id"),
                    stage=row["stage"],
                    attempts=row.get("attempt", 1),
                    http_status=row.get("http_status"),
                    reason=row.get("reason"),
                    status=row["status"],
                    source_run=row.get("run_id"),
                )
            )
        attempts = sum(c["attempts"] for c in details if c["source_run"] == self.root.name)
        if bad:
            error = error or "failed"
            if not is_qa:
                a = record["attempts"][-1]
                error = f"{error} {a.get('http_status') or ''} {a.get('reason') or ''}".strip()
        index = item.rsplit(":", 1)[-1] if is_qa else item
        ref = record["ledger_ref"] if is_qa else f"ledger/build/{log.digest(item)}.json"
        entry = dict(
            item=item,
            source=ref,
            elapsed_s=duration,
            reused=duration is None and not bad,
            status=record["status"] if is_qa else ("FAILED" if bad else "OK"),
            attempts=attempts,
            requests=details,
            error=error,
            answer=record.get("answer"),
            trace_ref=record.get("trace_ref"),
        )
        self.items[item] = entry
        log.write(self.root / "records" / f"{self.root.name}_record_{index}.json", entry)
        if duration is not None:
            with self.lock:
                self.good += int(not bad)
                self.failed += int(bad)
                status = f"失败 {error}" if bad else "成功"
                for c in details:
                    if c["status"] != "OK":
                        status += f" [{c['stage']} 尝试 {c['attempts']} 次]"
                self.emit(f"样本 {item} {status}，单条耗时 {duration:.2f} 秒，API 尝试 {attempts} 次")

    def summarize(self, run):
        samples = log.read(named(self.root, "samples.json"))
        ids = [s.get("query_id", s.get("chunk_id")) for s in samples]
        ordered = [self.items[k] for k in ids if k in self.items]
        failures = [v for v in ordered if v["status"] in ("FAILED", "NO_RECEIPT")]
        valid = [v for v in ordered if v["status"] in ("OK", "ABSTAIN")]
        log.write(named(self.root, "failures.json"), failures)
        log.write(named(self.root, "predictions.json"), valid)
        self.metrics = dict(
            total=len(ids),
            processed=len(ordered),
            pending=len(ids) - len(ordered),
            valid=len(valid),
            failed=len(failures),
            abstained=sum(v["status"] == "ABSTAIN" for v in valid),
            reused=self.reused,
            retained_failures=self.held,
            this_run_success=self.good,
            this_run_failed=self.failed,
            accuracy=None,
            macro_f1=None,
            by_hop=None,
            scoring="No labels or hop annotations supplied. Central evaluation only.",
            stage=run["stage"],
            retry_profile=run["settings"]["retry_profile"],
        )
        log.write(named(self.root, "metrics.json"), self.metrics)

    def finish(self, phase):
        self.quit.set()
        self.thread.join()
        duration = time.monotonic() - self.started
        self.metrics.update(
            phase=phase,
            run_id=self.root.name,
            elapsed_s=round(duration, 3),
            ended_at=datetime.now().astimezone().isoformat(),
        )
        log.write(named(self.root, "metrics.json"), self.metrics)
        self.emit(f"结束 {phase} | 总耗时 {clock(duration)} ({duration:.2f} 秒)", phase)
        return duration
