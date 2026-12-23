"""Timestamped run artifacts. Extraction and community requests have separate counters."""
from datetime import datetime
import json
import threading
import time

from temporal583.materials import save


def hms(seconds):
    h, rem = divmod(int(seconds), 3600)
    return f"{h:02d}:{rem//60:02d}:{rem%60:02d}"


class Progress:
    def __init__(self, root, run, config, chunks):
        self.start = time.monotonic()
        self.start_local = datetime.now()
        self.run = run
        self.lock = threading.RLock()
        self.stop = threading.Event()
        self.phase = "初始化"
        self.phase_start = self.start
        self.windows, self.reports, self.errors = {}, {}, []
        self.total, self.report_total = len(chunks), 0
        stem = "TG-RAG_ComplexTR329_full_" + self.start_local.strftime("%Y%m%d_%H%M%S")
        root.mkdir(exist_ok=True, parents=True)
        for i in range(10000):
            self.stem = stem if not i else f"{stem}_{i:02d}"
            self.path = root / self.stem
            try:
                self.path.mkdir()
                break
            except FileExistsError:
                continue
        else:
            raise FileExistsError(stem)
        (self.path / "records").mkdir()
        save(
            self.file("config.json"),
            dict(config, run_id=run, started_local=self.start_local.isoformat()),
        )
        save(
            self.file("samples.json"),
            [
                {k: c[k] for k in ("chunk_id", "document_id", "source_window", "start", "end")}
                for c in chunks.values()
            ],
        )
        self.log(f"启动 {self.path}")
        self.thread = threading.Thread(target=self.heartbeat, daemon=True)
        self.thread.start()

    def file(self, suffix):
        return self.path / f"{self.stem}_{suffix}"

    def heartbeat(self):
        while not self.stop.wait(30):
            self.log("运行中")

    def stage(self, label):
        with self.lock:
            self.phase = label
            self.phase_start = time.monotonic()
            self.log("阶段开始")

    def log(self, message):
        with self.lock:
            now = time.monotonic()
            if self.phase == "社区摘要请求":
                items, total, unit = self.reports, self.report_total, "社区"
            else:
                items, total, unit = self.windows, self.total, "窗口"
            n = len(items)
            reused = sum(x == "REUSED" for x in items.values())
            ok = sum(x == "SUCCESS" for x in items.values())
            eta = "估算中"
            if n and self.phase in ("实体关系抽取", "社区摘要请求"):
                eta = hms((now - self.phase_start) * max(0, total - n) / n)
            elif self.phase == "结束":
                eta = "00:00:00"
            line = (
                f"{datetime.now():%Y-%m-%d %H:%M:%S} | {self.phase} | {message} | "
                f"{unit} {n}/{total} ({n*100/max(1,total):.2f}%) | 复用 {reused} "
                f"本次成功 {ok} 失败 {n-reused-ok} | 已用 {hms(now-self.start)} "
                f"| 本阶段预计剩余 {eta}"
            )
            print(line, flush=True)
            with self.file("progress.log").open("a", encoding="utf-8") as stream:
                stream.write(line + "\n")

    def record(self, key, *, success, elapsed, reused=False, detail=None, community=False):
        with self.lock:
            items = self.reports if community else self.windows
            if key in items:
                return
            state = "FAILED" if not success else "REUSED" if reused else "SUCCESS"
            items[key] = state
            row = dict(
                sample_id=key,
                status=state,
                detail=detail,
                elapsed_seconds=elapsed,
                phase=self.phase,
                completed_local=datetime.now().isoformat(),
            )
            if not success:
                self.errors.append(row)
            # Graph labels can contain punctuation invalid in Windows file names.
            token = f"community_{len(items):05d}" if community else key
            save(self.path / "records" / f"{self.stem}_record_{token}.json", row)
            self.log(f"{key} {state} | 单条耗时 {elapsed:.2f} 秒")

    def finish(self, status, details):
        self.stop.set()
        self.thread.join()
        save(self.file("failures.json"), self.errors)
        elapsed = time.monotonic() - self.start
        save(
            self.file("metrics.json"),
            dict(
                method="TG-RAG",
                dataset="ComplexTR329",
                scope="full",
                run_id=self.run,
                status=status,
                started_local=self.start_local.isoformat(),
                ended_local=datetime.now().isoformat(),
                elapsed_seconds=elapsed,
                elapsed_hms=hms(elapsed),
                processed=len(self.windows),
                total=self.total,
                item_states=self.windows,
                community_requests=self.reports,
                expected_communities=self.report_total,
                details=details,
            ),
        )
        self.phase = "结束"
        self.log(f"{status} | 总耗时 {elapsed:.2f} 秒 | 社区请求 {len(self.reports)}/{self.report_total}")
