"""UTF-8 progress, timing, and run-directory helpers for graph construction."""

from __future__ import annotations

import json
import sys
import time
from datetime import datetime
from pathlib import Path
from threading import Lock
from typing import Any


def _duration(seconds: float) -> str:
    seconds = max(0, int(seconds))
    hours, remainder = divmod(seconds, 3600)
    minutes, secs = divmod(remainder, 60)
    return f"{hours:02d}:{minutes:02d}:{secs:02d}"


def create_run_directory(runs_root: Path, method: str, dataset: str, scope: str = "full") -> tuple[Path, str, str]:
    runs_root.mkdir(parents=True, exist_ok=True)
    started_at = datetime.now()
    base = f"{method}_{dataset}_{scope}_{started_at:%Y%m%d_%H%M%S}"
    name, suffix = base, 0
    while (runs_root / name).exists():
        suffix += 1
        name = f"{base}_{suffix:02d}"
    run_dir = runs_root / name
    run_dir.mkdir()
    return run_dir, name, started_at.isoformat(timespec="seconds")


class JobProgress:
    def __init__(self, run_dir: Path, stem: str, total: int, started_monotonic: float | None = None):
        self.run_dir = run_dir
        self.stem = stem
        self.total = total
        self.started = started_monotonic if started_monotonic is not None else time.monotonic()
        self.processed = 0
        self.reused = 0
        self.current_success = 0
        self.failures = 0
        self.durations: list[float] = []
        self.lock = Lock()
        self.path = run_dir / f"{stem}_progress.log"
        if hasattr(sys.stdout, "reconfigure"):
            sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    def log(self, message: str) -> None:
        line = f"{datetime.now():%Y-%m-%d %H:%M:%S} | {message}"
        with self.lock:
            print(line, flush=True)
            with self.path.open("a", encoding="utf-8", newline="\n") as stream:
                stream.write(line + "\n")
                stream.flush()

    def _progress_line(self, stage: str, sample: str | None = None,
                       sample_status: str | None = None,
                       sample_seconds: float | None = None) -> str:
        elapsed = time.monotonic() - self.started
        percent = self.processed / self.total * 100 if self.total else 100.0
        remaining = max(0, self.total - self.processed)
        average = sum(self.durations) / len(self.durations) if self.durations else None
        eta = _duration(average * remaining) if average is not None else "估算中"
        details = stage
        if sample is not None:
            details += f" | 样本 {sample} {sample_status}"
            if sample_seconds is not None:
                details += f"，单条耗时 {sample_seconds:.2f} 秒"
        details += (
            f" | {self.processed}/{self.total} ({percent:.2f}%)"
            f" | 复用 {self.reused} | 本次成功 {self.current_success} 失败 {self.failures}"
            f" | 已用 {_duration(elapsed)} | 预计剩余 {eta}"
        )
        return details

    def set_stage(self, stage: str) -> None:
        self.log(self._progress_line(stage))

    def sample_complete(self, *, sample_id: str, status: str,
                        elapsed_seconds: float, reused: bool = False,
                        error: str | None = None, heartbeat: bool = False) -> None:
        if heartbeat:
            self.log(self._progress_line("等待当前阶段完成"))
            return
        self.processed += 1
        if reused:
            self.reused += 1
        else:
            self.durations.append(max(elapsed_seconds, 0.001))
            if status == "success":
                self.current_success += 1
            else:
                self.failures += 1
        details = self._progress_line(
            "逐题检索与生成" if "_qa_" in self.stem else "逐窗口事件抽取",
            sample=sample_id,
            sample_status="复用成功" if reused else status,
            sample_seconds=elapsed_seconds,
        )
        if error:
            details += f" | 原因 {error[:240]}"
        self.log(details)

    def finish(self, status: str, extra: dict[str, Any] | None = None) -> dict[str, Any]:
        elapsed = time.monotonic() - self.started
        result = {
            "finished_at_local": datetime.now().astimezone().isoformat(timespec="seconds"),
            "status": status,
            "elapsed_hms": _duration(elapsed),
            "elapsed_seconds": round(elapsed, 3),
            "processed": self.processed,
            "total": self.total,
            "reused": self.reused,
            "current_success": self.current_success,
            "failures": self.failures,
        }
        if extra:
            result.update(extra)
        self.log(self._progress_line(f"作业结束，状态 {status}，总耗时 {result['elapsed_hms']}（{elapsed:.2f} 秒）"))
        return result


def write_json(path: Path, value: Any) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)
