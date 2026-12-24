"""Crash-safe per-call receipts. No request headers on disk."""
from collections import Counter
from contextlib import contextmanager
from contextvars import ContextVar
import hashlib
import json
import math
import os
from pathlib import Path
import statistics
import time
import uuid
from filelock import FileLock

ROOT = Path(__file__).resolve().parent
RUN = ROOT / "results" / "ComplexTR329"
PROBE = ROOT / "results" / "api_probe"
CURRENT = ContextVar("item", default=None)


def encode(obj):
    return json.dumps(obj, ensure_ascii=False, sort_keys=True, allow_nan=False)


def digest(value):
    return hashlib.sha256(encode(value).encode()).hexdigest()


def checksum(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def write(path, value, *, lines=False, text=False):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix("." + uuid.uuid4().hex + ".tmp")
    with tmp.open("w", encoding="utf-8", newline="\n") as out:
        if lines:
            for row in value:
                out.write(encode(row) + "\n")
        elif text:
            out.write(value)
        else:
            json.dump(value, out, indent=2, ensure_ascii=False, allow_nan=False)
            out.write("\n")
        out.flush()
        os.fsync(out.fileno())
    tmp.replace(path)


@contextmanager
def scope(folder, item, dependency):
    data = dict(folder=folder, item=item, dependency=dependency, calls={}, local_fallbacks=[])
    token = CURRENT.set(data)
    try:
        yield data
    finally:
        CURRENT.reset(token)


def note_fallback(stage):
    active = CURRENT.get()
    if active:
        active["local_fallbacks"].append(stage)


@contextmanager
def checkpoint(stage, body, counts, branch=None):
    active = CURRENT.get()
    if not active:
        yield {}, None
        return
    # An explicitly authorized construction exception uses the online wire format.
    if stage == "answer" and active.get("construction_refusal"):
        stage = "build"
        counts = dict(counts, construction_refusal=active["construction_refusal"], mixed_build=True)
    rid = digest([active["item"], stage, branch])
    key = digest([active["dependency"], body])
    path = active["folder"] / "requests" / (rid + ".json")
    path.parent.mkdir(parents=True, exist_ok=True)
    active["calls"][rid] = stage
    with FileLock(str(path) + ".lock", timeout=0):
        if path.exists():
            saved = read(path)
            if saved["fingerprint"] != key:
                raise RuntimeError(f"{stage}: changed request or dependencies, no replay")
            if saved["status"] != "OK":
                raise RuntimeError(f"{stage}: recorded {saved['status']}, no retry")
            yield saved, None
            return
        row = dict(
            request_id=rid,
            item=active["item"],
            branch=branch,
            stage=stage,
            fingerprint=key,
            request=body,
            queued_at=time.time(),
            status="NOT_SENT",
            **counts,
        )
        yield row, path


def finish(row, path, status, **fields):
    row.update(status=status, **fields)
    if path:
        write(path, row)


def tokens(receipt):
    usage = receipt.get("usage") or {}
    if not isinstance(usage, dict):
        usage = {}
    details = usage.get("completion_tokens_details") or usage.get("output_tokens_details") or {}
    inputs = usage.get("prompt_tokens_details") or usage.get("input_tokens_details") or {}
    return dict(
        input=usage.get("prompt_tokens", usage.get("input_tokens")),
        output=usage.get("completion_tokens", usage.get("output_tokens")),
        reasoning=details.get("reasoning_tokens", usage.get("reasoning_tokens"))
        if isinstance(details, dict)
        else None,
        cached=inputs.get("cached_tokens") if isinstance(inputs, dict) else None,
    )


def charge(receipt, counts, model, prices):
    for obj in (receipt.get("usage"), receipt):
        if isinstance(obj, dict) and isinstance(obj.get("cost"), (int, float)) and obj.get("currency"):
            return dict(source="provider", amount=obj["cost"], currency=obj["currency"])
    rate = prices.get(model)
    if rate and counts["input"] is not None and counts["output"] is not None:
        cached = counts["cached"]
        if cached is not None or "cached" not in rate:
            cached = cached or 0
            amount = (
                (counts["input"] - cached) * rate["input"]
                + cached * rate.get("cached", rate["input"])
                + counts["output"] * rate["output"]
            ) / 1_000_000
            return dict(source="estimate", amount=amount, currency=rate["currency"])
    return dict(source="NA", amount=None, currency=None)


def ledger(folder, prices):
    for path in sorted((folder / "requests").glob("*.json")):
        r = read(path)
        raw = r.pop("receipt", None)
        raw = raw if isinstance(raw, dict) else {}
        req = r.pop("request")
        r["record"] = path.relative_to(folder).as_posix()
        r["model"] = req["model"]
        r["returned_model"] = raw.get("model")
        r["provider_id"] = raw.get("id")
        r["tokens"] = tokens(raw)
        r["cost"] = charge(raw, r["tokens"], r["model"], prices)
        if "ended_at" in r and "started_at" in r:
            r["latency_s"] = r["ended_at"] - r["started_at"]
        if "started_at" in r:
            r["queue_s"] = r["started_at"] - r["queued_at"]
        yield r


def distribution(values):
    values = sorted(values)
    if not values:
        return None
    return dict(
        n=len(values),
        mean=statistics.mean(values),
        p50=statistics.median(values),
        p95=values[math.ceil(0.95 * len(values)) - 1],
    )


def summary(rows):
    sent = [r for r in rows if "started_at" in r]
    events, amounts = [], {}
    for r in sent:
        if "ended_at" in r:
            events.extend([(r["started_at"], 1), (r["ended_at"], -1)])
        cost = r["cost"]
        if cost["amount"] is not None:
            key = cost["source"] + "_" + cost["currency"]
            amounts[key] = amounts.get(key, 0) + cost["amount"]
    active = peak = 0
    for _, change in sorted(events):
        active += change
        peak = max(peak, active)
    usage = {}
    for name in ("input", "output", "reasoning", "cached"):
        values = [r["tokens"][name] for r in sent if r["tokens"][name] is not None]
        usage[name] = dict(known_sum=sum(values) if values else None, unknown=len(sent) - len(values))
    return dict(
        requests=len(sent),
        statuses=Counter(r["status"] for r in rows),
        http=Counter(str(r.get("http_status", "NO_RECEIPT")) for r in sent),
        models=Counter(r["model"] for r in sent),
        tokens=usage,
        http_success=sum(200 <= r.get("http_status", 0) < 300 for r in sent),
        timeouts=sum("Timeout" in r.get("reason", "") for r in sent),
        no_receipt=sum("http_status" not in r for r in sent),
        finish_reasons=Counter(r.get("finish_reason") or "NA" for r in sent),
        status_percent={k: v * 100 / len(rows) for k, v in Counter(r["status"] for r in rows).items()},
        latency_s=distribution(r["latency_s"] for r in sent if "latency_s" in r),
        queue_s=distribution(r["queue_s"] for r in sent),
        peak_observed=peak,
        request_span_s=max(t for t, _ in events) - min(t for t, _ in events) if events else None,
        known_amounts=amounts or None,
        unknown_costs=sum(r["cost"]["amount"] is None for r in sent),
    )


def export(folder, prices=None):
    rows = sorted(ledger(folder, prices or {}), key=lambda r: r["queued_at"])
    write(folder / "request_ledger.jsonl", rows, lines=True)
    failures = [r for r in rows if r["status"] != "OK"]
    for part in ("build", "online"):
        for p in sorted((folder / part).glob("*.json")):
            saved = read(p)
            if saved["failed"]:
                failures.append(
                    dict(
                        item=saved["item"],
                        stage=part,
                        record=p.relative_to(folder).as_posix(),
                        status="ITEM_FAILED",
                        calls=saved["calls"],
                    )
                )
    write(folder / "failures.jsonl", failures, lines=True)
    stages = {
        s: summary([r for r in rows if r["stage"] == s]) for s in sorted(set(r["stage"] for r in rows))
    }
    report = dict(
        total=summary(rows),
        stages=stages,
        rates_per_million=prices or {},
        notes="Reasoning is part of output. Unknown costs are not zero. Peak uses timed intervals only.",
    )
    write(folder / "provider_usage_and_latency.json", report)
    write(folder / "construction_cost.json", stages.get("build", summary([])))
    return report


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Recompute local usage and cost reports. No network.")
    parser.add_argument("--probe", action="store_true")
    parser.add_argument("--prices", type=Path, help="Model rates per million tokens, in JSON")
    args = parser.parse_args()
    target = PROBE if args.probe else RUN
    if not (target / "requests").exists():
        parser.error("No request records yet.")
    prices = read(args.prices) if args.prices else {}
    for name, rate in prices.items():
        if not isinstance(rate.get("currency"), str) or not rate["currency"]:
            parser.error("Missing currency")
        for field in ("input", "output", "cached"):
            if field == "cached" and field not in rate:
                continue
            value = rate.get(field)
            if type(value) not in (float, int) or not math.isfinite(value) or value < 0:
                parser.error("Expected a nonnegative price per million tokens")
    with FileLock(target / "batch.lock", timeout=0):
        print(encode(export(target, prices)["total"]))
