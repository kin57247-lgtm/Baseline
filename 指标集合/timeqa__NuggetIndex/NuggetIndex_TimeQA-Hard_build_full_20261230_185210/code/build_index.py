"""Offline-only by default. Serialized native ingestion, one request per window."""
import argparse
import asyncio
import gc
from collections import Counter
from contextlib import closing
from dataclasses import asdict
from datetime import UTC, datetime
import hashlib
from importlib import metadata
import json
import os
from pathlib import Path
import re
import shutil
import sqlite3
import subprocess
import sys
import threading
import time
from urllib.parse import urlsplit
import warnings

import httpx
from pydantic import ValidationError
import nuggetindex
from nuggetindex.extractors.llm import LLMExtractor, LLMConfig, ExtractionPayload, _PROMPT_PATH
from nuggetindex.pipeline import temporal
from nuggetindex.pipeline.constructor import Document, DocumentConstructor
from nuggetindex.pipeline.conflict import ConflictDetector
from nuggetindex.pipeline.dedup import Deduplicator
from nuggetindex.core.models import ValidityInterval
from nuggetindex.store.base import NuggetStore

ROOT = Path(__file__).resolve().parents[1]
ENV_FILE = ROOT.parent / ".env"
PACK = ROOT.parent / "baseline_handoff_3057212701c8"
OUT = ROOT / "results"
LABEL = {"temporal305": "Temporal583", "complextr112": "ComplexTR329", "ect384": "ECT-QA-Local-base"}
OPEN = datetime.min.replace(tzinfo=UTC)
ENDPOINTS = {"build": "https://open.bigmodel.cn/api/coding/paas/v4/chat/completions",
             "online": "https://sub2.de5.net/v1/chat/completions"}
MAX_RETRIES = 10
TIMEQA = "timeqa3159"
LABEL[TIMEQA] = "TimeQA-Hard"


def package(ds):
    if ds != TIMEQA:
        return PACK
    folder = ROOT.parent / "20261229说要加的实验" / "TimeQA_Hard_DyG" / "TimeQA_Hard_DyG"
    require(sha((folder/"manifest.json").read_bytes()) ==
            "c9be65d4c37620df35c1b325e45e6e3c2ca69f6914e1c27176bfe97104c07bf4", "TimeQA manifest 不匹配")
    return folder


def timeqa_key(role):
    return api_key(role, ENDPOINTS[role], file_only=True)


def sha(data):
    return hashlib.sha256(data if isinstance(data, bytes) else data.encode()).hexdigest()


def encode(obj):
    return json.dumps(obj, ensure_ascii=False, sort_keys=True, allow_nan=False)


def save(path, data):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(data if isinstance(data, str) else encode(data), encoding="utf8")
    tmp.replace(path)


def now():
    return datetime.now().astimezone().isoformat(timespec="seconds")


def require(ok, why):
    if not ok:
        raise ValueError(why)


def inputs(ds):
    pack = package(ds)
    manifest = json.loads((pack / "manifest.json").read_bytes())
    hashes = {}

    def checked(name):
        data = (pack / name).read_bytes()
        hashes[name] = sha(data)
        require(hashes[name] == manifest[name], name + " 校验失败")
        return data

    cfg = json.loads(checked("config.json"))
    spec = cfg["methods"]["NuggetIndex"]
    task, = [t for t in cfg["tasks"] if t["dataset"] == ds and t["method"] == "NuggetIndex"]
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    require(commit == spec["commit"] and metadata.version("nuggetindex") == "0.3.2", "版本不符")
    require(Path(nuggetindex.__file__).resolve().is_relative_to(ROOT / "src"), "未加载本地源码")
    require(not subprocess.check_output(["git", "status", "--porcelain", "--", "src"], cwd=ROOT),
            "原生 src 有改动，需核对版本")
    roles = cfg["common"]["model_roles"]
    if ds == TIMEQA:
        require(roles["build"]["model"] == "glm-5.3-flash" and roles["build"]["temperature"] == 0
                and roles["online"]["model"] == "gpt-6.1-terra"
                and all(roles[r]["reasoning_effort"] == "low" for r in ENDPOINTS), "TimeQA 模型配置不匹配")
    for role, url in ENDPOINTS.items():
        require(roles[role]["chat_completions_url"] == url, "模型地址不匹配")
    docs, wins = [[json.loads(line) for line in checked(f"data/{ds}/{f}.jsonl").splitlines()]
                  for f in ("documents", "windows")]
    sizes = cfg["datasets"][ds]
    lookup = {d["document_id"]: d for d in docs}
    require(len(lookup) == len(docs) == sizes["documents"] and
            len({w["chunk_id"] for w in wins}) == len(wins) == sizes["windows"], "数量或 ID 异常")
    for d in docs:
        require(sha(d["text"]) == d["text_sha256"], d["document_id"])
    for w in wins:
        d = lookup[w["document_id"]]
        a, b = w["start"], w["end"]
        require(0 <= a < b <= len(d["text"]) and d["text"][a:b] == w["text"], w["chunk_id"])
        m = d.get("metadata", {})
        date, basis = None, "unknown"
        if ds == "temporal305":
            date, basis = m["published_at"], "published_at"
            require(datetime.fromisoformat(date).tzinfo is not None, "缺时区")
        elif ds == "ect384":
            match = re.search(r"/(\d{4})/(\d\d)/(\d\d)/", urlsplit(m["url"]).path)
            date = "-".join(match.groups()) if match else None
            require(date == m.get("url_date") and date, "URL 日期不匹配")
            datetime.fromisoformat(date)
            basis = "url_date_proxy_only"
        w.update(source_id=w["chunk_id"], source_date=date, date_basis=basis,
                 metadata=m, title=d.get("title"), document_version=d["text_sha256"],
                 source_sha256=sha(w["text"]))
    return wins, dict(task_id=task["task_id"], dataset=ds, input_hashes=hashes,
                      manifest_sha256=sha((pack / "manifest.json").read_bytes()),
                      method=spec, roles={r: roles[r] for r in ENDPOINTS}, protocol=cfg["protocol"])


def hms(seconds):
    h, rem = divmod(int(seconds), 3600)
    return f"{h:02d}:{rem//60:02d}:{rem%60:02d}"


class Progress:
    def __init__(self, log, start, total):
        self.log, self.start, self.total = log, start, total
        self.reuse = self.ok = self.fail = self.seconds = 0
        self.stage = "初始化"
        self.stop = threading.Event()
        self.lock = threading.Lock()

    def emit(self, msg):
        with self.lock:
            n = self.ok + self.fail
            done = n + self.reuse
            eta = hms(self.seconds / n * (self.total-done)) if n else "估算中"
            if done == self.total:
                eta = "00:00:00"
            line = (f"{now()} | {self.stage} | {msg} | {done}/{self.total} ({100*done/self.total:.2f}%) "
                    f"| 复用 {self.reuse} | 本次成功 {self.ok} 失败 {self.fail} "
                    f"| 已用 {hms(time.monotonic()-self.start)} | 预计剩余 {eta}")
            with self.log.open("a", encoding="utf8") as f:
                print(line, file=f)
            print(line, flush=True)

    def heartbeat(self):
        while not self.stop.wait(30):
            self.emit("处理中")


def request(role, options, messages):
    body = {k: options[k] for k in ("model", "reasoning_effort", "n", "stream")}
    if role == "build":
        if "temperature" in options:
            body["temperature"] = options["temperature"]
        body.update(thinking=options["thinking"], max_tokens=options["physical_output_limit"])
    else:
        body["max_completion_tokens"] = options["max_completion_tokens_by_role"]["final_answer_or_global_reduce"]
    # Preserve the extractor's schema while bypassing SDK retries.
    tool = dict(name="ExtractionPayload", parameters=ExtractionPayload.model_json_schema(),
                description=ExtractionPayload.__doc__)
    body.update(messages=messages, tools=[dict(type="function", function=tool)])
    return dict(url=options["chat_completions_url"], body=body)


def decode(entry, skipped=None):
    data = json.loads(entry["receipt"])
    choice, = data["choices"]
    msg = choice["message"]
    require(choice["finish_reason"] in ("stop", "tool_calls") and not msg.get("refusal"), "非完整回复")
    if msg.get("tool_calls"):
        call, = msg["tool_calls"]
        require(call["function"]["name"] == "ExtractionPayload", "工具名错误")
        raw = call["function"]["arguments"]
    else:
        raw = msg["content"]
    if skipped is None:
        return ExtractionPayload.model_validate_json(raw)
    facts = json.loads(raw)["facts"]
    require(isinstance(facts, list), "facts 必须为数组")
    valid = []
    for index, item in enumerate(facts, 1):
        try:
            fact, = ExtractionPayload.model_validate({"facts": [item]}).facts
            empty = [key for key in ("subject", "predicate", "object", "evidence_span")
                     if not getattr(fact, key).strip()]
            if not empty:
                valid.append(fact)
                continue
            reason = "blank: " + ", ".join(empty)
        except ValidationError as exc:
            reason = str(exc)
        skipped.append(dict(fact_index=index, fact=item, reason=reason))
    return ExtractionPayload(facts=valid)


def glm_refusal(row):
    if row.get("role") != "build" or row.get("http_status") != 400:
        return False
    try:
        error = json.loads(row["receipt"])["error"]
        return str(error["code"]) == "1301"
    except (KeyError, ValueError, TypeError):
        return False


def receive(req, key, path, chunk, role, client, *, filter_facts=False, prior_id=None, number=1):
    digest = sha(encode(req))
    entry = dict(request=req, request_hash=digest, source_id=chunk, role=role,
                 started=now(), status="PENDING", usage=None, request_id=None, http_status=None)
    entry.update(attempt_id=path.stem, previous_attempt_id=prior_id, attempt=number)
    save(path, entry)
    t = time.monotonic()
    try:
        response = client.post(req["url"], content=encode(req["body"]).encode(),
                               headers={"Authorization": "Bearer " + key, "Content-Type": "application/json"})
        entry.update(http_status=response.status_code, receipt=response.text.replace(key, "[REDACTED]"),
                     request_id=response.headers.get("x-request-id"), status="HTTP_ERROR")
        if response.status_code == 429:
            entry["status"] = "RATE_LIMIT"
        elif response.is_success:
            entry["status"] = "INVALID_RECEIPT"
        try:
            data = json.loads(entry["receipt"])
            entry.update(usage=data.get("usage"), response_id=data.get("id"), response_model=data.get("model"))
            choice = (data.get("choices") or [{}])[0]
            if ((filter_facts and glm_refusal(entry))
                    or choice.get("finish_reason") == "content_filter"
                    or (choice.get("message") or {}).get("refusal")):
                entry["status"] = "REFUSED"
            elif response.is_success:
                decode(entry, [] if filter_facts else None)
                entry["status"] = "OK"
        except (ValueError, KeyError, TypeError, AttributeError, IndexError):
            pass
    except httpx.RequestError as exc:
        entry.update(status="NO_RECEIPT" if isinstance(exc, (httpx.ReadTimeout, httpx.ReadError))
                     else "TRANSPORT_ERROR", error=type(exc).__name__)
    finally:
        entry.update(ended=now(), latency_ms=round((time.monotonic()-t)*1000))
        save(path, entry)
    return entry


class TracedDedup(Deduplicator):
    async def afind_duplicate(self, candidate, existing):
        duplicate = await super().afind_duplicate(candidate, existing)
        if duplicate is not None:
            self.events.append(dict(candidate=candidate.model_dump(mode="json"),
                                    duplicate_of=duplicate.id))
        return duplicate


class TracedConflict(ConflictDetector):
    async def aresolve(self, incoming, existing):
        result = await super().aresolve(incoming, existing)
        if result.updated_existing or incoming.epistemic != result.incoming.epistemic:
            self.events.append(dict(incoming=result.incoming.model_dump(mode="json"),
                                    changed=[n.model_dump(mode="json") for n in result.updated_existing]))
        return result


class Replay:
    async def achat_structured(self, messages, response_model):
        require(messages == self.messages and response_model is ExtractionPayload, "提示或结构不匹配")
        return self.payload


class Extractor(LLMExtractor):
    async def aextract(self, text, *, context="", source_id=None):
        results = await super().aextract(text, context=context, source_id=source_id)
        # 0.3.2 sets a wall-clock prior even for facts with no date. Discard it
        # before the native constructor runs temporal inference and re-hashes IDs.
        return [r.model_copy(update={"nugget": r.nugget.model_copy(
            update={"validity": ValidityInterval.unknown()})}) for r in results]


def locate(w, span):
    pos = w["text"].find(span)
    exact = bool(span) and pos >= 0 and w["text"].find(span, pos+1) < 0
    a = w["start"] + pos if exact else w["start"]
    return dict(document_id=w["document_id"], chunk_id=w["chunk_id"],
                start=a, end=a+len(span) if exact else w["end"],
                source_sha256=sha(span) if exact else w["source_sha256"],
                mapping="unique_span" if exact else "parent_window_only")


def export(db, dest, sources):
    counts = Counter()
    with closing(sqlite3.connect(db)) as conn, dest.open("w", encoding="utf8") as f:
        require(conn.execute("PRAGMA quick_check").fetchone() == ("ok",), "索引校验失败")
        for (data,) in conn.execute("SELECT data FROM nuggets ORDER BY rowid"):
            n = json.loads(data)
            counts[n["epistemic"]["status"]] += 1
            v = n["validity"]
            n["open_start"] = v["start"].startswith("0001-01-01")
            n["time_basis"] = "native_evidence" if v["validity_known"] else "unknown"
            n["sources"] = [locate(sources[p["source_id"]], p["evidence_span"])
                            for p in n["provenance"]]
            print(encode(n), file=f)
    return dict(counts)


def history(root):
    cache = {}
    for file in sorted(root.glob("*/ledger/*.json")):
        if root.name == "timeqa__NuggetIndex" and "_build_full_" not in file.parent.parent.name:
            continue
        try:
            row = json.loads(file.read_bytes())
            h = row["request_hash"][:24]
            cache.setdefault(h, []).append(file)
        except (OSError, ValueError, KeyError, TypeError):
            if root.name == "timeqa__NuggetIndex":
                raise
            continue
    return cache


def api_key(role, endpoint, *, file_only=False):
    """Resolve only the requested credential, after checking the response cache."""
    prefix = "GRAPH_BUILD" if role == "build" else "ANSWER"
    name, url_name = prefix + "_API_KEY", prefix + "_API_URL"
    values = {}
    key = "" if file_only else os.getenv(name, "").strip()
    url = "" if file_only else os.getenv(url_name, "").strip()
    if not key and ENV_FILE.is_file():
        for line in ENV_FILE.read_text(encoding="utf-8-sig").splitlines():
            field, sep, value = line.strip().removeprefix("export ").partition("=")
            field = field.strip()
            if not sep or field not in (name, url_name):
                continue
            value = value.strip()
            if value.startswith(("'", '"')):
                end = value.find(value[0], 1)
                require(end > 0, f".env 中 {field} 引号未闭合")
                value = value[1:end]
            else:
                value = re.split(r"\s+#", value, maxsplit=1)[0]
            values[field] = value.strip()
    key = key or values.get(name)
    source = str(ENV_FILE) if file_only else f"{ENV_FILE} 或环境变量"
    require(key, f"请在 {source} 中配置 {name}")
    url = url or values.get(url_name)
    if url:
        require(url.rstrip("/") in (endpoint, endpoint.removesuffix("/chat/completions")),
                f"{url_name} 与交接配置不一致，已停止发送")
    return key


def lookup(req, cache, ledger, role, chunk, args, client, report):
    filter_facts = report.get("dataset") in {"complextr112", "ect384", TIMEQA}
    h = sha(encode(req))
    entries = cache.setdefault(h[:24], [])
    if isinstance(entries, Path):
        entries = [entries]
        cache[h[:24]] = entries
    rows = []
    for item in entries:
        row = json.loads(item.read_bytes())
        require(row["request_hash"] == h and row["request"] == req, "历史请求不匹配")
        if report.get("dataset") == TIMEQA and row["source_id"] != chunk:
            continue
        rows.append((row, item))
    for row, previous in reversed(rows):
        if row["status"] == "OK":
            if not filter_facts:
                decode(row)
            return row, previous, True
    row = rows[-1][0] if rows else None
    previous = rows[-1][1] if rows else None

    timed = report.get("dataset") == TIMEQA

    def retryable(item):
        if (report.get("dataset") == "complextr112" and item
                and item["status"] == "INVALID_RECEIPT"):
            return False
        if item is None or item.get("status") in {
                "PENDING", "TRANSPORT_ERROR", "NO_RECEIPT", "RATE_LIMIT", "INVALID_RECEIPT"}:
            return True
        code = item.get("http_status")
        return item.get("status") == "HTTP_ERROR" and (
            (timed and code in (401,403)) or code in (408, 425, 429) or isinstance(code, int) and 500 <= code <= 599)

    if report.get("repair_hash"):
        if role == "build":
            require(row is not None and h == report["repair_hash"] and glm_refusal(row),
                    "缺少已核实的原始回执，禁止重新请求 GLM")
            return row, previous, True
        require(chunk == report["repair_chunk"] and report["attempts"] == 0,
                "仅允许补建指定窗口一次")
    if timed and row and (role == "online" or not report.get("retry_failed") or not retryable(row)):
        return row, previous, True
    if timed and not row and role == "build" and (report.get("retry_failed") or report.get("terra_chunk")):
        raise ValueError(f"{chunk} 未找到匹配账本，补跑不发送新窗口")
    total_attempt_limit = 1 + report.get("max_retries", MAX_RETRIES)
    if timed:
        total_attempt_limit = 1 if role == "online" else len(rows) + total_attempt_limit
    if row and not retryable(row):
        return row, previous, True
    used_attempts = len(rows)
    if used_attempts >= total_attempt_limit:
        return row, previous, True
    key = timeqa_key(role) if timed else api_key(role, req["url"])
    target = previous
    for attempt in range(used_attempts + 1, total_attempt_limit + 1):
        suffix = f"{sha(chunk)[:12]}_" if timed else ""
        target = ledger / f"{ledger.parent.name}_{suffix}{role}_{h[:24]}_attempt_{attempt:02d}.json"
        require(not target.exists(), "同一请求的账本文件已存在")
        prior = row.get("attempt_id") if row else getattr(args, "glm_attempt", None) if role=="online" else None
        row = receive(req, key, target, chunk, role, client, filter_facts=filter_facts,
                      prior_id=prior, number=attempt)
        entries.append(target)
        report["attempts"] += 1
        if attempt > 1:
            report["retry_attempts"] += 1
        for k, v in (row["usage"] or {}).items():
            if isinstance(v, (float, int)):
                report["usage"][k] += v
        if not row["usage"]:
            report["usage_missing"] += 1
        if not retryable(row):
            break
        if attempt < total_attempt_limit:
            delay = 2*(attempt-len(rows)) if timed else min(30, 2 ** min(attempt - 1, 5))
            progress = getattr(args, "_progress", None)
            if progress:
                progress.emit(f"{chunk} {row['status']} HTTP {row.get('http_status')}，"
                              f"{delay} 秒后第 {attempt-len(rows) if timed else attempt}/{total_attempt_limit-1-(len(rows) if timed else 0)} 次重试")
            time.sleep(delay)
    return row, target, False


async def build(wins, report, path, progress, args):
    run = progress.log.parent
    ledger = run / "ledger"
    cache = history(run.parent)
    roles = report["roles"]
    continue_errors = report.get("dataset") in ("ect384", TIMEQA)
    filter_facts = continue_errors or report.get("dataset") == "complextr112"
    replay = Replay()
    extractor = Extractor(LLMConfig(provider="openai_compat", model=roles["build"]["model"]),
                          client=replay)
    db = path("index.sqlite")
    store = NuggetStore(db, extractor=extractor)
    dedup = TracedDedup(encoder=None)
    conflicts = TracedConflict(store.schema, judge=None)
    # Same constructor as NuggetStore.aingest in 0.3.2, with observational hooks.
    store._constructor = DocumentConstructor(extractor=extractor, schema=store.schema,
                                             deduplicator=dedup, conflict_detector=conflicts)
    # No implicit current year/month/day for incomplete expressions.
    original_parse = temporal._parse

    def absolute_date(s):
        if not re.search(r"\b[12]\d{3}\b", s):
            return None
        return original_parse(s)

    temporal._parse = absolute_date
    previous = temporal._DATEPARSER_SETTINGS
    temporal._DATEPARSER_SETTINGS = {**previous, "PREFER_DAY_OF_MONTH": "first",
                                     "PREFER_MONTH_OF_YEAR": "first", "TIMEZONE": "UTC",
                                     "PARSERS": ["absolute-time"]}
    failures = []
    skipped_facts = []
    recoverable = {"REFUSED", "VALIDATION_FAILED"} if filter_facts else {"REFUSED"}
    if continue_errors:
        recoverable.update({"TRANSPORT_ERROR", "NO_RECEIPT", "RATE_LIMIT", "HTTP_ERROR", "PENDING"})
    progress.stage = "按窗口抽取并入库"
    progress.emit("单并发，固定文件顺序")
    try:
        with httpx.Client(timeout=900, follow_redirects=False) as client:
            for i, w in enumerate(wins, 1):
                start = time.monotonic()
                chunk = w["chunk_id"]
                record = dict(index=i, source_id=chunk, ledger=[], status="PENDING")
                progress.emit(f"窗口 {chunk} 开始")
                replay.messages = extractor._build_messages(w["text"], "")
                for role in ("build", "online"):
                    req = request(role, roles[role], replay.messages)
                    row, file, reused = lookup(req, cache, ledger, role, chunk, args, client, report)
                    if reused:
                        # Copy the original immutable attempt; not charged to this run.
                        local = path(f"cached_{i:04d}_{role}.json", "provenance")
                        shutil.copyfile(file, local)
                        progress.emit(f"复用账本 {file.parent.parent.name} {chunk}")
                    else:
                        local = file
                    record["ledger"].append(dict(ref=local.relative_to(run).as_posix(),
                        origin=file.relative_to(run.parent).as_posix(), reused=reused,
                        request_hash=row["request_hash"], status=row["status"]))
                    record["attempts"] = record.get("attempts", 0) + row.get("attempt", 1)
                    record["ledger"][-1]["attempt_id"] = row.get("attempt_id")
                    if role == "online":
                        report["mixed_build"] = True
                    if filter_facts and (
                            row["status"] == "REFUSED" or glm_refusal(row)):
                        if role == "build" and report.get("dataset") == TIMEQA:
                            online_hash = sha(encode(request("online", roles["online"], replay.messages)))
                            cached = any(json.loads(f.read_bytes())["source_id"] == chunk
                                         for f in cache.get(online_hash[:24], []))
                            if cached or chunk in (report.get("terra_chunk") or []):
                                args.glm_attempt = row["attempt_id"]
                                record["original_refusal"] = row["status"]
                                progress.emit(f"{chunk} 使用已核对的 Terra 补建或缓存")
                                continue
                        if role == "build" and row["request_hash"] == report.get("repair_hash"):
                            require(chunk == report["repair_chunk"] and glm_refusal(row),
                                    "原始拒绝与授权不匹配")
                            record["original_refusal"] = "GLM 1301"
                            progress.emit(f"窗口 {chunk} 保留原拒绝，使用 Terra 补建")
                            continue
                        # Keep the original ledger status, including legacy HTTP_ERROR.
                        record.update(http_status=row.get("http_status"),
                                      reason="GLM 1301" if glm_refusal(row) else "provider refusal")
                        row = dict(row, status="REFUSED")
                        progress.emit(f"窗口 {chunk} {record['reason']}，记为失败，跳过且不补发")
                        break
                    if not (role == "build" and row["status"] == "REFUSED"
                            and (row["request_hash"] in args.terra_refusal
                                 or sha(encode(request("online", roles["online"], replay.messages)))[:24] in cache)):
                        break
                record["status"] = row["status"]
                if report.get("dataset") == "ect384" and row.get("http_status") in (401, 403):
                    record.update(status="AUTH_ERROR", reason="鉴权或权限错误")
                if filter_facts and row["status"] in {"OK", "INVALID_RECEIPT"}:
                    skipped = []
                    try:
                        replay.payload = decode(row, skipped)
                    except (ValueError, KeyError, TypeError, IndexError, AttributeError) as exc:
                        record.update(status="VALIDATION_FAILED", reason=str(exc))
                    if skipped:
                        record["skipped_facts"] = skipped
                        skipped_facts.extend(dict(source_id=chunk, request_hash=row["request_hash"], **s)
                                             for s in skipped)
                        progress.emit(f"窗口 {chunk} 跳过 {len(skipped)} 条非法事实，保留 {len(replay.payload.facts)} 条")
                        if not replay.payload.facts:
                            record.update(status="VALIDATION_FAILED", reason="全部事实校验失败")
                elif row["status"] == "OK":
                    replay.payload = decode(row)
                if record["status"] == "OK":
                    dedup.events = record["duplicates"] = []
                    conflicts.events = record["conflicts"] = []
                    record["raw_facts"] = [dict(fact=f.model_dump(), source=locate(w, f.evidence_span))
                                           for f in replay.payload.facts]
                    with warnings.catch_warnings(record=True) as caught:
                        warnings.simplefilter("always")
                        # Source dates are metadata, never default event boundaries.
                        try:
                            result = await store.aingest(Document(source_id=chunk, text=w["text"],
                                                                 source_date=OPEN))
                        except ValidationError as exc:
                            # Never continue on a partially written set of nuggets.
                            if not filter_facts or await store.backend.aget_nuggets_by_source(chunk):
                                raise
                            record.update(status="VALIDATION_FAILED", reason=str(exc))
                    record["warnings"] = [str(item.message) for item in caught]
                if record["status"] == "OK":
                    record["ingest"] = asdict(result)
                    facts = await store.backend.aget_nuggets_by_source(chunk)
                    record["ingested"] = [n.model_dump(mode="json") for n in facts]
                    if reused:
                        progress.reuse += 1
                    else:
                        progress.ok += 1
                else:
                    progress.fail += 1
                    if continue_errors:
                        record["http_status"] = row.get("http_status")
                        record.setdefault("reason", row.get("error") or (f"HTTP {row['http_status']}" if row.get("http_status") else row["status"]))
                    failures.append(record)
                record["elapsed_seconds"] = time.monotonic()-start
                if not reused or record["status"] != "OK":
                    progress.seconds += record["elapsed_seconds"]
                save(path(f"record_{i:04d}.json", "records"), record)
                if continue_errors and record["status"] != "OK":
                    save(path("failures.json"), failures)
                if continue_errors and record.get("skipped_facts"):
                    save(path("skipped_facts.json"), skipped_facts)
                progress.emit(f"窗口 {chunk} {record['status']} 尝试 {record['attempts']} {record.get('reason','')} 单条耗时 {record['elapsed_seconds']:.2f} 秒")
                if record["status"] != "OK" and record["status"] not in recoverable:
                    progress.emit("异常请求已留存，停止新调用，等待核对")
                    break
    finally:
        temporal._parse = original_parse
        temporal._DATEPARSER_SETTINGS = previous
        await store.aclose()
        save(path("failures.json"), failures)
        if filter_facts:
            report["skipped_facts"] = len(skipped_facts)
            save(path("skipped_facts.json"), skipped_facts)
    progress.stage = "导出索引"
    progress.emit("校验 SQLite 和来源")
    report["lifecycle"] = export(db, path("facts.jsonl", "provenance"),
                                  {w["chunk_id"]: w for w in wins})
    if (filter_facts and (failures or skipped_facts)
            and progress.ok + progress.reuse + progress.fail == len(wins)
            and all(f["status"] in recoverable for f in failures)):
        return "COMPLETE_WITH_FAILURES"
    return "COMPLETE" if progress.ok + progress.reuse == len(wins) else "INCOMPLETE"


def allocate(parent, prefix):
    parent.mkdir(exist_ok=True, parents=True)
    for i in range(10000):
        run = parent / (prefix + (f"_{i:02d}" if i else ""))
        try:
            run.mkdir()
            return run
        except FileExistsError:
            continue
    raise RuntimeError("目录重名")


def main(ds, default_resume=None, argv=None):
    start = time.monotonic()
    stamp = datetime.now().astimezone()
    parser = argparse.ArgumentParser(description=f"{LABEL[ds]} 构图，默认只做本地预检")
    parser.add_argument("--run", action="store_true", help="发起正式构建，可能产生费用")
    if ds == "ect384":
        parser.add_argument("--max-retries", type=int, choices=range(MAX_RETRIES+1),
                            default=MAX_RETRIES, help="每个窗口首次请求后的重试上限，含历史重试")
    parser.add_argument("--terra-refusal", action="append", default=[], metavar="HASH",
                        help="仅对已核实的明确拒绝补发一次")
    parser.add_argument("--reconciled", action="append", default=[], metavar="HASH",
                        help="仅补发已对账且获准的失败请求")
    parser.add_argument("--reviewed-run", help="已核对的原始失败账本所在运行目录名")
    parser.add_argument("--resume-run", default=default_resume, help="指定续跑目录名")
    if ds == TIMEQA:
        parser.add_argument("--retries", type=int, choices=[0,10], default=0)
        parser.add_argument("--retry-failed", action="store_true")
        parser.add_argument("--terra-chunk", action="append")
    args = parser.parse_args(argv)
    if ds == TIMEQA and (args.terra_refusal or args.reconciled):
        parser.error("TimeQA 不自动补发")
    if ds == "ect384" and args.terra_refusal:
        parser.error("ECT 拒绝窗口仅记录，不自动切换模型")
    repair = ds == "complextr112" and bool(args.terra_refusal)
    if repair and (len(args.terra_refusal) != 1 or not args.resume_run):
        parser.error("仅支持从指定运行补建一个拒绝窗口")
    if args.reconciled and not args.reviewed_run:
        parser.error("补发需同时指定 --reviewed-run")
    if args.reviewed_run:
        require(re.fullmatch(r"NuggetIndex_[A-Za-z0-9_-]+", args.reviewed_run), "运行目录名错误")
    for h in args.reconciled + args.terra_refusal:
        require(re.fullmatch("[0-9a-f]{64}", h), "需要完整请求哈希")
    wins, cfg = inputs(ds)
    if not args.run:
        print(f"{LABEL[ds]} 校验通过，{len(wins)} 个固定窗口。未构建、未请求模型。")
        return
    parent = OUT / cfg["task_id"]
    parent.mkdir(exist_ok=True, parents=True)
    if args.resume_run:
        prior = parent / args.resume_run
        require(prior.is_dir(), "指定的续跑目录不存在")
        prior_cfg = json.loads((prior / "run.json").read_bytes())
        require(prior_cfg.get("task_id") == cfg["task_id"]
                and prior_cfg.get("dataset") == ds
                and prior_cfg.get("status") in ({"COMPLETE_WITH_FAILURES"} if repair else
                                                {"INCOMPLETE", "BLOCKED"}), "续跑目录任务或状态不匹配")
        require(prior_cfg.get("input_hashes") == cfg.get("input_hashes"), "续跑输入哈希不匹配")
        if repair:
            failure, = json.loads((prior / f"{prior.name}_failures.json").read_bytes())
            require(failure["status"] == "REFUSED" and failure["reason"] == "GLM 1301"
                    and failure["ledger"][0]["request_hash"] == args.terra_refusal[0]
                    and prior_cfg["unprocessed"] == 0, "待补窗口不匹配")
    # Same-dataset jobs must not race the request ledger. Windows releases
    # byte-range locks even if a process is terminated.
    import msvcrt
    with (parent / ".build.lock").open("a+b") as lock:
        msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        run = allocate(parent, f"NuggetIndex_{LABEL[ds]}_build_full_{stamp:%Y%m%d_%H%M%S}")
        for name in ("records", "ledger", "provenance", "code"):
            (run / name).mkdir()

        def path(suffix, folder=""):
            return run / folder / f"{run.name}_{suffix}"

        p = Progress(path("progress.log"), start, len(wins))
        args._progress = p
        report = dict(**cfg, run_id=run.name, started=stamp.isoformat(), attempts=0,
                      usage=Counter(), usage_missing=0, retry_attempts=0,
                      mixed_build=False, status="INTERRUPTED", max_retries=MAX_RETRIES,
                      resumed_from=args.resume_run,
                      concurrency=1, sdk_automatic_retries=0,
                      application_max_retries=MAX_RETRIES, gleaning=0, judge=False,
                      dense=False, seed=None, python=sys.version, prompt_sha256=sha(_PROMPT_PATH.read_bytes()),
                      command=[Path(sys.argv[0]).name, *sys.argv[1:]],
                      adapter="native LLMExtractor via HTTP tools; unknown start=0001-01-01 UTC; "
                              "source dates metadata only; absolute dates with year; missing month/day=01")
        if ds == TIMEQA:
            report.update(max_retries=args.retries, application_max_retries=args.retries,
                          retry_failed=args.retry_failed, terra_chunk=args.terra_chunk,
                          continue_on_window_error=True)
        if ds == "ect384":
            report.update(max_retries=args.max_retries, application_max_retries=args.max_retries,
                          continue_on_window_error=True)
        if repair:
            report.update(repair_hash=args.terra_refusal[0], repair_chunk=failure["source_id"],
                          max_retries=0, application_max_retries=0)
        p.emit(f"目录 {run} 日志 {p.log}")
        thread = threading.Thread(target=p.heartbeat, daemon=True)
        thread.start()
        try:
            for src in [*Path(__file__).parent.glob("build*.py"),
                        *Path(__file__).parent.glob("resume_*.py"), _PROMPT_PATH]:
                shutil.copyfile(src, run / "code" / src.name)
            report["code_hashes"] = {f.name: sha(f.read_bytes()) for f in (run/"code").iterdir()}
            save(run/"code"/"requirements.txt", "\n".join(sorted(
                f"{d.metadata['Name']}=={d.version}" for d in metadata.distributions())))
            save(path("config.json"), report)
            save(path("samples.json"), [{k: v for k, v in w.items() if k != "text"} for w in wins])
            report["status"] = asyncio.run(build(wins, report, path, p, args))
        except KeyboardInterrupt:
            p.emit("用户中断")
            raise
        except Exception as exc:
            report.update(status="BLOCKED", error_type=type(exc).__name__)
            p.emit(f"构建阻塞 {type(exc).__name__}")
            raise
        finally:
            # Worker-local sqlite connections can form reference cycles on Windows.
            gc.collect()
            elapsed = time.monotonic()-start
            report.update(ended=now(), elapsed_seconds=elapsed, reused=p.reuse, success=p.ok,
                          failed=p.fail, unprocessed=len(wins)-p.reuse-p.ok-p.fail)
            if ds == TIMEQA:
                from timeqa_support import finalize
                finalize(run, report, "build", p, thread, start)
            else:
                p.stop.set()
                thread.join()
                p.stage = "结束"
                save(run/"run.json", report)
                save(path("metrics.json"), report)
                p.emit(f"{report['status']} 总耗时 {hms(elapsed)} ({elapsed:.2f} 秒)")
                save(run/"checksums.sha256", "".join(
                    f"{sha(f.read_bytes())}  {f.relative_to(run).as_posix()}\n"
                    for f in sorted(run.rglob("*")) if f.is_file()))
        if report["status"] not in {"COMPLETE", "COMPLETE_WITH_FAILURES"}:
            raise SystemExit(2)
        return report

