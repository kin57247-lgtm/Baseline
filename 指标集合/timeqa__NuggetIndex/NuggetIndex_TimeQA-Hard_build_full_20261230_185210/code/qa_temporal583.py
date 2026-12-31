"""Shared NuggetIndex reader, defaulting to Temporal583. No model requests without --run."""
import argparse
import calendar
from collections import Counter
from contextlib import closing
from datetime import UTC, datetime, timedelta
import json
import re
import shutil
import sqlite3
import sys
import threading
import time
from pathlib import Path

import httpx
import tiktoken
import build_index as b
from nuggetindex.core.models import ValidityInterval
from nuggetindex.store.backends.sqlite import SQLiteBackend

TASK = "temp__NuggetIndex"
BUILD = "NuggetIndex_Temporal583_build_full_20261226_115904"
RETRIES = 10
BUILDS = {
    "temporal305": (BUILD, 583),
    "complextr112": ("NuggetIndex_ComplexTR329_build_full_20261227_204755", 329),
    "ect384": ("NuggetIndex_ECT-QA-Local-base_build_full_20261227_210245", 656),
}


def file_id(qid):
    # Preserve numeric Temporal filenames for existing cache entries.
    return qid if re.fullmatch("[0-9]+", qid) else b.sha(qid)[:24]



MONTHS = {m.lower(): i for names in (calendar.month_name, calendar.month_abbr)
          for i, m in enumerate(names) if m}
MONTHS["sept"] = 9
M = "(?:" + "|".join(MONTHS) + r")\.?"
Y = r"(?:1[0-9]|20)\d{2}"
D = r"\d{1,2}(?:st|nd|rd|th)?"
DATES = re.compile(
    rf"\b(?:{Y}[-/]\d{{1,2}}(?:[-/]\d{{1,2}})?|{M}\s+{D},?\s+{Y}|"
    rf"{D}\s+{M},?\s+{Y}|{M}\s+{Y}|Q[1-4]\s*(?:of\s+)?{Y}|{Y}\s*Q[1-4]|"
    rf"(?:first|second|third|fourth)\s+quarter\s+of\s+{Y}|{Y})\b", re.I)
REL = re.compile(r"\b(?:before|after|later|earlier|subsequent(?:ly)?|previous(?:ly)?|"
                 r"prior|following|ago|yesterday|today|tomorrow|last|next|since|until|"
                 r"recent(?:ly)?|same day|at the time|by the time)\b|\b\d{1,2}:\d{2}", re.I)


def period(raw):
    s = raw.lower().replace(".", "")
    y = int(re.search(Y, s)[0])
    parts = re.findall(r"\d+|[a-z]+", s)
    q = re.search(r"q([1-4])", s)
    if q or "quarter" in parts:
        num = int(q[1]) if q else 1 + ["first", "second", "third", "fourth"].index(parts[0])
        month, step, grain = 3*num-2, 3, "quarter"
    elif len(parts) == 1:
        month, step, grain = 1, 12, "year"
    else:
        month = next((MONTHS[p] for p in parts if p in MONTHS), None)
        nums = [int(p) for p in parts if p.isdigit() and len(p) < 4]
        if month is None:
            month = nums.pop(0)
        if nums:
            start = datetime(y, month, nums[0], tzinfo=UTC)
            return start, start + timedelta(days=1), "day"
        step, grain = 1, "month"
    start = datetime(y, month, 1, tzinfo=UTC)
    return start, datetime(y+(month+step-1)//12, (month+step-1)%12+1, 1, tzinfo=UTC), grain


def route(question):
    matches = list(DATES.finditer(question))
    relative = REL.findall(question)
    rest = DATES.sub(" ", question)
    ambiguous = re.search(rf"\b(?:{M}\s+\d|Q[1-4]\b|\d{{1,2}}/\d{{1,2}}/|"
                          r"\d+\s+(?:days?|months?|years?|weeks?)\s+(?:from|to))", rest, re.I)
    info = dict(expressions=[m[0] for m in matches], relative=relative, query_time=None,
                end_exclusive=None, granularity="unresolved", reason="no unique absolute time")
    try:
        if relative or ambiguous:
            return info
        if len(matches) == 1:
            start, end, grain = period(matches[0][0])
        elif len(matches) == 2:
            a, z = matches
            middle = question[a.end():z.start()].strip().lower()
            if middle not in ("to", "through", "-", "–", "—") and not (
                    middle == "and" and re.search(r"\bbetween\s*$", question[:a.start()], re.I)):
                return info
            start, _, _ = period(a[0])
            _, end, _ = period(z[0])
            if start >= end:
                return info
            grain = "interval"
        else:
            return info
    except ValueError:
        return info
    return dict(info, query_time=start.isoformat(), end_exclusive=end.isoformat(),
                granularity=grain, reason="explicit calendar time")


def timeqa_route(question):
    # A parenthesized birth date identifies a name, not the requested date.
    pattern = r"\((?:[^()]*\bborn\b[^()]*\b\d{4}\b[^()]*|\d{4}(?:[–-]\d{4})?)\)"
    ignored = re.findall(pattern, question, re.I)
    info = route(re.sub(pattern, " ", question, flags=re.I))
    info["ignored_name_qualifiers"] = ignored
    if info["relative"]:
        info["reason"] = "relative or open-ended expression"
    if re.search(r"\b\d{4}s\b", question):
        info.update(query_time=None, end_exclusive=None, granularity="unresolved", reason="ambiguous decade")
    return info


def candidates(index, info):
    band = None
    if info["query_time"]:
        band = ValidityInterval(start=datetime.fromisoformat(info["query_time"]),
                                end=datetime.fromisoformat(info["end_exclusive"]))
    ids, excluded = [], {}
    for uid, (status, interval) in index.items():
        if status not in ("active", "contested"):
            excluded[uid] = "lifecycle:" + status
        elif band and not (interval.contains(band.start) if info["granularity"] == "day"
                           else interval.overlaps(band)):
            excluded[uid] = "outside_time"
        else:
            ids.append(uid)
    info.update(before=len(index), after=len(ids), excluded=excluded)
    return ids


def load(dataset="temporal305", build_id=None):
    pack = b.package(dataset)
    if dataset == b.TIMEQA:
        b.require(re.fullmatch(r"NuggetIndex_TimeQA-Hard_build_full_[0-9_]+", build_id or ""), "需要封存的构图 ID")
        build, count = build_id, 2613
    else:
        build, count = BUILDS[dataset]
    windows, cfg = b.inputs(dataset)
    common = json.loads((pack/"config.json").read_bytes())["common"]
    name = f"data/{dataset}/queries.jsonl"
    data = (pack/name).read_bytes()
    b.require(b.sha(data) == json.loads((pack/"manifest.json").read_bytes())[name], "题单不匹配")
    qs = [json.loads(line) for line in data.splitlines()]
    b.require(len(qs) == len({q["query_id"] for q in qs}) == count, "题目数量或 ID 异常")
    folder = b.OUT/cfg["task_id"]/build
    report = json.loads((folder/"run.json").read_bytes())
    b.require(report["status"] in ("COMPLETE", "COMPLETE_WITH_FAILURES")
              and report["failed"] == report["unprocessed"] == 0
              and report["success"] + report["reused"] == len(windows)
              and report["task_id"] == cfg["task_id"] and report["run_id"] == build
              and report["input_hashes"] == cfg["input_hashes"], "构图输入或状态不匹配")
    hashes = {line.split("  ", 1)[1]: line[:64]
              for line in (folder/"checksums.sha256").read_text("utf8").splitlines()}
    db, = folder.glob("*_index.sqlite")
    export, = (folder/"provenance").glob("*_facts.jsonl")
    for file in (db, export, folder/"run.json"):
        b.require(b.sha(file.read_bytes()) == hashes[file.relative_to(folder).as_posix()], "构图校验失败")
    facts = {n["id"]: n for n in map(json.loads, export.read_bytes().splitlines())}
    with closing(connect(db)) as conn:
        b.require(conn.execute("PRAGMA quick_check").fetchone()[0] == "ok", "SQLite 校验失败")
        b.require(set(facts) == {r[0] for r in conn.execute("SELECT id FROM nuggets")}, "索引不匹配")
    cfg["input_hashes"][name] = b.sha(data)
    cfg.update(build_run=build, build_mixed=report["mixed_build"],
               build_skipped_facts=report.get("skipped_facts", 0),
               build_checksums_sha256=b.sha((folder/"checksums.sha256").read_bytes()),
               index_sha256=hashes[db.name], facts_sha256=hashes["provenance/"+export.name],
               common_limits={k:common[k] for k in ("answer_request_proxy_limit","evidence_proxy_limit",
                                                     "tokenizer","tiktoken_version")})
    b.require(tiktoken.__version__ == common["tiktoken_version"], "tiktoken 版本不符")
    return qs, cfg, db, facts, {w["chunk_id"]: w for w in windows}


def connect(db):
    conn = sqlite3.connect(db.resolve().as_uri()+"?mode=ro&immutable=1", uri=True)
    conn.row_factory = sqlite3.Row
    return conn


def support_excerpt(passage, span):
    if not span:
        return None
    if span in passage:
        return span
    # Only tolerate variation in whitespace, case and typography. Return the
    # exact original slice, never reconstruct a quotation from generated text.
    parts = re.findall(r"\w+", span)
    if len(parts) < 2:
        return None
    pattern = r"\b" + r"[\W_]+".join(map(re.escape, parts)) + r"\b"
    found = re.search(pattern, passage, re.I)
    return found[0] if found else None


def evidence(n, windows):
    sources = []
    for src in n["sources"]:
        w = windows[src["chunk_id"]]
        a, z = src["start"]-w["start"], src["end"]-w["start"]
        passage = w["text"][a:z]
        b.require(0 <= a < z <= len(w["text"]) and w["document_id"] == src["document_id"]
                  and b.sha(passage) == src["source_sha256"], "来源校验失败")
        # The parent mapping does not prove that the extracted phrase is verbatim.
        if src["mapping"] == "parent_window_only":
            span = n["fact"]["text"]
            passage = support_excerpt(passage, span)
        source = dict(document_id=src["document_id"], chunk_id=src["chunk_id"],
                      support=passage, mapping=src["mapping"])
        if w.get("date_basis") == "url_date_proxy_only":
            m = w["metadata"]
            source.update(url_date=w["source_date"], date_basis=w["date_basis"],
                          stock_code=m["stock_code"], fiscal_year=m["year"], fiscal_quarter=m["quarter"])
        elif w.get("date_basis") == "unknown":
            source.update(source_date=None, date_basis="unknown")
        else:
            source["published_at"] = w["source_date"]
        sources.append(source)
    v = n["validity"]
    return dict(id=n["id"], fact=n["fact"], valid_from=None if n["open_start"] else v["start"],
                valid_until=v["end"], time_basis=n["time_basis"], status=n["epistemic"]["status"],
                sources=sources)


def prepare(row, trace, conn, facts, index, windows, cfg, enc):
    question = row["question"]
    timed = cfg.get("dataset") == b.TIMEQA
    info = trace["time"] = timeqa_route(question) if timed else route(question)
    ids = candidates(index, info)
    # FTS5 interprets punctuation as operators. Use literal word tokens joined by OR.
    words = dict.fromkeys(re.findall(r"[^\W_]+", question.lower()))
    expr = trace["fts5"] = " OR ".join(words)
    method = cfg["method"]
    hits = []
    if ids and expr:
        # Avoid SQLite's bound variable cap. Each subquery uses the same global FTS5 corpus.
        size = conn.getlimit(sqlite3.SQLITE_LIMIT_VARIABLE_NUMBER) - 2 if timed else len(ids)
        for start in range(0, len(ids), size):
            hits.extend(SQLiteBackend._bm25_sync(None, conn, expr, ids[start:start+size], method["top_k"]))
        if len(ids) > size:
            hits = sorted(hits, key=lambda x: -x[1])[:method["top_k"]]
        trace["candidate_batches"] = (len(ids)+size-1)//size
    items = []
    for rank, (uid, score) in enumerate(hits, 1):
        n = facts[uid]
        row["ranked"].append(dict(rank=rank, unit_id=uid, kind=n["kind"], score=score,
                                  sources=n["sources"]))
        items.append(evidence(n, windows))
    row["retrieval_status"] = "OK"
    limits = cfg["common_limits"]
    role = cfg["roles"]["online"]
    def count(x):
        return len(enc.encode(b.encode(x), disallowed_special=())) + 32
    while True:
        context = b.encode(items)
        user = method["reader_user"].format(question=question, evidence_json=context)
        body = {k: role[k] for k in ("model","n","stream","reasoning_effort")}
        body.update(messages=[dict(role="system", content=method["reader_system"]),
                              dict(role="user", content=user)],
                    max_completion_tokens=role["max_completion_tokens_by_role"]["final_answer_or_global_reduce"])
        e, r = count(items), count(body)
        if e <= limits["evidence_proxy_limit"] and r <= limits["answer_request_proxy_limit"]:
            break
        b.require(items, "问题超出请求预算")
        items.pop()
    if timed and len(hits) > len(items):
        trace["trimmed_evidence"] = [evidence(facts[uid], windows) for uid, _ in hits[len(items):]]
    trace.update(evidence_tokens=e, request_tokens=r, trimmed=len(hits)-len(items))
    row.update(answer_context=context, context_sha256=b.sha(context),
               message_position=dict(message_index=1, start=user.rindex(context), end=user.rindex(context)+len(context)))
    pos = 1
    for ranked, item in zip(row["ranked"], items):
        text = b.encode(item)
        row["delivered"].append(dict(ranked, text=text, context_start=pos, context_end=pos+len(text)))
        pos += len(text)+2
    if not hits:
        row["ranked_reason"] = "no_eligible_facts" if not ids else "no_lexical_matches"
    if not items:
        row["no_delivery_reason"] = "budget" if hits else "no_hits"
    return dict(url=role["chat_completions_url"], body=body)


ABSTAIN = re.compile(r"^(?:unknown\b|insufficient (?:information|evidence)|not enough (?:information|evidence)|"
                     r"(?:the )?(?:provided |available )?(?:evidence|context|information) "
                     r"(?:is insufficient|does not (?:provide|contain|specify|state|indicate|establish|include))|"
                     r"(?:i |it )?(?:cannot|can't) (?:be )?(?:answer|determine|determined)|"
                     r"there is (?:insufficient|not enough)|unable to determine)", re.I)


def attempt(client, req, key, file, qid, number, prior_id=None, timed=False):
    a = dict(query_id=qid, request=req, request_hash=b.sha(b.encode(req)), attempt=number,
             started=b.now(), status="PENDING", http_status=None, request_id=None, usage=None,
             raw_response="", error=None, retry=False)
    a.update(attempt_id=file.parents[2].name + "/" + file.stem, previous_attempt_id=prior_id)
    b.save(file, a)
    start = time.monotonic()
    try:
        response = client.post(req["url"], content=b.encode(req["body"]).encode(),
                               headers={"Authorization":"Bearer "+key, "Content-Type":"application/json"})
        code = response.status_code
        a.update(http_status=code, request_id=response.headers.get("x-request-id"),
                 receipt=response.text.replace(key, "[REDACTED]"), status="FAILED",
                 error=f"HTTP {code}", retry=(timed and code in (401,403)) or code in (408,425,429) or 500 <= code < 600)
        if response.is_success:
            a.update(error="invalid_receipt", retry=True)
        try:
            data = json.loads(a["receipt"])
            a.update(usage=data.get("usage"), response_id=data.get("id"), model=data.get("model"))
            if response.is_success:
                choice, = data["choices"]
                msg = choice.get("message") or {}
                raw = msg.get("content") or msg.get("refusal") or ""
                if isinstance(raw, str):
                    a["raw_response"] = raw
                refused = bool(msg.get("refusal")) or choice.get("finish_reason") == "content_filter"
                if refused:
                    a["retry"] = False
                    a["error"] = "provider_refusal_without_text"
                if isinstance(raw, str) and raw.strip() and (refused or choice.get("finish_reason") == "stop"):
                    abstain = refused or ABSTAIN.match(raw.strip().lstrip("*# "))
                    a.update(status="ABSTAIN" if abstain else "OK", error=None, retry=False)
                elif choice.get("finish_reason") == "length":
                    a["error"] = "truncated"
        except (ValueError, KeyError, TypeError, AttributeError, IndexError):
            pass
    except httpx.RequestError as exc:
        a.update(status="NO_RECEIPT", error=type(exc).__name__, retry=True)
    finally:
        a.update(ended=b.now(), latency_ms=round(1000*(time.monotonic()-start)))
        b.save(file, a)
    return a


def answer(row, req, client, key, run, stats, progress):
    qid = row["query_id"]
    digest = b.sha(b.encode(req))
    limit = stats["max_retries"]
    timed = stats.get("dataset") == b.TIMEQA or bool(stats.get("cache_scope"))
    scope = stats.get("cache_scope", "")
    basename = f"q{file_id(qid)}_{scope}{digest[:16]}_"
    root = run.parent
    paths = sorted(root.glob(f"NuggetIndex_*_qa_*/ledger/online/{basename}*.json"))
    previous = None
    if stats.get("retry_failed") and not paths:
        raise ValueError("补跑缺少同题同请求账本")
    for path in paths:
        a = json.loads(path.read_bytes())
        b.require(a["request_hash"] == digest and a["request"] == req and a["query_id"] == qid,
                  "缓存校验失败")
        previous = a
        row["attempt_refs"].append(path.relative_to(root).as_posix())
        terminal = a["status"] in ("OK","ABSTAIN") or not a["retry"]
        if timed:
            terminal = a["status"] in ("OK","ABSTAIN") or (path == paths[-1] and
                       (not stats.get("retry_failed") or not (a["retry"] or a["status"] == "PENDING")))
        if terminal or (not timed and path == paths[-1] and len(paths) >= limit+1):
            local = run/"ledger"/f"cached_{file_id(qid)}.json"
            shutil.copyfile(path, local)
            row.update(reused=True, ledger_ref=local.relative_to(run).as_posix())
            break
    else:
        offset = len(paths) if timed else 0
        for num in range(len(paths)+1, offset+limit+2):
            if num-offset > 1:
                delay = 2*(num-offset-1) if timed else min(30, 2**(num-2))
                progress.emit(f"题 {qid} {previous['error']}，{delay} 秒后第 {num-offset-1}/{limit} 次重试")
                time.sleep(delay)
            path = run/"ledger"/"online"/f"{basename}{num:02d}.json"
            b.require(not path.exists(), "重复账本路径")
            row["ledger_ref"] = path.relative_to(run).as_posix()
            row["attempt_refs"].append(path.relative_to(root).as_posix())
            a = previous = attempt(client, req, key, path, qid, num,
                                            previous.get("attempt_id") if previous else None, timed)
            stats["attempts"] += 1
            stats["retries"] += int(num > 1)
            if not isinstance(a["usage"], dict):
                stats["usage_missing"] += 1
            else:
                stats["usage"].update({k:v for k,v in a["usage"].items() if isinstance(v,(int,float))})
            if not a["retry"]:
                break
    status = a["status"]
    row.update(status="NO_RECEIPT" if status=="PENDING" else status, raw_response=a["raw_response"],
               answer=a["raw_response"] if status in ("OK","ABSTAIN") else "",
               error=a["error"] or ("pending_previous_attempt" if status=="PENDING" else None),
               request_hash=digest, latency_ms=a.get("latency_ms"), usage=a["usage"])


def process(q, run, client, key, stats, progress, *resources):
    qid = q["query_id"]
    trace = dict(query_id=qid)
    row = dict(task_id=stats["task_id"], query_id=qid, question=q["question"], status="FAILED",
               raw_response="", answer="", answer_items=None, error=None, ranked=[], delivered=[],
               answer_context="", context_sha256=b.sha(""), ledger_ref=None, attempt_refs=[],
               retrieval_status="FAILED", usage=None, latency_ms=None, reused=False)
    try:
        req = prepare(row, trace, *resources)
        answer(row, req, client, key, run, stats, progress)
    except Exception as exc:
        # Never include HTTP headers, local environment or secret values in diagnostics.
        row.update(status="FAILED", answer="", error=type(exc).__name__)
        if not row["ledger_ref"]:
            row.update(delivered=[], answer_context="", context_sha256=b.sha(""),
                       no_delivery_reason="local_error", ledger_ref=f"ledger/error_{file_id(qid)}.json")
            if not row["ranked"]:
                row.setdefault("ranked_reason", "local_error")
            row.pop("message_position", None)
            b.save(run/row["ledger_ref"], dict(query_id=qid, error=row["error"], time=b.now(),
                                              stage="request" if row["retrieval_status"]=="OK" else "retrieval"))
    if not row["ranked"]:
        row["no_ranking_reason"] = row.get("ranked_reason", "local_error")
    row["attempts"] = len(row["attempt_refs"])
    row["trace_ref"] = f"provenance/q{file_id(qid)}.json"
    b.save(run/row["trace_ref"], trace)
    return row


def execute(run, qs, cfg, db, facts, windows, key, start, retries=RETRIES):
    p = b.Progress(run/f"{run.name}_progress.log", start, len(qs))
    stats = dict(**cfg, run_id=run.name, started=b.now(), command=[Path(sys.argv[0]).name, *sys.argv[1:]],
                 python=sys.version, attempts=0, retries=0, usage=Counter(), usage_missing=0,
                 counts=Counter(), status="INTERRUPTED", max_retries=retries, sdk_retries=0,
                 concurrency=1, judge=False, seed=None, dense=False, rerank=False,
                 reader_hash=b.sha(b.encode([cfg["method"][k] for k in ("reader_system","reader_user")])),
                 adaptations=["FTS5 OR word tokens", "UTC calendar overlap; unknown time lifecycle only",
                              f"up to {retries} application retries by user request", "abstention text heuristic"])
    if cfg.get("dataset") == b.TIMEQA:
        b.require(retries in (0, 10), "TimeQA 重试次数仅支持 0 或 10")
        stats["cache_scope"] = b.sha(b.encode([cfg["manifest_sha256"], cfg["method"],
                                                cfg["index_sha256"], cfg["facts_sha256"]]))[:24] + "_"
        stats["adaptations"].append("Ignore parenthesized name dates; since/before/after and decades unresolved")
    failures = []
    p.emit(f"结果 {run} 日志 {p.log}")
    thread = threading.Thread(target=p.heartbeat, daemon=True)
    thread.start()
    try:
        for src in (*Path(__file__).parent.glob("qa_*.py"), Path(b.__file__)):
            shutil.copyfile(src, run/"code"/src.name)
        stats["code_hashes"] = {f.name:b.sha(f.read_bytes()) for f in (run/"code").iterdir()}
        b.save(run/"code"/"requirements.txt", "\n".join(sorted(
            f"{d.metadata['Name']}=={d.version}" for d in b.metadata.distributions())))
        b.save(run/f"{run.name}_config.json", stats)
        b.save(run/f"{run.name}_samples.json", qs)
        enc = tiktoken.get_encoding(cfg["common_limits"]["tokenizer"])
        index = {uid:(n["epistemic"]["status"], ValidityInterval.model_validate(n["validity"]))
                 for uid,n in facts.items()}
        p.stage = "检索与问答"
        p.emit("只读索引，BM25 Top 20")
        with (closing(connect(db)) as conn, httpx.Client(timeout=900, follow_redirects=False) as client,
              (run/"results.jsonl").open("x", encoding="utf8") as output):
            for q in qs:
                t = time.monotonic()
                qid = q["query_id"]
                p.emit(f"题 {qid} 开始")
                row = process(q, run, client, key, stats, p, conn, facts, index, windows, cfg, enc)
                status = row["status"]
                stats["counts"][status] += 1
                if status in ("FAILED","NO_RECEIPT"):
                    p.fail += 1
                    failures.append({k:row[k] for k in ("query_id","status","error","ledger_ref","attempts")})
                    b.save(run/f"{run.name}_failures.json", failures)
                elif row["reused"]:
                    p.reuse += 1
                else:
                    p.ok += 1
                b.save(run/"records"/f"{run.name}_record_{file_id(qid)}.json", row)
                print(b.encode(row), file=output, flush=True)
                elapsed = time.monotonic()-t
                if not row["reused"] or row["error"]:
                    p.seconds += elapsed
                label = "复用" if row["reused"] else ""
                p.emit(f"题 {qid} {label}{status} 尝试 {row['attempts']} {row['error'] or ''} 单题耗时 {elapsed:.2f} 秒")
        stats["status"] = "COMPLETE_WITH_FAILURES" if failures else "COMPLETE"
        return stats
    except Exception as exc:
        stats.update(status="BLOCKED", error=type(exc).__name__)
        raise
    finally:
        elapsed = time.monotonic()-start
        stats.update(ended=b.now(), elapsed_seconds=elapsed, reused=p.reuse, success=p.ok,
                     failed=p.fail, unprocessed=len(qs)-p.ok-p.fail-p.reuse)
        if cfg.get("dataset") == b.TIMEQA:
            b.save(run/f"{run.name}_failures.json", failures)
            from timeqa_support import finalize
            finalize(run, stats, "qa", p, thread, start)
        else:
            p.stop.set()
            thread.join()
            b.save(run/"run.json", stats)
            b.save(run/f"{run.name}_failures.json", failures)
            p.stage = "结束"
            p.emit(f"{stats['status']} 总耗时 {b.hms(elapsed)} ({elapsed:.2f} 秒)")
            b.save(run/"checksums.sha256", "".join(
                f"{b.sha(f.read_bytes())}  {f.relative_to(run).as_posix()}\n"
                for f in sorted(run.rglob("*")) if f.is_file()))


def run_dataset(dataset, run_paid, retries, build_id=None, retry_failed=False):
    start = time.monotonic()
    if dataset == b.TIMEQA:
        b.require(retries in (0, 10), "TimeQA 重试次数仅支持 0 或 10")
    qs, cfg, db, facts, windows = load(dataset, build_id)
    cfg["retry_failed"] = retry_failed
    tiktoken.get_encoding(cfg["common_limits"]["tokenizer"])
    label = b.LABEL[dataset]
    print(f"{label} 预检通过，{len(qs)} 题，{len(facts)} 条事实，构图 {cfg['build_run']}", flush=True)
    if not run_paid:
        return
    import msvcrt
    parent = b.OUT/cfg["task_id"]
    key = b.timeqa_key("online") if dataset == b.TIMEQA else b.api_key("online", cfg["roles"]["online"]["chat_completions_url"])
    with (parent/".qa.lock").open("a+b") as lock:
        msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        run = b.allocate(parent, f"NuggetIndex_{label}_qa_full_{datetime.now():%Y%m%d_%H%M%S}")
        for name in ("code","ledger/online","records","provenance"):
            (run/name).mkdir(parents=True)
        return execute(run, qs, cfg, db, facts, windows, key, start, retries)


def main(datasets=("temporal305",)):
    parser = argparse.ArgumentParser(description="NuggetIndex 串行问答，默认只做本地预检")
    parser.add_argument("--run", action="store_true", help="正式运行，调用付费问答接口")
    parser.add_argument("--max-retries", type=int, default=RETRIES, choices=range(RETRIES+1),
                        help="每题首次调用后的重试上限，含历史尝试")
    args = parser.parse_args()
    summary = []
    blocked = False
    for ds in datasets:
        try:
            report = run_dataset(ds, args.run, args.max_retries)
        except Exception as exc:
            blocked = True
            detail = str(exc) if isinstance(exc, ValueError) else type(exc).__name__
            summary.append(f"{b.LABEL[ds]} 阻塞 {detail}")
            print(summary[-1], flush=True)
            continue
        if report:
            summary.append(f"{b.LABEL[ds]} {report['status']} {dict(report['counts'])} "
                           f"重试 {report['retries']} 次，复用 {report['reused']} 题，{report['run_id']}")
    if not args.run:
        print("预检结束，未发送问答请求。")
    for line in summary:
        print(line)
    if blocked:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
