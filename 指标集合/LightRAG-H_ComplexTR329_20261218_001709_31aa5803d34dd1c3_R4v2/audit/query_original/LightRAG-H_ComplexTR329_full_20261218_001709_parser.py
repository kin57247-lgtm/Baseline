"""Offline R4 extraction and scoring. No client imports, generation, or editing of old scores."""
from collections import Counter
import csv
import importlib.util
import hashlib
import io
import json
import math
from pathlib import Path
import re
import statistics

from . import dataset as data
from . import ledger as log

VERSION = "LightRAG-H-R4-v1"
SOURCES = [
    "raw_predictions.jsonl",
    "native_ranking.jsonl",
    "delivered_evidence.jsonl",
    "capacity_drops.jsonl",
]
FINAL = "final_answers_with_spans.jsonl"
LABELS = "evaluation/complextr329_labels.jsonl"


def jsonl(path):
    return [
        json.loads(line) for line in path.read_text(encoding="utf-8-sig").splitlines() if line.strip()
    ]


def indexed(rows, ids):
    result = {}
    for row in rows:
        qid = str(row["query_id"])
        if qid not in ids or qid in result:
            raise ValueError("Unknown or duplicate query_id: " + qid)
        result[qid] = row
    return result


def extract(question, raw):
    """Choose a contiguous span using the visible answer and question alone."""

    def empty(status="UNPARSED"):
        return dict(status=status, final_answer="", start=None, end=None, rule=status)

    if not raw.strip():
        return empty()
    markers = [r"(?:final answer|final conclusion|最终答案|最终结论)", r"(?:answer|答案|conclusion|结论)"]
    start, end, rule = 0, len(raw), "native"
    for marker in markers:
        pat = r"(?im)^[ \t#*_]*(?:the )?" + marker + r"[*_ ]*(?:[:：]|\bis\b)(?:\*\*|__)?[ \t]*"
        matches = list(re.finditer(pat, raw))
        if len(matches) > 1:
            return empty()
        if matches:
            start = matches[0].end()
            rule = "explicit"
            break
    if rule == "native":
        matches = list(
            re.finditer(
                r"(?im)(?:^|[.!?]\s+)(?:therefore,? |thus,? |so,? )?(?:the )?(?:final )?answer is\s+", raw
            )
        )
        if len(matches) > 1:
            return empty()
        if matches:
            start, rule = matches[0].end(), "conclusion"
    tail = raw[start:]
    stop = re.search(r"(?im)\n\s*[*# ]*(?:sources?|references?|explanation|reasoning|依据|解释)\s*[:：]", tail)
    if stop:
        end = start + stop.start()
    value = raw[start:end].strip()
    value = re.sub(
        r"(?:\s*\[(?:(?:chunk|evidence|source)\s*)?[\d, -]+\])+(?:\.)?$", "", value, flags=re.I
    ).strip()
    for mark in ("**", "__", "`", '"'):
        if value.startswith(mark) and value.endswith(mark):
            value = value[len(mark) : -len(mark)].strip()
    if not value:
        return empty()
    if re.match(
        r"(?i)^(?:I (?:do not|don't|cannot|can't|am unable)|insufficient (?:information|evidence)|not enough (?:information|evidence)|无法回答|证据不足)",
        value,
    ):
        return empty("REFUSAL")
    compound = question.count("?") + question.count("？") > 1
    if not compound and re.match(
        r"(?i)^\s*(?:is|was|are|were|do|does|did|has|have|had|can|could|will|would)\b", question
    ):
        labels = list(
            re.finditer(
                r"(?im)(?:^|[.!?]\s+)(?:therefore,?\s+|thus,?\s+|so,?\s+)?(yes|no)\b(?=[,.:!\s]|$)", value
            )
        )
        if len(labels) > 1:
            return empty()
        if labels:
            offset = raw.index(value, start, end) + labels[0].start(1)
            value, rule, start = labels[0].group(1), "yes_no", offset
    parts = [line for line in value.splitlines() if line.strip()]
    listing = all(re.match(r"^\s*(?:[-*•]|\d+[.)])\s+", p) for p in parts)
    if compound and not (len(parts) > 1 or ";" in value or "；" in value):
        return empty()
    if not listing and not compound:
        if re.search(r"(?i)\b(?:maybe|possibly|either)\b|\s+or\s+", value):
            return empty()
        if len(parts) > 1 or re.search(r"(?<!\b[A-Z])[.!?]\s+(?:[A-Z][a-z]|\d)", value):
            return empty()
    left = raw.index(value, start, end)
    return dict(status="PARSED", final_answer=value, start=left, end=left + len(value), rule=rule)


def freeze(folder, *, partial=False):
    with log.FileLock(folder / "batch.lock", timeout=0):
        return freeze_snapshot(folder, partial)


def freeze_snapshot(folder, partial):
    questions = data.load_queries(data.DATA / "queries.jsonl")
    ids = {str(q["query_id"]) for q in questions}
    if not (folder / SOURCES[0]).exists():
        raise ValueError("No raw_predictions.jsonl yet. Run query before scoring.")
    raw = indexed(jsonl(folder / SOURCES[0]), ids)
    if not partial and (len(raw) != 329 or any(not (folder / n).is_file() for n in SOURCES)):
        raise ValueError(
            "Expected 329 predictions. Use --partial only for a fixed-denominator diagnostic."
        )
    final = []
    for q in questions:
        qid = q["query_id"]
        r = raw.get(str(qid), {})
        if r.get("question", q["query"]) != q["query"]:
            raise ValueError("Changed question: " + str(qid))
        visible = r.get("raw_response") or ""
        status = r.get("status", "MISSING")
        fields = (
            extract(q["query"], visible)
            if status == "OK"
            else dict(
                status=status if status in ("UNKNOWN", "NOT_SENT", "MISSING", "REFUSED") else "FAILED",
                final_answer="",
                start=None,
                end=None,
                rule=status,
            )
        )
        final.append(
            dict(
                query_id=qid,
                question=q["query"],
                raw_response=visible,
                raw_response_id=r.get("raw_response_id"),
                parse_rule_version=VERSION,
                **fields,
            )
        )
    # Snapshot the exact source bytes before opening the evaluation directory.
    sources = {name: (folder / name).read_bytes() for name in SOURCES if (folder / name).is_file()}
    if (
        indexed(
            [json.loads(s) for s in sources[SOURCES[0]].decode("utf-8-sig").splitlines() if s.strip()],
            ids,
        )
        != raw
    ):
        raise RuntimeError("Predictions changed during freeze")
    parser = Path(__file__)
    tag = log.digest(
        [log.checksum(parser), {k: hashlib.sha256(v).hexdigest() for k, v in sources.items()}]
    )
    dest = folder / "evaluation" / tag[:16]
    if (dest / "freeze.json").exists():
        verify(dest)
        return dest
    dest.mkdir(exist_ok=True, parents=True)
    for name, b in sources.items():
        (dest / name).write_bytes(b)
    (dest / "parser.py").write_bytes(parser.read_bytes())
    log.write(dest / FINAL, final, lines=True)
    log.write(
        dest / "freeze.json",
        dict(
            version=VERSION,
            dataset=data.DATASET,
            supplied=len(raw),
            hashes={name: log.checksum(dest / name) for name in [*sources, FINAL, "parser.py"]},
        ),
    )
    return dest


def verify(dest):
    frozen = log.read(dest / "freeze.json")
    if not {SOURCES[0], FINAL, "parser.py"} <= set(frozen["hashes"]):
        raise ValueError("Incomplete freeze")
    for name, digest in frozen["hashes"].items():
        if log.checksum(dest / name) != digest:
            raise ValueError("Modified frozen file: " + name)
    if log.checksum(Path(__file__)) != frozen["hashes"]["parser.py"]:
        raise ValueError("Changed parser. Create a new snapshot.")
    return frozen


def context_metrics(rank, refs):
    if rank is None or not refs:
        return None
    ids = list(dict.fromkeys(rank))
    hit = [int(doc in refs) for doc in ids]
    p, r = sum(hit) / max(1, len(ids)), sum(hit) / len(refs)
    result = dict(
        P=p,
        R=r,
        F1=2 * p * r / (p + r) if p + r else 0,
        MRR=1 / (hit.index(1) + 1) if 1 in hit else 0,
        AllDoc=int(sum(hit) == len(refs)),
    )
    for k in (5, 10, 20):
        count = sum(hit[:k])
        ideal = sum(1 / math.log2(i + 2) for i in range(min(k, len(refs))))
        result[f"P@{k}"] = count / k
        result[f"R@{k}"] = count / len(refs)
        result[f"nDCG@{k}"] = sum(v / math.log2(i + 2) for i, v in enumerate(hit[:k])) / ideal
    return result


def module(path):
    spec = importlib.util.spec_from_file_location(path.stem, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def score(dest, handoff=data.HANDOFF):
    frozen = verify(dest)
    manifest = log.read(handoff / "manifest.json")["files"]
    hashes = {
        k: log.checksum(handoff / k) for k in ["score_answers.py", "native_dyg_evaluate.py", LABELS]
    }
    if any(manifest[k]["sha256"] != v for k, v in hashes.items()):
        raise ValueError("Modified scoring source or labels")
    if (dest / "scores.json").exists():
        previous = log.read(dest / "scores.json")
        if previous["scoring_sources"] != hashes:
            raise ValueError("Existing scores use different inputs")
        return previous
    import pandas as pd

    scoring = module(handoff / "score_answers.py")
    report = scoring.score(handoff, data.DATASET, dest / FINAL)
    report["scoring_sources"] = hashes
    labels = jsonl(handoff / LABELS)
    ids = {str(row["query_id"]) for row in labels}
    final = indexed(jsonl(dest / FINAL), ids)
    ordered = [final[str(x["query_id"])] for x in labels]
    if len(ordered) != 329 or len(ids) != 329:
        raise ValueError("Invalid denominator")
    # Keep the full visible-response diagnostic independent of the parsed primary score.
    full = [dict(query_id=r["query_id"], final_answer=r["raw_response"]) for r in ordered]
    log.write(dest / "full_response.jsonl", full, lines=True)
    diag = scoring.score(handoff, data.DATASET, dest / "full_response.jsonl")
    report["full_response_diagnostic"] = {k: v for k, v in diag.items() if k != "per_question"}
    _, dyg = (
        module(handoff / "native_dyg_evaluate.py")
        .Evaluator()
        .short_eval(
            pd.DataFrame(
                dict(answer=[x["answer"] for x in labels], output=[x["final_answer"] for x in ordered])
            )
        )
    )
    rows = report["per_question"]
    for i, row in enumerate(rows):
        for key in ("accuracy", "precision", "recall", "f1", "em"):
            row["DyG_native_" + key] = float(dyg.iloc[i][key])
        row["full_response_contains"] = diag["per_question"][i]["Accuracy_contains_gold"]
    retrieval = dict(
        denominator=329,
        unit="unique context document",
        note="Context-document diagnostics only. Sentence, reasoning-chain and temporal constraint scores are NA.",
    )
    docs = {v["document_id"] for v in jsonl(data.DATA / "documents.jsonl")}
    for kind, name in [("Native", SOURCES[1]), ("Delivered", SOURCES[2])]:
        ranking = indexed(jsonl(dest / name), ids) if name in frozen["hashes"] else {}
        valid = []
        for row, label in zip(rows, labels, strict=True):
            rank = ranking.get(str(row["query_id"]), {}).get("document_ids")
            if rank is not None and (not isinstance(rank, list) or not set(rank) <= docs):
                raise ValueError("Invalid ranked documents")
            values = context_metrics(rank, set(label["reference_document_ids"]))
            row[kind + "_known"] = values is not None
            if values is not None:
                valid.append(values)
                row.update({kind + "_" + k: v for k, v in values.items()})
        means = {k: statistics.mean(row[k] for row in valid) for k in valid[0]} if valid else None
        retrieval[kind] = dict(
            valid=len(valid),
            unknown=329 - len(valid),
            valid_macro=means,
            full_macro=means if len(valid) == 329 else None,
        )
    report["status_percent"] = {k: 100 * v / 329 for k, v in report["statuses"].items()}
    report["parse_rules"] = Counter(r["rule"] for r in ordered)
    report["supplied"] = frozen["supplied"]
    log.write(dest / "retrieval_metrics.json", retrieval)
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
    writer.writeheader()
    writer.writerows(rows)
    log.write(dest / "per_question_scores.csv", stream.getvalue(), text=True)
    log.write(dest / "scores.json", report)
    return report
