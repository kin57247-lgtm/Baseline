"""Separate offline process. Only open labels after checking every frozen artifact."""
import csv
import importlib.util
import json
import math
import statistics
import sys
import time
from collections import defaultdict
from pathlib import Path

from filelock import FileLock
from temporal583.materials import ROOT, RUN, MANIFEST, check, read, save, sha
from .parser import parse

PACKAGE = ROOT.parent / "Temporal583_ComplexTR329_基线补实验交接_20261207"
METRICS = ("EM", "Precision", "Recall", "F1", "Accuracy_contains_gold")


def by_id(path):
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8-sig").splitlines()]
    mapping = {str(r["query_id"]): r for r in rows}
    check(len(rows) == len(mapping) == 583, "Incomplete or duplicate IDs: "+path.name)
    return mapping


def doc_scores(ids, relevant):
    ids = list(dict.fromkeys(ids))
    hit = [int(d in relevant) for d in ids]
    p = sum(hit)/len(ids) if ids else 0
    r = sum(hit)/len(relevant)
    out = dict(P=p, R=r, F1=2*p*r/(p+r) if p+r else 0,
               AllDoc=int(r == 1), MRR=1/(hit.index(1)+1) if 1 in hit else 0)
    for k in (5, 10, 20):
        out[f"P@{k}"] = sum(hit[:k])/k
        out[f"R@{k}"] = sum(hit[:k])/len(relevant)
        ideal = sum(1/math.log2(i+2) for i in range(min(k, len(relevant))))
        out[f"nDCG@{k}"] = sum(x/math.log2(i+2) for i, x in enumerate(hit[:k]))/ideal
    return out


def normalized(text):
    return " ".join(text.split())


def literal(facts, refs, evidence, docs):
    # Merge only touching or overlapping original offsets within one document.
    ranges = defaultdict(list)
    for obj in evidence:
        did, a, b = obj["document_id"], obj["start"], obj["end"]
        check(docs[did][a:b] == obj["text"], "Evidence mismatch")
        ranges[did].append((a, b))
    segments = defaultdict(list)
    for did, spans in ranges.items():
        merged = []
        for a, b in sorted(spans):
            if merged and a <= merged[-1][1]:
                merged[-1][1] = max(b, merged[-1][1])
            else:
                merged.append([a, b])
        segments[did] = [docs[did][a:b] for a, b in merged]
    hits, loose = [], []
    for entry in facts:
        text = entry.get("fact") or entry.get("sentence") or entry.get("text")
        if not text:
            return {}
        did = entry.get("document_id") or entry.get("doc_id") or entry.get("reference_document_id")
        if did not in refs:
            possible = [d for d in refs if normalized(text) in normalized(docs[d])]
            if len(possible) != 1:
                return {}
            did = possible[0]
        hits.append(any(text in s for s in segments[did]))
        loose.append(any(normalized(text) in normalized(s) for s in segments[did]))
    if not hits:
        return {}
    return dict(Recall_strict=statistics.mean(hits), AllLiteralFact_strict=int(all(hits)),
                Recall_whitespace=statistics.mean(loose), AllLiteralFact_whitespace=int(all(loose)))


def verify(folder):
    frozen = read(folder / "predictions_frozen.json")
    check(frozen["status"] == "PREDICTIONS_FROZEN" and frozen["labels_read"] is False
          and frozen["questions"] == 583 and frozen["parser_sha256"] == sha(Path(__file__).with_name("parser.py")),
          "Missing prediction or parser freeze")
    for name in ("raw_predictions.jsonl", "final_answers_with_spans.jsonl", "native_ranking.jsonl",
                 "delivered_evidence.jsonl", "resolved_config.json", "request_ledger.jsonl"):
        check(name in frozen["sha256"], "Missing frozen file")
    for name, value in frozen["sha256"].items():
        check(sha(folder / name) == value, "Changed after freeze: "+name)
    check(sha(PACKAGE / "manifest.json") == MANIFEST, "Handoff changed")
    hashes = read(PACKAGE / "manifest.json")["files"]
    for name in ("queries.jsonl", "documents.jsonl", "windows.jsonl"):
        check(sha(RUN / "input" / name) == hashes["data/temporal305/"+name]["sha256"], name)
    for name in ("score_answers.py", "return_template.json"):
        check(sha(PACKAGE / name) == hashes[name]["sha256"], name)
    questions = by_id(RUN / "input/queries.jsonl")
    raw, final, native, sent = [by_id(folder / (name+".jsonl")) for name in
                                ("raw_predictions", "final_answers_with_spans",
                                 "native_ranking", "delivered_evidence")]
    check(questions.keys() == raw.keys() == final.keys() == native.keys() == sent.keys(), "Query IDs")
    for qid, item in raw.items():
        ans = final[qid]
        text = item["raw_response"]
        check(item["question"] == questions[qid]["question"] and text == ans["raw_response"]
              and ans["raw_response_id"] == item["raw_response_id"], "Response mismatch")
        if item["status"] == "SUCCESS":
            check(all(ans[k] == v for k, v in parse(item["question"], text).items()), "Parser replay mismatch")
        else:
            check(not ans["final_answer"] and ans["status"] in ("NOT_SENT", "FAILED"), "Invalid failure")
        if ans["final_answer"]:
            check(text[ans["start"]:ans["end"]] == ans["final_answer"], "Span mismatch")
    return frozen, hashes, raw, native, sent


def evaluate(folder):
    frozen, hashes, raw, native, sent = verify(folder)
    if (folder / "run_manifest.json").exists():
        previous = read(folder / "run_manifest.json")
        if previous.get("scored"):
            for name, value in previous["scores_sha256"].items():
                check(sha(folder / name) == value, "Previous scores changed")
            print("Already scored:", folder)
            return
    spec = importlib.util.spec_from_file_location("handoff_score", PACKAGE / "score_answers.py")
    scorer = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(scorer)
    label = "evaluation/temporal583_labels.jsonl"
    check(sha(PACKAGE / label) == hashes[label]["sha256"], "Label checksum")
    labels = by_id(PACKAGE / label)
    check(labels.keys() == raw.keys(), "Label IDs mismatch")
    docs = {r["document_id"]: r["text"] for r in scorer.read_jsonl(RUN / "input/documents.jsonl")}
    scores = scorer.score(PACKAGE, "Temporal583", folder / "final_answers_with_spans.jsonl")
    groups = {"Native": list(doc_scores([], {"example"})), "Delivered": list(doc_scores([], {"example"})),
              "Literal": ["Recall_strict", "AllLiteralFact_strict", "Recall_whitespace", "AllLiteralFact_whitespace"]}
    rows = []
    for ans in scores["per_question"]:
        qid = str(ans["query_id"])
        ref = labels[qid]
        refs = set(ref["reference_document_ids"])
        prediction = raw[qid]
        response = prediction["raw_response"] if prediction["status"] == "SUCCESS" else ""
        diagnostic = scorer.common_score(response, ref["answer"])
        row = dict(**ans, question=prediction["question"], raw_response_id=prediction["raw_response_id"],
                   **{"full_response_"+key: value for key, value in diagnostic.items()})
        for key, item in (("Native", native[qid]), ("Delivered", sent[qid])):
            metrics = doc_scores(item["document_ids"], refs) if item["status"] == "KNOWN" and refs else {}
            row.update({key+"_"+k: metrics.get(k) for k in groups[key]})
        facts = literal(ref.get("evidence", []), refs, sent[qid]["evidence"], docs) if sent[qid]["status"] == "KNOWN" else {}
        row.update({"Literal_"+k: facts.get(k) for k in groups["Literal"]})
        rows.append(row)
    scores.update(scorer_sha256=sha(PACKAGE / "score_answers.py"),
                  full_response_diagnostic_percent={
                      k: 100*statistics.mean(row["full_response_"+k] for row in rows) for k in METRICS})
    retrieval = dict(denominator=583, units="unique documents, first occurrence; fractions",
                     unknown_policy="Null full mean if unknown. Valid-only mean and fixed-denominator lower bound shown.",
                     unavailable=["sentence precision/F1", "semantic support", "temporal constraint accuracy"])
    for key, fields in groups.items():
        valid = [row for row in rows if row[key+"_"+fields[0]] is not None]
        means = {k: statistics.mean(row[key+"_"+k] for row in valid) if valid else None for k in fields}
        retrieval[key] = dict(valid=len(valid), unknown=583-len(valid), valid_only_mean=means,
                              full_mean=means if len(valid) == 583 else None,
                              lower_bound_583={k: sum(row[key+"_"+k] for row in valid)/583 for k in fields})
    with (folder / "per_question_scores.csv").open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    save(folder / "scores.json", scores)
    save(folder / "retrieval_metrics.json", retrieval)
    required = read(PACKAGE / "return_template.json")["required_per_run"]
    check(all((folder / name).is_file() for name in required), "Incomplete return package")
    outputs = ("per_question_scores.csv", "scores.json", "retrieval_metrics.json")
    status = "SCORED_WITH_FAILURES" if any(r["status"] != "SUCCESS" for r in raw.values()) else "SCORED"
    save(folder / "run_manifest.json", {**frozen, "status": status, "labels_read": True,
         "labels_read_during_qa": False, "scored": True, "ended": time.time(),
         "scores_sha256": {n: sha(folder / n) for n in outputs}, "required_per_run": required})
    print(status, folder, scores["Common_percent"])


if __name__ == "__main__":
    def offline(event, args):
        if event == "socket.connect":
            raise PermissionError("Offline scoring only")
    sys.addaudithook(offline)
    with FileLock(RUN / "45123b6353a77354/qa.lock", timeout=0):
        folders = sorted((ROOT / "results").glob("TG-RAG_Temporal583_QA_*"))
        check(folders, "No QA predictions available")
        evaluate(folders[-1])
