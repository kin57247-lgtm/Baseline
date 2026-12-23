"""Verify frozen predictions, then score offline. Only this process can open labels."""
import argparse
import csv
import json
import runpy
import statistics
import sys
import time
from pathlib import Path

from filelock import FileLock
from temporal583.materials import ROOT, MANIFEST, check, read, save, sha
from tgqa.score import doc_scores
from . import answers

BASE = ROOT / "runs/complextr329/6425000a5400dced"
PACKAGE = ROOT.parent / "Temporal583_ComplexTR329_基线补实验交接_20261207"
LABEL = "evaluation/complextr329_labels.jsonl"
N = 329


def offline(event, args):
    if event in ("socket.connect", "socket.getaddrinfo"):
        raise PermissionError("Offline scoring only")


def by_id(path):
    with path.open(encoding="utf-8-sig") as stream:
        rows = [json.loads(line) for line in stream]
    data = {str(x["query_id"]): x for x in rows}
    check(len(data) == len(rows) == N, "Wrong count or duplicate ID: " + path.name)
    return data


def verify(folder, queries):
    frozen = read(folder / "predictions_frozen.json")
    check(
        frozen["status"] == "PREDICTIONS_FROZEN"
        and frozen["labels_read"] is False
        and frozen["freeze"] == BASE.name
        and frozen["dataset"] == "ComplexTR329"
        and frozen["questions"] == N,
        "Predictions not frozen",
    )
    check(
        frozen["parser_sha256"] == sha(Path(answers.__file__)) == sha(folder / "parser_snapshot.py"),
        "Parser changed",
    )
    needed = {
        "raw_predictions.jsonl",
        "final_answers_with_spans.jsonl",
        "native_ranking.jsonl",
        "delivered_evidence.jsonl",
        "request_ledger.jsonl",
        "resolved_config.json",
        "raw_frozen.json",
    }
    check(needed <= frozen["sha256"].keys(), "Missing freeze entries")
    for name, h in frozen["sha256"].items():
        check(Path(name).name == name and sha(folder / name) == h, "Changed output: " + name)
    cfg = read(folder / "resolved_config.json")
    check(cfg["parser_sha256"] == frozen["parser_sha256"], "Parser binding changed")
    for name in ("complextr329/score.py", "tgqa/score.py", "temporal583/materials.py"):
        check(sha(ROOT / name) == cfg["source_sha256"][name], "Scoring source changed: " + name)
    raw_lock = read(folder / "raw_frozen.json")
    check(
        raw_lock["labels_read"] is False
        and raw_lock["frozen_at"] <= frozen["frozen_at"]
        and all(frozen["sha256"].get(k) == v for k, v in raw_lock["sha256"].items()),
        "Raw freeze drift",
    )
    raw, final, native, sent = [
        by_id(folder / (name + ".jsonl"))
        for name in (
            "raw_predictions",
            "final_answers_with_spans",
            "native_ranking",
            "delivered_evidence",
        )
    ]
    check(raw.keys() == queries.keys() == final.keys() == native.keys() == sent.keys(), "ID mismatch")
    for i, x in raw.items():
        check(
            x["question"] == queries[i]["question"] and answers.answer(x) == final[i],
            "Replay mismatch " + i,
        )
        for key, lo, hi in (
            ("final_answer", "start", "end"),
            ("abstention_text", "abstention_start", "abstention_end"),
        ):
            if final[i].get(key):
                a, b = final[i][lo], final[i][hi]
                check(
                    0 <= a < b <= len(x["raw_response"]) and x["raw_response"][a:b] == final[i][key],
                    "Invalid span " + i,
                )
    return frozen, raw, final, native, sent


def summarize_docs(rows):
    result = {}
    for source in ("Native", "Delivered"):
        prefix = source + "_context_"
        keys = [k for k in rows[0] if k.startswith(prefix)]
        valid = [x for x in rows if x[prefix + "R"] is not None]
        means = {k[len(prefix) :]: statistics.mean(x[k] for x in valid) if valid else None for k in keys}
        result[source] = dict(
            valid=len(valid),
            unknown=N - len(valid),
            full_mean=means if len(valid) == N else None,
            valid_only_mean=means,
            lower_bound_329={k[len(prefix) :]: sum(x[k] for x in valid) / N for k in keys},
        )
    return dict(
        denominator=N,
        scope="Context-document diagnostics only. Unique documents, fractions.",
        unavailable=[
            "sentence precision/recall/F1",
            "all necessary facts",
            "semantic chains",
            "temporal constraint accuracy",
        ],
        **result
    )


def calculate(folder, package, raw, final, native, sent):
    import pandas as pd

    scorer = runpy.run_path(str(package / "score_answers.py"))
    labels = by_id(package / LABEL)
    check(
        labels.keys() == raw.keys()
        and all(
            len(v["reference_document_ids"]) == 1 and v["answer"] == v["original_reference_answers"][0]
            for v in labels.values()
        ),
        "Wrong released scalar or context",
    )
    multi = {i for i, x in labels.items() if len(x["original_reference_answers"]) > 1}
    check(len(multi) == 70, "Wrong multi-answer subset")
    scores = scorer["score"](package, "ComplexTR329", folder / "final_answers_with_spans.jsonl")
    evaluator = runpy.run_path(str(package / "native_dyg_evaluate.py"))["Evaluator"]()
    frame = pd.DataFrame(
        {
            "answer": [x["answer"] for x in labels.values()],
            "output": [final[i]["final_answer"] for i in labels],
        }
    )
    metrics, frame = evaluator.short_eval(frame)
    check(metrics == scores["DyG_native_percent"], "Native evaluator mismatch")
    full_metrics, full_frame = evaluator.short_eval(
        pd.DataFrame(
            {
                "answer": [x["answer"] for x in labels.values()],
                "output": [raw[i]["raw_response"] for i in labels],
            }
        )
    )
    scores["full_response_DyG_native_diagnostic_percent"] = full_metrics
    frame_ids = list(labels)
    rows = []
    for j, ans in enumerate(scores["per_question"]):
        i = ans["query_id"]
        check(i == frame_ids[j], "Scorer changed question order")
        label = labels[i]
        row = dict(
            **ans,
            question=raw[i]["question"],
            raw_response_id=raw[i]["raw_response_id"],
            start=final[i]["start"],
            end=final[i]["end"],
            rule=final[i]["rule"],
            original_reference_count=len(label["original_reference_answers"])
        )
        diag = scorer["common_score"](raw[i]["raw_response"], label["answer"])
        row.update({"full_response_" + k: v for k, v in diag.items()})
        for k in ("accuracy", "f1", "precision", "recall", "em"):
            row["DyG_native_" + k] = float(frame.iloc[j][k])
            row["full_response_DyG_native_" + k] = float(full_frame.iloc[j][k])
        refs = set(label["reference_document_ids"])
        for source, record in (("Native", native[i]), ("Delivered", sent[i])):
            for k, value in doc_scores(record["document_ids"], refs).items():
                name = "coverage" if k == "AllDoc" else k
                row[source + "_context_" + name] = value if record["status"] == "KNOWN" else None
        rows.append(row)
    scores["multi_answer_subset"] = dict(
        denominator=70,
        OriginalReference_percent={
            k: 100 * statistics.mean(r[k] for r in rows if r["query_id"] in multi)
            for k in ("OriginalReference_ANY", "OriginalReference_ALL", "OriginalReference_coverage")
        },
    )
    scores["full_response_diagnostic_percent"] = {
        k: 100 * statistics.mean(r["full_response_" + k] for r in rows) for k in scores["Common_percent"]
    }
    scores["scorer_sha256"] = {
        name: sha(package / name) for name in ("score_answers.py", "native_dyg_evaluate.py")
    }
    scores[
        "note"
    ] = "Released scalar primary. Full-response literal matches are diagnostic only. Native Multiple Paragraphs responses vary in length."
    return scores, rows, summarize_docs(rows)


def write_results(folder, scores, rows, retrieval):
    files = ("scores.json", "per_question_scores.csv", "retrieval_metrics.json")
    save(folder / "scores.json.tmp", scores)
    save(folder / "retrieval_metrics.json.tmp", retrieval)
    with (folder / "per_question_scores.csv.tmp").open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    for name in files:
        temp = folder / (name + ".tmp")
        if (folder / name).exists():
            check(sha(temp) == sha(folder / name), "Refuse to overwrite a different score")
            temp.unlink()
        else:
            temp.rename(folder / name)
    return {name: sha(folder / name) for name in files}


def evaluate(folder):
    check(sha(PACKAGE / "manifest.json") == MANIFEST, "Handoff manifest changed")
    records = read(PACKAGE / "manifest.json")["files"]
    for name in ("score_answers.py", "native_dyg_evaluate.py", "return_template.json"):
        check(sha(PACKAGE / name) == records[name]["sha256"], name)
    path = BASE / "input/queries.jsonl"
    check(sha(path) == records["data/complextr112/queries.jsonl"]["sha256"], "Question file changed")
    frozen, raw, final, native, sent = verify(folder, by_id(path))
    state = folder / "run_manifest.json"
    old = read(state)
    if old.get("scored"):
        for name, h in old["scores_sha256"].items():
            check(sha(folder / name) == h, "Scores changed")
        print("Already scored", folder)
        return
    # The first access to evaluation data is strictly after the replay checks above.
    check(sha(PACKAGE / LABEL) == records[LABEL]["sha256"], "Label checksum mismatch")
    scores, rows, retrieval = calculate(folder, PACKAGE, raw, final, native, sent)
    hashes = write_results(folder, scores, rows, retrieval)
    required = read(PACKAGE / "return_template.json")["required_per_run"]
    check(all((folder / n).is_file() for n in required), "Missing handoff files")
    result = dict(
        frozen,
        status="SCORED",
        scored=True,
        labels_read_during_qa=False,
        labels_read_during_scoring=True,
        scores_sha256=hashes,
        required_per_run=required,
        ended=time.time(),
        label_sha256=records[LABEL]["sha256"],
        prediction_freeze_sha256=sha(folder / "predictions_frozen.json"),
    )
    result.pop("labels_read")
    save(folder / "run_manifest.tmp", result)
    (folder / "run_manifest.tmp").replace(state)
    print(
        "SCORED",
        folder,
        json.dumps(
            {
                k: scores[k]
                for k in (
                    "denominator",
                    "Common_percent",
                    "Common_correct_contains_gold",
                    "DyG_native_percent",
                    "OriginalReference_percent",
                    "multi_answer_subset",
                )
            },
            ensure_ascii=False,
        ),
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--score", action="store_true", required=True)
    parser.parse_args()
    sys.addaudithook(offline)
    with FileLock(BASE / "qa.lock", timeout=0):
        runs = sorted((ROOT / "results").glob("TG-RAG_ComplexTR329_QA_*"))
        check(
            runs and (runs[-1] / "predictions_frozen.json").is_file(),
            "No frozen predictions. Finish QA first.",
        )
        evaluate(runs[-1])


if __name__ == "__main__":
    main()
