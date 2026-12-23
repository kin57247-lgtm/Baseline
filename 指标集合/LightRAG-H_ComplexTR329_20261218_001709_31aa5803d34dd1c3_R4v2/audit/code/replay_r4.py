"""Offline, two-step R4 replay. Freeze all methods before reading evaluation labels."""
import argparse
import shutil
from pathlib import Path
from datetime import datetime
from collections import Counter
from . import evaluate as ev, ledger as log

ROOT = log.ROOT.parent
RUN = "LightRAG-H_ComplexTR329_full_20261218_001709"
PRIMARY = "LightRAG-H"
ORIGINAL = log.RUN / "handoff" / "LightRAG-H_ComplexTR329_20261218_001709_31aa5803d34dd1c3"
WORK = log.RUN / "replay" / ev.VERSION
SOURCES = {
    PRIMARY: f"LightRAG-H/results/{RUN}/{RUN}_raw_predictions.jsonl",
    "TH-RAG": "TH-RAG/results/ComplexTR329/raw_predictions.jsonl",
    "TG-RAG": "TG-RAG/results/TG-RAG_ComplexTR329_QA_20261223_164203/raw_predictions.jsonl",
    "GraphRAG-L": "GraphRAG-L_ComplexTR329/delivery/GraphRAG_L_ComplexTR329_20261219/runs/GraphRAG-L_ComplexTR329_qa329_20261219_144129/raw_predictions.jsonl",
    "HyperGraphRAG": "HyperGraphRAG/results/HyperGraphRAG-ComplexTR329-delivery_20261219_202235/raw_predictions.jsonl",
    "DyG-RAG": "DyG-RAG/delivery/DyG-RAG_ComplexTR329_20261223/raw_predictions.jsonl",
}


def current() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def normalize(row: dict) -> dict:
    status = row.get("failure_status") or row.get("status", "OK")
    return dict(
        query_id=row["query_id"],
        question=row["question"],
        raw_response=row.get("raw_response") or "",
        raw_response_id=row.get("raw_response_id") or (row.get("requests") or {}).get("answer"),
        status="OK" if status in {"SUCCESS", "OK", "REPLAYED"} else status,
    )


def freeze_all() -> None:
    index = {}
    if (WORK / "frozen.json").exists():
        raise FileExistsError("Version already frozen")
    for method, path in SOURCES.items():
        source = ROOT / path
        work = WORK / method
        work.mkdir(exist_ok=True, parents=True)
        items = [normalize(r) for r in ev.jsonl(source)]
        assert len(items) == 329
        if method == PRIMARY:
            original = log.read(ORIGINAL / "audit" / "query_original" / (RUN + "_freeze.json"))
            for name in ev.SOURCES:
                f = source.parent / (RUN + "_" + name)
                assert log.checksum(f) == original["hashes"][name] == log.checksum(ORIGINAL / name)
                shutil.copyfile(f, work / name)
        else:
            log.write(work / ev.SOURCES[0], items, lines=True)
        snap = ev.freeze(work, partial=method != PRIMARY)
        manifest = ev.verify(snap)
        answers = ev.jsonl(snap / ev.FINAL)
        assert len(answers) == 329
        for a, r in zip(answers, items, strict=True):
            assert (a["query_id"], a["raw_response"], a["raw_response_id"]) == (
                r["query_id"],
                r["raw_response"],
                r["raw_response_id"],
            )
            if a["status"] == "PARSED":
                assert 0 <= a["start"] < a["end"] <= len(r["raw_response"])
                assert r["raw_response"][a["start"] : a["end"]] == a["final_answer"]
            else:
                assert a["start"] is None and a["end"] is None and a["final_answer"] == ""
        index[method] = dict(
            source=path,
            source_sha256=log.checksum(source),
            snapshot=snap.relative_to(WORK).as_posix(),
            freeze=manifest,
            statuses=Counter(a["status"] for a in answers),
        )
        print(method, index[method]["statuses"])
    assert len({v["freeze"]["hashes"]["parser.py"] for v in index.values()}) == 1
    log.write(
        WORK / "frozen.json",
        dict(
            version=ev.VERSION,
            created=current(),
            methods=index,
            unavailable={"T-GRAG": "No ComplexTR329 raw response set in workspace"},
            network_calls=0,
            model_calls=0,
        ),
    )


def score_all() -> None:
    frozen = log.read(WORK / "frozen.json")
    assert set(frozen["methods"]) == set(SOURCES)
    for k, v in frozen["methods"].items():
        assert ev.verify(WORK / v["snapshot"]) == v["freeze"]
        assert log.checksum(ROOT / v["source"]) == v["source_sha256"]
    summary = {}
    for k, v in frozen["methods"].items():
        folder = WORK / v["snapshot"]
        result = ev.score(folder)
        assert result["denominator"] == 329 and result["statuses"] == v["statuses"]
        summary[k] = {
            n: result[n]
            for n in (
                "denominator",
                "statuses",
                "Common_percent",
                "Common_correct_contains_gold",
                "DyG_native_percent",
                "OriginalReference_percent",
                "scoring_sources",
            )
        }
        summary[k]["score_sha256"] = log.checksum(folder / "scores.json")
        if k == PRIMARY:
            assert log.read(ORIGINAL / "retrieval_metrics.json") == log.read(
                folder / "retrieval_metrics.json"
            )
            print(summary[k])
    log.write(
        WORK / "replay_summary.json",
        dict(
            version=ev.VERSION,
            created=current(),
            frozen_sha256=log.checksum(WORK / "frozen.json"),
            methods=summary,
            scope="ComplexTR329 answer-only replay. Retrieval files supplied only for LightRAG-H.",
            unavailable=frozen["unavailable"],
            network_calls=0,
            model_calls=0,
        ),
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("step", choices=["freeze", "score"])
    args = cli.parse_args()
    if not __debug__:
        raise RuntimeError("Assertions must be enabled")
    (freeze_all if args.step == "freeze" else score_all)()
