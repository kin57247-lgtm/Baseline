"""Offline blind phase. Does not import the scoring module."""
import hashlib
import json
import os
import sys
import time
from pathlib import Path
from collections import Counter

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
SRC = ROOT / "results/TG-RAG_ComplexTR329_QA_20261223_164203"
OUT = ROOT / "results/TG-RAG_ComplexTR329_R4_v2_20261223"
RAW = "raw_predictions.jsonl"
FINAL = "final_answers_with_spans.jsonl"
PIN = "79a148a544946827d06a4f1e79aaa44bd164ae1e2bcf8cdbb0b80a23b8362b87"


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def lines(path):
    return [json.loads(x) for x in path.read_text(encoding="utf-8-sig").splitlines()]


def save(path, obj):
    with path.open("x", encoding="utf8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


def dump(path, rows):
    with path.open("x", encoding="utf8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def restrict(event, args):
    if event in ("socket.connect", "socket.getaddrinfo", "subprocess.Popen", "os.system"):
        raise PermissionError("offline")
    if event != "open" or not isinstance(args[0], (str, bytes)):
        return
    p = Path(os.fsdecode(args[0])).absolute()
    if p.is_relative_to(ROOT):
        if p == SRC / RAW or p in [HERE / "parser_v2.py", HERE / "freeze.py"]:
            return
        if p.is_relative_to(OUT) and p.name in (
            FINAL,
            "parser_snapshot.py",
            "freeze_snapshot.py",
            "predictions_frozen.json",
        ):
            return
        if p.parent.name == "__pycache__" and p.parent.parent == HERE:
            return
        raise PermissionError(f"Blind phase blocked: {p}")
    if "evaluation" in p.parts or "_labels" in p.name or p.name == ".env":
        raise PermissionError("label access")


def replay(answer):
    require(sha(SRC / RAW) == PIN, "raw hash")
    raw = lines(SRC / RAW)
    require(len(raw) == len({r["query_id"] for r in raw}) == 329, "IDs")
    pred = []
    for r in raw:
        item = {
            k: r[k]
            for k in ("query_id", "question", "raw_response", "raw_response_id", "status", "failure_reason")
        }
        x = answer(item)
        for value, a, b in [
            ("final_answer", "start", "end"),
            ("abstention_text", "abstention_start", "abstention_end"),
        ]:
            if x.get(value):
                require(
                    0 <= x[a] < x[b] <= len(r["raw_response"]) and x[value] == r["raw_response"][x[a] : x[b]],
                    "span",
                )
        require((x["status"] == "PARSED") == bool(x["final_answer"]), "unexpected answer")
        pred.append(x)
    return pred


def main():
    sys.addaudithook(restrict)
    from .parser_v2 import answer, VERSION

    pred = replay(answer)
    OUT.mkdir(exist_ok=False)
    for name, dest in [("parser_v2.py", "parser_snapshot.py"), ("freeze.py", "freeze_snapshot.py")]:
        (OUT / dest).write_bytes((HERE / name).read_bytes())
    dump(OUT / FINAL, pred)
    freeze = dict(
        dataset="ComplexTR329",
        method="TG-RAG",
        source=SRC.name,
        questions=len(pred),
        status="PREDICTIONS_FROZEN",
        version=VERSION,
        parser_sha256=sha(OUT / "parser_snapshot.py"),
        frozen_at=time.time(),
        labels_read=False,
        model_calls=0,
        source_raw_sha256=PIN,
        statuses=Counter(x["status"] for x in pred),
        sha256={name: sha(OUT / name) for name in [FINAL, "parser_snapshot.py", "freeze_snapshot.py"]},
    )
    save(OUT / "predictions_frozen.json", freeze)
    print(OUT, freeze["statuses"], sha(OUT / "predictions_frozen.json"))


if __name__ == "__main__":
    main()
