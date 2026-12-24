"""Offline post-run ECT Local base checks. No model, no service, no output of reference answers."""
import argparse
from collections import Counter
import gzip
import hashlib
import json
from pathlib import Path
import re
from statistics import mean
import string


def sha(b):
    return hashlib.sha256(b).hexdigest()


def rows(p):
    with p.open(encoding="utf-8-sig") as f:
        for line in f:
            yield json.loads(line)


def save(path, v):
    path.write_text(
        json.dumps(v, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf8", newline="\n"
    )


def save_rows(path, seq):
    with path.open("w", encoding="utf8", newline="\n") as f:
        for r in seq:
            f.write(json.dumps(r, ensure_ascii=False, allow_nan=False) + "\n")


def key(e):
    return e["stock_code"], str(e["year"]), e["quarter"]


def tokens(s):
    s = s.lower().translate(str.maketrans("", "", string.punctuation))
    return re.sub(r"\b(a|an|the)\b", " ", s).split()


def prf(a, b):
    shared = sum((Counter(a) & Counter(b)).values())
    return (
        shared / len(a) if a else 0,
        shared / len(b) if b else 0,
        2 * shared / (len(a) + len(b)) if a or b else 0,
    )


def summarize(group):
    valid = [r for r in group if r["answerable"]]
    rate = lambda v: round(100 * mean(v), 6)
    stats = {
        "questions": len(group),
        "answerable": len(valid),
        "unanswerable": len(group) - len(valid),
        "status": dict(Counter(x["status"] for x in group)),
        "flagged_abstain_answerable": sum(r["status"] == "ABSTAIN" for r in valid),
        "flagged_abstain_unanswerable": sum(
            not r["answerable"] and r["status"] == "ABSTAIN" for r in group
        ),
    }
    stats["macro_pct"] = (
        {k: rate(r["metrics"][k] for r in valid) for k in valid[0]["metrics"]} if valid else None
    )
    return stats


def evaluate(run, handoff, reference, out):
    if not __debug__:
        raise RuntimeError("Verification requires assertions enabled")
    out.mkdir(parents=True, exist_ok=True)
    inp = handoff / "data/ect384"
    questions = list(rows(inp / "queries.jsonl"))
    docs = {key(x["metadata"]): x for x in rows(inp / "documents.jsonl")}
    gp = reference / "questions/local_base.jsonl"
    cp = reference / "corpus/base.jsonl.gz"
    gold = list(rows(gp))
    with gzip.open(cp, "rt", encoding="utf8") as f:
        original = {key(x): x["cleaned_content"] for x in map(json.loads, f)}
    assert len(docs) == len(original) == 384 and all(original[k] == d["text"] for k, d in docs.items())
    assert len(questions) == len(gold) == 656
    result = run / "results.jsonl"
    run_meta = json.loads((run / "run.json").read_bytes())
    assert sha(result.read_bytes()) == run_meta["result_sha256"]
    per, blind, index = [], [], []
    nrefs = 0
    for i, (q, g, p) in enumerate(zip(questions, gold, rows(result), strict=True)):
        qid = q["query_id"]
        assert (
            qid == p["query_id"] == f"ectqa:local:base:{i}"
            and g["question"] == q["question"] == p["question"]
        )
        assert p["status"] in ("OK", "ABSTAIN") and p["answer"] == p["raw_response"] and p["answer"].strip()
        assert all(u["sources"] for u in p["delivered"])
        delivered = list(dict.fromkeys(s["document_id"] for u in p["delivered"] for s in u["sources"]))
        assert delivered and p["delivery_confirmed"]
        valid = bool(g["evidence_list"])
        assert valid == (g["answer"] != "unanswerable")
        ref = set()
        for e in g["evidence_list"]:
            d = docs[key(e)]
            assert e["evidence"] and e["evidence"] in d["text"]
            ref.add(d["document_id"])
            nrefs += 1
        m = None
        if valid:
            a, b = tokens(p["raw_response"]), tokens(g["answer"])
            tp, tr, tf = prf(a, b)
            dp, dr, df = prf(delivered, ref)
            m = dict(
                raw_token_precision=tp,
                raw_token_recall=tr,
                raw_token_f1=tf,
                raw_normalized_em=float(a == b),
                doc_precision=dp,
                doc_recall=dr,
                doc_f1=df,
                doc_hit=float(dr > 0),
                all_doc=float(dr == 1),
            )
        per.append(
            dict(
                query_id=qid,
                answerable=valid,
                status=p["status"],
                question_type=g["question_type"],
                hops=g["num_hops"],
                delivered_doc_ids=delivered,
                reference_doc_count=len(ref),
                overlap_doc_count=len(ref.intersection(delivered)),
                metrics=m,
            )
        )
        blind.append(dict(question=p["question"], raw_response=p["raw_response"]))
        index.append(dict(line=i + 1, query_id=qid, raw_sha256=sha(p["raw_response"].encode())))
    total = summarize(per)
    assert total["answerable"] == 496 and total["unanswerable"] == 160
    summary = dict(
        task_id=run_meta["task_id"],
        run_id=run.name,
        results_sha256=run_meta["result_sha256"],
        reference_questions_sha256=sha(gp.read_bytes()),
        reference_corpus_sha256=sha(cp.read_bytes()),
        exact_question_matches=len(per),
        exact_document_matches=len(docs),
        evidence_text_matches=nrefs,
        status="local_post_run_recalculation",
        qa_accuracy=None,
        blind_token_f1=None,
        total=total,
        mean_distinct_documents_all=mean(len(r["delivered_doc_ids"]) for r in per),
    )
    for k in ["question_type", "hops"]:
        summary["by_" + k] = {
            str(v): summarize([r for r in per if r[k] == v]) for v in sorted({r[k] for r in per})
        }
    save(out / "offline_summary.json", summary)
    save_rows(out / "offline_per_query.jsonl", per)
    save_rows(out / "blind_input.jsonl", blind)
    save_rows(out / "line_to_query.jsonl", index)
    print(json.dumps(total))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("run", "handoff", "reference", "out"):
        parser.add_argument(arg, type=Path)
    a = parser.parse_args()
    evaluate(a.run, a.handoff, a.reference, a.out)
