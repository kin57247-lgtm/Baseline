"""Offline verification. Use --handoff PATH for an optional score replay and --graph PATH for the supplement."""
import argparse, collections, csv, hashlib, json, math, sys, runpy
from pathlib import Path

sys.dont_write_bytecode = True


def offline(event, args):
    if event in ("socket.connect", "socket.getaddrinfo"):
        raise PermissionError("Offline only")


sys.addaudithook(offline)
root = Path(__file__).resolve().parent


def check(ok, where):
    if not ok:
        raise ValueError(str(where))


def read(p):
    return json.loads(p.read_text(encoding="utf-8-sig"))


def sha(path):
    m = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            m.update(block)
    return m.hexdigest()


def hashes(base, entries):
    for name, digest in entries.items():
        p = (base / name).resolve()
        check(base.resolve() in p.parents and sha(p) == digest, p)


def rows(p):
    return [json.loads(x) for x in p.read_text(encoding="utf-8-sig").splitlines()]


def index(data, n=329, field="query_id"):
    d = {x[field]: x for x in data}
    check(len(d) == len(data) == n, field)
    return d


def tab(p):
    with p.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def main():
    args = argparse.ArgumentParser()
    args.add_argument("--handoff", type=Path)
    args.add_argument("--graph", type=Path)
    opts = args.parse_args()
    hashes(root, read(root / "SHA256.json"))
    meta = read(root / "delivery.json")
    prot = root / "protocol"
    check(sha(prot / "manifest.json") == meta["protocol_sha256"], "protocol")
    files = read(prot / "manifest.json")["files"]
    for p in prot.rglob("*"):
        if p.is_file() and p.name != "manifest.json":
            check(files[p.relative_to(prot).as_posix()]["sha256"] == sha(p), p)
    spec = read(prot / "return_template.json")
    data = prot / "data/complextr112"
    qs = index(rows(data / "queries.jsonl"))
    docs = index(rows(data / "documents.jsonl"), 112, "document_id")
    wins = index(rows(data / "windows.jsonl"), 160, "chunk_id")
    for w in wins.values():
        check(w["text"] == docs[w["document_id"]]["text"][w["start"] : w["end"]], w["chunk_id"])
    old, new = [root / meta[k] for k in ("original", "derived")]
    for name in (
        "raw_predictions.jsonl",
        "request_ledger.jsonl",
        "query_runtime.jsonl",
        "native_ranking.jsonl",
        "delivered_evidence.jsonl",
        "capacity_drops.jsonl",
        "construction_cost.json",
        "retrieval_metrics.json",
        "prompt_manifest.json",
    ):
        check(sha(old / name) == sha(new / name), name)
    raw = index(rows(old / "raw_predictions.jsonl"))
    check(qs.keys() == raw.keys(), "raw IDs")
    for run in (old, new):
        check(all((run / n).is_file() for n in spec["required_per_run"]), run)
        man = read(run / "run_manifest.json")
        check(man["status"] == "SCORED" and man["scored"] and man["questions"] == 329, run)
        hashes(run, {**man["sha256"], **man.get("scores_sha256", {})})
        freeze = read(run / "predictions_frozen.json")
        check(freeze["labels_read"] is False and freeze["frozen_at"] <= man["ended"], "freeze")
        check(sha(run / "predictions_frozen.json") == man["prediction_freeze_sha256"], "freeze hash")
        hashes(run, freeze["sha256"])
        check(sha(run / "parser_snapshot.py") == man["parser_sha256"] == freeze["parser_sha256"], "parser")
        answers = index(rows(run / "final_answers_with_spans.jsonl"))
        s = read(run / "scores.json")
        per = index(tab(run / "per_question_scores.csv"))
        sc = index(s["per_question"])
        check(qs.keys() == answers.keys() == per.keys() == sc.keys(), "IDs")
        check(
            s["denominator"] == 329
            and s["statuses"] == collections.Counter(x["status"] for x in answers.values()),
            "denominator",
        )
        for k, r in answers.items():
            check(set(spec["final_answer_fields"]) <= r.keys(), k)
            t = raw[k]["raw_response"]
            check(
                qs[k]["question"] == raw[k]["question"] == per[k]["question"]
                and r["raw_response"] == t
                and r["raw_response_id"] == raw[k]["raw_response_id"],
                k,
            )
            check(
                r["status"] == per[k]["status"] == sc[k]["status"]
                and r["final_answer"] == per[k]["final_answer"] == sc[k]["final_answer"],
                k,
            )
            check(bool(r["final_answer"]) == (r["status"] == "PARSED"), k)
            for field, a, b in [
                ("final_answer", "start", "end"),
                ("abstention_text", "abstention_start", "abstention_end"),
            ]:
                if r.get(field):
                    check(0 <= r[a] < r[b] <= len(t) and t[r[a] : r[b]] == r[field], k)
        for key, v in s["Common_percent"].items():
            check(math.isclose(v, 100 * sum(float(x[key]) for x in per.values()) / 329), key)
        check(
            s["Common_correct_contains_gold"] == sum(int(x["Accuracy_contains_gold"]) for x in per.values()),
            "hits",
        )
        check(
            {r["query_id"] for r in rows(run / "failures.jsonl")}
            == {k for k, r in answers.items() if r["status"] != "PARSED"},
            "failures",
        )
        print(
            "PASS",
            run.name,
            len(spec["required_per_run"]),
            "required files, 329 IDs, hits",
            s["Common_correct_contains_gold"],
        )
    check(
        sha(old / "run_manifest.json") == read(new / "run_manifest.json")["original_manifest_sha256"],
        "parent binding",
    )
    hashes(old, read(old / "raw_frozen.json")["sha256"])
    config = read(old / "resolved_config.json")
    expected = read(prot / "baseline_config.json")["methods"]["TG-RAG"]
    check(config["method_config"] == expected, "configuration")
    params = config["query_param"]
    for k in [
        "mode",
        "top_k",
        "seed_node_method",
        "sub_graph",
        "mix_relation",
        "local_max_token_for_text_unit",
        "local_max_token_for_local_context",
        "local_max_token_for_community_report",
        "use_enhanced_retrieval",
        "response_type",
    ]:
        check(params[k] == expected[k], k)
    prompts = read(old / "prompt_manifest.json")
    check(
        all(
            set(spec["prompt_manifest_fields"]) <= r.keys() and r["official_commit"] == expected["commit"]
            for r in prompts
        ),
        "prompt",
    )
    keys = {r["role"]: r["template_sha256"] for r in prompts}
    calls = index(rows(old / "request_ledger.jsonl"), 1929, "id")
    build = {r["attempt_id"]: r for r in calls.values() if r["stage"] == "build"}
    check(len(build) == 944, "build count")
    for r in calls.values():
        b = r["body"]
        check(
            keys[r["template"]] == r["template_sha256"]
            and b["reasoning_effort"] == "low"
            and b["n"] == 1
            and b["stream"] is False
            and b["messages"],
            "request",
        )
        check(r["retry_number"] == 0 and "temperature" not in b and "top_p" not in b, "wire")
        if r["stage"] == "online" or r.get("parent"):
            cap = (
                32768
                if r["template"] in ("extract_timestamp_in_query", "extract_temporal_hierarchy")
                else 65536
            )
            check(
                b["model"] == "gpt-5.6-terra"
                and b["max_completion_tokens"] == cap
                and not {"max_tokens", "thinking"} & b.keys(),
                "Terra",
            )
        else:
            check(
                b["model"] == "glm-5.3-flash"
                and b["max_tokens"] == 65536
                and b["thinking"]["type"] == "enabled",
                "Flash",
            )
        if r.get("parent"):
            prev = build[r["parent"]]
            check(
                json.loads(prev["receipt"])["error"]["code"] == "1301"
                and prev["body"]["messages"] == b["messages"],
                "fallback",
            )
    requests = [rid for x in raw.values() for rid in x["request_ids"]]
    check(
        len(set(requests)) == len(requests) == 985
        and set(requests) == {k for k, r in calls.items() if r["stage"] == "online"},
        "linked requests",
    )
    rt, native, sent, cap = [
        index(rows(old / (n + ".jsonl")))
        for n in ("query_runtime", "native_ranking", "delivered_evidence", "capacity_drops")
    ]
    for k, r in raw.items():
        check(
            params == rt[k]["query_param"] and all(calls[rid]["query_id"] == k for rid in r["request_ids"]), k
        )
        d = sent[k]
        if d["sent"]:
            rpc = calls[d["request_id"]]
            check(
                rpc["template"] == "local_rag_response"
                and rpc["id"] == r["raw_response_id"]
                and d["context"] in rpc["body"]["messages"][0]["content"]
                and rpc["body"]["messages"][-1]["content"] == r["question"],
                k,
            )
            if r["status"] == "SUCCESS":
                check(json.loads(rpc["receipt"])["choices"][0]["message"]["content"] == r["raw_response"], k)
        for x in d["evidence"]:
            check(
                x["text"]
                == wins[x["window_id"]]["text"]
                == d["context"][x["context_start"] : x["context_end"]],
                k,
            )
        ranks = native[k]["native_source_ranking"]
        for i, x in enumerate(ranks, 1):
            check(
                i == x["rank"]
                and all(x[f] == wins[x["window_id"]][f] for f in ("document_id", "start", "end")),
                k,
            )
        for obj, items in [(native[k], ranks), (d, d["evidence"])]:
            check(obj["document_ids"] == list(dict.fromkeys(x["document_id"] for x in items)), k)
        check(cap[k]["selected"] == [x["window_id"] for x in d["evidence"]], k)
    print("PASS 112 documents, 160 windows, 329 runtime parameters, 944 build + 985 online requests")
    if opts.graph:
        g = opts.graph
        hashes(g, read(g / "SHA256.json"))
        hashes(g / "graph", config["build"]["graph_sha256"])
        check(
            sha(g / "build/requests.sqlite3") == config["ledger_sha256"]
            and read(g / "build/complete.json") == config["build"],
            "graph",
        )
        print("PASS graph supplement")
    if opts.handoff:
        h = opts.handoff.resolve()
        check(sha(h / "manifest.json") == meta["protocol_sha256"], "handoff")
        label = "evaluation/complextr329_labels.jsonl"
        check(
            sha(h / label) == files[label]["sha256"]
            and sha(h / "native_dyg_evaluate.py") == files["native_dyg_evaluate.py"]["sha256"],
            "references",
        )
        fn = runpy.run_path(str(prot / "score_answers.py"))["score"]
        for run in (old, new):
            reeval = fn(h, "ComplexTR329", run / "final_answers_with_spans.jsonl")
            saved = read(run / "scores.json")
            for k, v in reeval.items():
                check(v == saved[k], k)
        print("PASS official offline rescore, both versions")


if __name__ == "__main__":
    main()
