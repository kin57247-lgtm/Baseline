"""Read-only verification of the TH-RAG delivery archive. Python 3.10+."""
import sys, json, hashlib, zipfile
from collections import Counter
from pathlib import Path


def sha(b):
    return hashlib.sha256(b).hexdigest()


def digest(x):
    return sha(json.dumps(x, ensure_ascii=False, sort_keys=True, allow_nan=False).encode())


def audit(z):
    if not __debug__:
        raise RuntimeError("Run without -O")
    files = z.namelist()
    assert len(set(files)) == len(files)
    pre = next(
        n[:-8]
        for n in files
        if n.startswith("ect__TH-RAG/") and n.endswith("/run.json") and n.count("/") == 2
    )

    def get(n):
        return z.read(pre + n)

    def obj(n):
        return json.loads(get(n))

    def rows(n):
        with z.open(pre + n) as f:
            for line in f:
                yield json.loads(line)

    run = obj("run.json")
    b = obj("provenance/build_run.json")
    assert run["phase"] == "verified" and run["processed"] == 656
    assert run["result_sha256"] == sha(get("results.jsonl"))
    graph = obj(run["shared_graph"])
    assert graph["complete"] and graph["successful"] == 697 and graph["vectors"] == 16253
    for f, h in graph["files"].items():
        assert sha(get(run["shared_graph"].rsplit("/", 1)[0] + "/" + f)) == h
    for f, h in {**run["settings"]["source_sha256"], **run["retry_policy"]["scripts"]}.items():
        assert sha(get("code/" + f)) == h, f
    attempts = {a["request_id"]: a for a in rows("ledger/construction/attempts.jsonl")}
    online = {}
    fingerprints = {}
    good = Counter()
    retry_counts = Counter()
    errors = Counter()
    for base, count in (("ledger/construction/", 706), ("ledger/", 7057)):
        seen = set()
        for c in rows(base + "request_ledger.jsonl"):
            rid = c["request_id"]
            assert rid not in seen
            seen.add(rid)
            raw = get(base + c["record"])
            r = json.loads(raw)
            req = r["request"]
            h = digest(req)
            assert all(
                c[k] == r[k]
                for k in ["item", "request_id", "branch", "stage", "status", "http_status", "fingerprint"]
            )
            stage = r["stage"]
            if stage == "build":
                a = attempts[rid]
                assert a["request_sha256"] == h and a["receipt_file_sha256"] == sha(raw)
                k = (
                    "build_parameters"
                    if req["model"] == "glm-5.3-flash"
                    else "permitted_refusal_parameters"
                )
                params = b["settings"][k]
            else:
                params = run["settings"]["parameters"][stage]
                assert h == c["request_sha256"] and digest([run["dependency"], req]) == r["fingerprint"]
                assert rid == digest([r["item"], stage, r["branch"]])
                online[rid] = c
                branch = r["branch"]
                n = 0
                if isinstance(branch, dict):
                    n = branch["retry_502"]
                    branch = branch["original_branch"]
                    assert 1 <= n <= 10
                    retry_counts[n] += 1
                fingerprints[(r["item"], stage, branch, n)] = (h, r["http_status"])
            assert dict(req, messages=[]) == params, (stage, rid)
            if r["status"] == "OK":
                good[stage] += 1
                assert r["http_status"] == 200
            else:
                errors[stage] += 1
                assert r["http_status"] == (400 if stage == "build" else 502)
        assert len(seen) == count
    for (q, s, key, n), (h, status) in fingerprints.items():
        if n:
            assert fingerprints[(q, s, key, n - 1)] == (h, 502)
    units = Counter()
    topics = Counter()
    subs = Counter()
    flags = Counter()
    validated = set()
    examples = {}
    for i, r in enumerate(rows("results.jsonl")):
        qid = r["query_id"]
        assert qid == f"ectqa:local:base:{i}"
        rec = obj(r["ledger_ref"])
        trace = get(r["trace_ref"])
        assert (
            rec["result"] == r and rec["result_sha256"] == digest(r) and rec["trace_sha256"] == sha(trace)
        )
        tr = json.loads(trace)
        t = tr["retrieval"]
        topics[len(t["topics"])] += 1
        subs.update(len(v) for v in t["subtopics"].values())
        assert r["delivery_confirmed"] and r["retrieval_status"] == "OK"
        assert r["status"] in ("OK", "ABSTAIN") and r["answer"] == r["raw_response"]
        assert (
            not tr["capacity_rejection"]
            and tr["evidence_tokens"] <= 65536
            and tr["request_tokens"] <= 81920
        )
        assert [v["unit_id"] for v in r["delivered"] if v["kind"] == "chunk"] == t["chunks"]
        assert len(t["chunks"]) == 5 and len(r["ranked"]) == len(t["edges"]) <= 30
        assert [v["unit_id"] for v in r["delivered"] if v["kind"] == "edge"] == [
            v["unit_id"] for v in r["ranked"]
        ]
        assert all(v["sources"] for v in r["ranked"] + r["delivered"])
        units[len(r["ranked"])] += 1
        flags[r["status"]] += 1
        answers = 0
        for ref in rec["calls"]:
            rid = ref["request_id"]
            c = online[rid]
            assert c["status"] == "OK" and c["item"] == qid and c["request_sha256"] == ref["request_sha256"]
            assert ref["record"] == "ledger/" + c["record"] and rid not in validated
            validated.add(rid)
            raw = get(ref["record"])
            assert sha(raw) == ref["file_sha256"]
            if ref["stage"] == "answer":
                ans = json.loads(raw)
                answers += 1
                assert ans["receipt"]["choices"][0]["message"]["content"] == r["raw_response"]
                pos = r["context_position"]
                msg = ans["request"]["messages"][pos["message_index"]]["content"]
                assert msg[pos["start"] : pos["end"]] == r["answer_context"]
                assert r["question"] in msg and sha(r["answer_context"].encode()) == r["context_sha256"]
        assert answers == 1
        if i in (0, 4, 9, 221, 555) or (
            "multiple_sources" not in examples and any(len(x["sources"]) > 1 for x in r["ranked"])
        ):
            k = str(i) if i in (0, 4, 9, 221, 555) else "multiple_sources"
            examples[k] = dict(
                query_id=qid,
                status=r["status"],
                ranked=len(r["ranked"]),
                delivery=len(r["delivered"]),
                multiple_sources=sum(len(u["sources"]) > 1 for u in r["ranked"]),
                trace=r["trace_ref"],
            )
    assert flags == {"ABSTAIN": 173, "OK": 483} and len(validated) == 6698
    return dict(
        answer_context_and_receipt_matches=sum(flags.values()),
        status=flags,
        successful_requests=good,
        errors=errors,
        successful_online_calls_referenced=len(validated),
        http502_retries=retry_counts,
        ranked_edge_count=units,
        topics_selected=topics,
        subtopics_per_topic=subs,
        empty_retrieval=0,
        budget_rejection=0,
        missing_source=0,
        examples=examples,
    )


def verify(z):
    manifest = {
        name: h for h, name in (l.split("  ", 1) for l in z.read("SHA256SUMS.txt").decode().splitlines())
    }
    assert set(z.namelist()) == set(manifest) | {"SHA256SUMS.txt"}
    for name, h in manifest.items():
        assert sha(z.read(name)) == h, name
    summary = audit(z)
    print("Verified", len(manifest), "files")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    with zipfile.ZipFile(Path(sys.argv[1])) as z:
        verify(z)
