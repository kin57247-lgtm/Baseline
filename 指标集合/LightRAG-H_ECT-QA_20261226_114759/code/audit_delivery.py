"""Offline integrity and usage reconciliation. Uses only Python 3.11+."""
import argparse
from collections import Counter
from pathlib import Path
import json
import hashlib

root = Path(__file__).resolve().parents[1]


def check(value, message):
    if not value:
        raise ValueError(message)


def read(name):
    return json.loads((root / name).read_bytes())


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def manifest(name):
    return dict(line.split("  ", 1)[::-1] for line in (root / name).read_text("utf8").splitlines())


def attempts():
    for folder in ("ledger/build", "ledger"):
        for p in sorted((root / folder / "requests").glob("*.json")):
            r = read(p)
            body = json.dumps(r["request"], ensure_ascii=False, sort_keys=True).encode()
            check(hashlib.sha256(body).hexdigest() == r["request_sha256"], p)
            group = r.get("operation", r["stage"])
            if "retry_round_attempt" in r:
                group = "retry347"
            ref = p.relative_to(root).as_posix()
            history = root / folder / "retries" / (p.stem + ".jsonl")
            if history.is_file():
                yield group, ref, r["previous_status"], r.get("original_receipt")
                for i, line in enumerate(history.read_bytes().splitlines(), 1):
                    item = json.loads(line)
                    check(item["request_id"] == p.stem and item["retry_attempt"] == i, history)
                    yield group, history.relative_to(root).as_posix()+f"#{i}", item["status"], item.get("receipt")
                check(item["receipt"] == r["receipt"], history)
            else:
                yield group, ref, r["status"], r.get("receipt")


def usage():
    groups = {}
    for group, ref, status, receipt in attempts():
        data = receipt if isinstance(receipt, dict) else {}
        u = data.get("usage") or {}
        for key in (group, "total"):
            row = groups.setdefault(key, dict(attempts=0, statuses=Counter(), input_tokens=0,
                                             output_tokens=0, missing_usage=0, cost=None))
            row["attempts"] += 1
            row["statuses"][status] += 1
            if u.get("prompt_tokens") is None or u.get("completion_tokens") is None:
                row["missing_usage"] += 1
            else:
                row["input_tokens"] += u["prompt_tokens"]
                row["output_tokens"] += u["completion_tokens"]
    check(groups["total"]["attempts"] == 2759, groups)
    return groups


def verify():
    files = manifest("checksums.sha256")
    paths = {p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_file()}
    check(set(files) == paths - {"checksums.sha256"}, "Unexpected or absent files")
    for ref, digest in files.items():
        check(sha(root / ref) == digest, ref)
    print("SHA256 OK", len(files), flush=True)
    merged = manifest("history/retry347/checksums.sha256")
    for ref, digest in merged.items():
        local = "history/retry347/run.json" if ref == "run.json" else ref
        check(files.get(local) == digest, ref)
    check(read("ledger/stage_usage.json") == usage(), "Usage mismatch")
    graph = read("provenance/shared_graph/build_manifest.json")
    check(graph["ready_for_shared_query"] and graph["graph_id"] == read("run.json")["graph_id"], "Graph")
    for f, digest in graph["files"].items():
        check(files["provenance/shared_graph/storage/ect384/" + f] == digest, f)
    original = manifest("history/full/checksums.sha256")
    old = next((root / "history/full").glob("*_record_347.json"))
    check(sha(old) == original["records/" + old.name], "Original record")
    initial = hashlib.sha256()
    refs = set()
    retry = read("history/retry347/run.json")["run_id"]
    with (root / "results.jsonl").open("rb") as stream:
        for i, line in enumerate(stream):
            r = json.loads(line)
            check(r["query_id"] == f"ectqa:local:base:{i}" and r["status"] == "OK", i)
            rec = read(f"records/{retry}_record_{i}.json")
            check(rec["result"] == r, i)
            if i == 347:
                before = read(old)["result"]
                check(before["status"] == "NO_RECEIPT" and before["context_sha256"] == r["context_sha256"], i)
                line = (json.dumps(before, ensure_ascii=False, sort_keys=True) + "\n").encode()
            initial.update(line)
            for stage, calls in r["requests"].items():
                for path in calls:
                    check(files[path] == rec["receipts"][path], path)
                    refs.add(path)
                a = read(calls[-1])
                check(a["stage"] == stage and a["item"] == r["query_id"] and a["status"] == "OK", i)
                if stage == "answer":
                    check(a["receipt"]["choices"][0]["message"]["content"] == r["raw_response"]
                          and r["ledger_ref"] == calls[-1]
                          and r["answer_context"] in a["request"]["messages"][0]["content"]
                          and read(r["trace_ref"])["delivered"]["request_id"] == a["request_id"], i)
            check(r["delivered"] and all(x["sources"] for x in r["delivered"]), i)
    check(i == 655 and len(refs) == 1343 and initial.hexdigest() == original["results.jsonl"], "Lineage")
    print("PASS 656 results / 655 unchanged / 1343 online attempts / 1416 build attempts")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--usage", action="store_true")
    if parser.parse_args().usage:
        print(json.dumps(usage(), indent=2))
    else:
        verify()
