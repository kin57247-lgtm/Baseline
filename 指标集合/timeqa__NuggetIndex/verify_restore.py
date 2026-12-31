"""Run without arguments to verify. --restore writes the original ledger and trace files."""
from pathlib import Path
import csv, hashlib, json, sys, sqlite3
from contextlib import closing

root = Path(__file__).resolve().parent
write = sys.argv[1:] == ["--restore"]
def sha(data):
    return hashlib.sha256(data).hexdigest()

def check(ok, path):
    if not ok:
        raise ValueError(str(path))

def lines(file):
    with file.open("rb") as stream:
        for line in stream:
            yield json.loads(line)

def manifest(file):
    return {name: digest for digest, name in
            (line.split("  ", 1) for line in file.read_text("utf8").splitlines())}

def restore(name, data):
    path = run / name
    check(path.resolve().is_relative_to(run) and sha(data) == expected.pop(name), path)
    if write:
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.exists():
            check(sha(path.read_bytes()) == sha(data), path)
        else:
            with path.open("xb") as f:
                f.write(data)

for name, digest in manifest(root/"checksums.sha256").items():
    check(sha((root/name).read_bytes()) == digest, name)
qa, = root.glob("*_qa_full_*")
report = json.loads((qa/"run.json").read_bytes())
build = root/report["build_run"]
facts, = (build/"provenance").glob("*_facts.jsonl")
index, = build.glob("*sqlite")
check(sha(facts.read_bytes()) == report["facts_sha256"], facts)
check(sha(index.read_bytes()) == report["index_sha256"], index)
ids = [item["id"] for item in lines(facts)]
with closing(sqlite3.connect(index.as_uri()+"?immutable=1&mode=ro",uri=True)) as db:
    check(db.execute("pragma quick_check").fetchone() == ("ok",), index)
    check(set(ids) == {row[0] for row in db.execute("select id from nuggets")}, facts)
for run in sorted(root.glob("NuggetIndex_*_full_*")):
    expected = manifest(run/"restore.sha256")
    answers = {}
    with (run/"usage.csv").open(encoding="utf8") as f, (run/"ledger/attempts.jsonl").open("rb") as ledger:
        for entry, line in zip(csv.DictReader(f), ledger, strict=True):
            raw = line.rstrip(b"\r\n")
            item = json.loads(raw)
            check(item["attempt_id"] == entry["attempt_id"], entry["ledger_ref"])
            restore(entry["ledger_ref"], raw)
            if run == qa:
                answers[entry["ledger_ref"]] = (item["query_id"],item["raw_response"],item["request_hash"])
    if run == qa:
        for row, trace in zip(lines(qa/"results.jsonl"), lines(qa/"provenance/traces.jsonl"), strict=True):
            check(trace["query_id"] == row["query_id"] and answers.pop(row["ledger_ref"]) ==
                  (row["query_id"], row["raw_response"], row["request_hash"]), row["query_id"])
            time = trace["time"]
            groups = time.pop("excluded_rows_0based")
            time["excluded"] = {ids[n]: reason for reason, nums in groups.items() for n in nums}
            restore(row["trace_ref"],json.dumps(trace,ensure_ascii=False,sort_keys=True).encode())
    check(not expected and not answers, run)
    print(run.name, "OK")
