"""Offline ECT repair. Keep only valid, unchanged triples from saved successful receipts."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import time
import zipfile

from filelock import FileLock
import build_ectqa as build
import complextr_log as log

RUN = build.data.OUTPUT / "TH-RAG_ECT-QA_20261223_1605"
ARCHIVE = build.ROOT / "results" / "backups" / (RUN.name + "_before_recovery.zip")


def backup():
    if not ARCHIVE.exists():
        ARCHIVE.parent.mkdir(exist_ok=True, parents=True)
        tmp = ARCHIVE.with_suffix(".zip.tmp")
        with zipfile.ZipFile(tmp, "w") as z:
            for p in RUN.rglob("*"):
                if p.is_file() and p.suffix not in (".lock", ".tmp"):
                    z.write(p, p.relative_to(RUN).as_posix())
        with zipfile.ZipFile(tmp) as z:
            if z.testzip() is not None:
                raise ValueError("Archive CRC error")
            for line in z.read("checksums.sha256").decode().splitlines():
                digest, name = line.split("  ", 1)
                if hashlib.sha256(z.read(name)).hexdigest() != digest:
                    raise ValueError("Original file mismatch: " + name)
        tmp.rename(ARCHIVE)
    with zipfile.ZipFile(ARCHIVE) as z:
        m = json.loads(z.read("run.json"))
        if m["run_id"] != RUN.name or m["successful"] != 684 or m["failed"] != 13:
            raise ValueError("Wrong original snapshot")
    print("Backup verified", ARCHIVE, flush=True)


def recover(record):
    a = record["attempts"][-1]
    p = RUN / "ledger" / "requests" / (a["request_id"] + ".json")
    row = log.read(p)
    if (a["reason"] != "INVALID_EDGE" or row["status"] != "OK" or row["http_status"] != 200
            or row["receipt"]["model"] != record["model"] or a["request_sha256"] != log.digest(row["request"])):
        raise ValueError("Ineligible receipt " + record["item"])
    content = row["receipt"]["choices"][0]["message"]["content"].strip()
    if content.startswith("```"):
        content = content.strip(chr(96)).removeprefix("json").strip()
    raw = json.loads(content)
    rows = raw if isinstance(raw, list) else raw["triples"]
    kept, removed = [], []
    for i, t in enumerate(rows):
        if (not isinstance(t, dict) or not isinstance(t.get("triple"), list)
                or len(t["triple"]) != 3 or not isinstance(t.get("subject"), dict)
                or not isinstance(t.get("object"), dict)):
            removed.append(dict(index=i, reason="schema"))
            continue
        sentence = t.get("sentence")
        texts = sentence if isinstance(sentence, list) else [sentence]
        if not texts or not all(isinstance(x, str) and x.strip() for x in t["triple"] + texts):
            removed.append(dict(index=i, reason="missing_or_empty_field"))
            continue
        t.pop("chunk_id", None)
        kept.append(t)
    if not kept:
        raise ValueError("No usable triples")
    note = dict(chunk_id=record["item"], request_id=a["request_id"], original_count=len(rows),
                kept=len(kept), dropped_zero_based=removed, kept_sha256=log.digest(kept))
    result = dict(record["result"], triples=kept)
    result.pop("error", None)
    return dict(record, failed=False, result=result, offline_repair=note)


def main(apply):
    start = time.time()
    _, windows, settings = build.preflight()
    run = log.read(RUN / "run.json")
    if run["settings"] != settings or run["dependency"] != log.digest(settings):
        raise ValueError("Build dependency changed")
    records = build.restore(RUN, windows, run["dependency"])
    if len(records) != 697:
        raise ValueError("Incomplete batch")
    updates = {cid: recover(r) for cid, r in records.items()
               if r["failed"] and r["attempts"][-1]["reason"] == "INVALID_EDGE"}
    for cid, r in updates.items():
        print(cid, r["offline_repair"])
    refusals = []
    for cid, r in records.items():
        if not r["failed"] or cid in updates:
            continue
        a = r["attempts"][-1]
        if len(r["attempts"]) == 1 and a["refusal"]:
            original = log.read(RUN / "ledger" / "requests" / (a["request_id"] + ".json"))
            if not build.rejected(original):
                raise ValueError("Not a provider refusal")
            refusals.append(cid)
    print("Pending GLM refusals", len(refusals), flush=True)
    if not apply or not updates:
        return
    initial = not ARCHIVE.exists()
    if initial and (len(updates) != 4 or len(refusals) != 9 or
                    sum(r["offline_repair"]["kept"] for r in updates.values()) != 110):
        raise ValueError("Initial window set changed")
    backup()
    src = Path(__file__)
    shutil.copyfile(src, RUN / "code" / src.name)
    for cid, r in updates.items():
        log.write(build.item_path(RUN, cid), r)
    records = build.restore(RUN, windows, run["dependency"])
    notes = [r["offline_repair"] for r in records.values() if "offline_repair" in r]
    log.write(RUN / "ledger" / "offline_repairs.jsonl", notes, lines=True)
    run["offline_repair"] = dict(windows=len(notes), kept=sum(n["kept"] for n in notes),
        removed=sum(len(n["dropped_zero_based"]) for n in notes),
        log="ledger/offline_repairs.jsonl", script_sha256=log.checksum(src))
    run["differences"].append("Offline recovery: retained only schema-valid triples with nonempty fields from original receipts.")
    run["sessions"].append(dict(phase="offline_repair", started_at=start, ended_at=time.time(),
                                recovered=list(updates), requests=0, command="python -B recover_ectqa_edges.py --apply"))
    run["phase"] = "pending_reindex"
    if "shared_graph" in run:
        run.setdefault("previous_graphs", []).append(run.pop("shared_graph"))
    build.finalize(RUN, run, windows, records)
    print("Offline repair finished", run["successful"], run["failed"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--apply", action="store_true")
    args = parser.parse_args()
    if args.apply:
        with FileLock(build.data.OUTPUT / "build.lock", timeout=0):
            main(True)
    else:
        main(False)
