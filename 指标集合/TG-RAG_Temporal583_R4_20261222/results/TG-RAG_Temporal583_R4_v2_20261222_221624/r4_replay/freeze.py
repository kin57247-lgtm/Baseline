"""Pass 1. Freeze only from the original visible replies, without a scorer."""
from collections import Counter
from datetime import datetime
from pathlib import Path
import hashlib
import json
import os
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / 'results/TG-RAG_Temporal583_QA_20261222_154838'
PREFIX = 'TG-RAG_Temporal583_R4_v2_'
RAW = 'raw_predictions.jsonl'
FINAL = 'final_answers_with_spans.jsonl'
SOURCE_LOCK = 'f35ac874cf5f22e69a525e8a096c7b427471c2d416672b315b571ce6fad53797'
PARSER = Path(__file__).with_name("parser_v2.py")


def deny(event, args):
    if event in ("socket.connect", "socket.getaddrinfo", "subprocess.Popen"):
        raise PermissionError("Offline replay")
    if event == "open" and isinstance(args[0], (str, bytes)):
        p = Path(os.fsdecode(args[0])).resolve()
        if p.is_relative_to(ROOT.parent):
            if p in (SOURCE/RAW, SOURCE/"predictions_frozen.json") or p.is_relative_to(PARSER.parent):
                return
            if p.parent.parent == ROOT/"results" and p.parent.name.startswith(PREFIX):
                return
            raise PermissionError("Non-allowlisted input: "+str(p))


def check(value, message):
    if not value:
        raise ValueError(message)


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def save(path, data):
    with path.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(data, stream, indent=2, ensure_ascii=False)
        stream.write("\n")


def by_id(path):
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8-sig").splitlines()]
    data = {str(r["query_id"]): r for r in rows}
    check(len(rows)==len(data)==583, "Expected 583 unique questions")
    return data


def dump_rows(path, rows):
    with path.open("x", encoding="utf-8", newline="\n") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False)+"\n")


def validate(row, source):
    text = source["raw_response"]
    check(row["raw_response"] == text and row["raw_response_id"] == source["raw_response_id"], "Receipt mismatch")
    if row["status"] == "PARSED":
        a,b = row["start"],row["end"]
        check(0<=a<b<=len(text) and text[a:b]==row["final_answer"] and text[a:b].strip(), "Invalid answer span")
    else:
        check(row["final_answer"]=="" and row["start"] is None and row["end"] is None,"Nonanswer")
        if row["status"]=="ABSTAIN":
            a,b = row["abstention_start"],row["abstention_end"]
            check(0<=a<b<=len(text) and text[a:b]==row["abstention_text"], "Invalid abstention span")
        else:
            check(row["status"]=="UNPARSED", "Unexpected status")


def main():
    sys.addaudithook(deny)
    from .parser_v2 import parse, VERSION
    lock = SOURCE/"predictions_frozen.json"
    check(sha(lock)==SOURCE_LOCK, "Original freeze mismatch")
    src = read(lock)
    check(src["labels_read"] is False and sha(SOURCE/RAW)==src["sha256"][RAW], "Original raw mismatch")
    folder = ROOT/"results"/(PREFIX+datetime.now().strftime("%Y%m%d_%H%M%S"))
    folder.mkdir()
    metadata = dict(dataset="Temporal583", method="TG-RAG", parent=SOURCE.name,
                    parent_freeze_sha256=SOURCE_LOCK, labels_read=False, model_calls=0, network_calls=0,
                    parser_version=VERSION, parser_sha256=sha(PARSER), source_raw_sha256=sha(SOURCE/RAW),
                    parser_inputs=["question","raw_response"], frozen_parser_at=time.time(),
                    nonanswer_policy="ABSTAIN and UNPARSED are empty for scoring. ABSTAIN keeps verbatim text and offsets separately.",
                    offsets="Python character indices [start,end) in visible content. No inferred answers.")
    save(folder/"parser_freeze.json",metadata)
    raw = by_id(SOURCE/RAW)
    answers=[]
    for record in raw.values():
        check(record["status"]=="SUCCESS", "Unexpected non-success in original run")
        args = record["question"],record["raw_response"]
        result = parse(*args)
        check(result == parse(*args), "Non-deterministic result")
        answer = {k:record[k] for k in ("query_id","raw_response_id","raw_response")}
        answer.update(result)
        validate(answer,record)
        answers.append(answer)
    check(sha(PARSER)==metadata["parser_sha256"], "Parser drift")
    dump_rows(folder/FINAL,answers)
    check(list(by_id(folder/FINAL).values())==answers, "Roundtrip mismatch")
    frozen = dict(**metadata, status="PREDICTIONS_FROZEN", questions=len(answers),
                  statuses=Counter(x["status"] for x in answers),rules=Counter(x["rule"] for x in answers),
                  sha256={name:sha(folder/name) for name in (FINAL,"parser_freeze.json")},
                  frozen_at=time.time())
    save(folder/"predictions_frozen.json",frozen)
    print(folder.name, sha(folder/"predictions_frozen.json"), frozen["statuses"], frozen["rules"])


if __name__=="__main__":
    main()
