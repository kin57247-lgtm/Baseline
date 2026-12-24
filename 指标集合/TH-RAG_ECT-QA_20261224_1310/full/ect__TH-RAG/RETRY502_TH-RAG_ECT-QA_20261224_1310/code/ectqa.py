"""Frozen ECT-QA Local base inputs. Graph construction never calls load_queries."""
from hashlib import sha256
import json

import complextr_log as log

PACKAGE = log.ROOT.parent / "baseline_handoff_3057212701c8"
MANIFEST_SHA = "3057212701c83e5f68fb9d37d9942fe5decc2a2816eda56b1491d16a1314b78e"
TASK = "ect__TH-RAG"
DATASET = "ect384"
OUTPUT = log.ROOT / "results" / TASK


def checked(name, expected):
    raw = (PACKAGE / name).read_bytes()
    if sha256(raw).hexdigest() != expected:
        raise ValueError("Handoff hash mismatch: " + name)
    return raw


FILES = json.loads(checked("manifest.json", MANIFEST_SHA))
CONFIG = json.loads(checked("config.json", FILES["config.json"]))
METHOD = CONFIG["methods"]["TH-RAG"]
COMMON = CONFIG["common"]
if not any(
    t["task_id"] == TASK and t["dataset"] == DATASET and t["method"] == "TH-RAG" and t["questions"] == 656
    for t in CONFIG["tasks"]
):
    raise ValueError("Missing ECT-QA TH-RAG task")


def rows(name, key):
    path = f"data/{DATASET}/{name}.jsonl"
    result = {}
    for line in checked(path, FILES[path]).splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        k = r[key]
        if not isinstance(k, str) or not k or k in result:
            raise ValueError(f"Invalid or duplicate {key}: {k}")
        result[k] = r
    if len(result) != CONFIG["datasets"][DATASET][name]:
        raise ValueError("Unexpected number of " + name)
    return result


def text_hash(value):
    return sha256(value.encode("utf-8")).hexdigest()


def load_corpus():
    docs = rows("documents", "document_id")
    windows = rows("windows", "chunk_id")
    covered = dict.fromkeys(docs, 0)
    for cid, w in sorted(windows.items(), key=lambda pair: pair[1]["start"]):
        did, start, end = w["document_id"], w["start"], w["end"]
        text = docs[did]["text"]
        if not (0 <= start <= covered[did] and start < end <= len(text) and text[start:end] == w["text"]):
            raise ValueError("Window coverage or text mismatch: " + cid)
        covered[did] = max(covered[did], end)
        w["content"] = w.pop("text")
        w["source_sha256"] = text_hash(w["content"])
    for did, d in docs.items():
        if covered[did] != len(d["text"]) or text_hash(d["text"]) != d["text_sha256"]:
            raise ValueError("Document mismatch: " + did)
    return docs, windows


def load_queries():
    questions = rows("queries", "query_id")
    return [{"query_id": k, "query": q["question"]} for k, q in questions.items()]
