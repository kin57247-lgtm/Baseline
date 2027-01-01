"""TH-RAG TimeQA-Hard delivery. Python 3.10+, standard library only. Offline."""
import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def require(ok, name):
    if not ok:
        raise ValueError(str(name))


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def encode(x, pretty=False):
    return json.dumps(x, ensure_ascii=False, allow_nan=False, sort_keys=not pretty,
                      indent=2 if pretty else None).encode("utf-8")


def path(key):
    target = (ROOT / key).resolve()
    require(target.is_relative_to(ROOT), key)
    return target


def load(key):
    return json.loads(path(key).read_bytes())


def rows(key):
    with path(key).open("rb") as f:
        for line in f:
            yield json.loads(line)


def check_files():
    items = path("checksums.sha256").read_text(encoding="utf-8").splitlines()
    for line in items:
        expected, key = line.split("  ", 1)
        h = hashlib.sha256()
        with path(key).open("rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                h.update(chunk)
        require(h.hexdigest() == expected, key)
    print("SHA256 OK", len(items))


def emit(key, raw, expected, restore):
    require(sha(raw) == expected, "Original SHA256 mismatch " + key)
    if restore:
        dest = path(key)
        dest.parent.mkdir(exist_ok=True, parents=True)
        if dest.exists():
            require(sha(dest.read_bytes()) == expected, key)
        else:
            with dest.open("xb") as f:
                f.write(raw)


def original_order(obj, schema):
    if isinstance(obj, dict):
        return {k: original_order(obj[k], schema) for k in schema[tuple(sorted(obj))]}
    if isinstance(obj, list):
        return [original_order(v, schema) for v in obj]
    return obj


def verify(restore=False):
    check_files()
    run = load("run.json")
    layout = load("ledger/templates.json")
    order = {tuple(sorted(keys)): keys for keys in layout["key_order"]}
    graph = load(run["shared_graph"])
    idx = Path(run["shared_graph"]).parent.as_posix() + "/"
    prefix = idx + "TH-RAG_TimeQA-Hard_"
    counts = Counter()
    prompts, sources, referenced = {}, {}, {}
    for block, saved in zip(load(prefix+"graph.json"), rows("ledger/build.jsonl"), strict=True):
        rec = saved["entry"]
        cid = rec["item"]
        require(cid == block["chunk_id"] and cid not in sources, cid)
        require(sha(encode(block)) == rec["result_sha256"], cid)
        sources[cid] = rec["source_sha256"]
        counts["triples"] += len(block["triples"])
        for a in rec["attempts"]:
            referenced[a["attempt_id"]] = a["receipt_file_sha256"]
        last = rec.pop("result_sha256")
        note = rec.pop("offline_empty", None)
        rec.update(result=block, result_sha256=last)
        if note is not None:
            rec["offline_empty"] = note
        key = "ledger/build/" + sha(encode(cid)) + ".json"
        emit(key, encode(rec, True)+b"\n", saved["sha256"], restore)
    require(len(sources) == graph["windows"] and counts["triples"] == graph["triples"], "graph")
    edges = []
    for i, (s, e) in enumerate(zip(rows(prefix+"vector_sources.jsonl"), rows(idx+"edge_map.jsonl"), strict=True)):
        require(s["vector_id"] == e["vector_id"] == i and e["chunk_id"] == s["selected_chunk_id"], i)
        require(all(t["chunk_id"] in sources for t in s["sources"]), i)
        counts["vectors"] += 1
        edges.append(e)
    require(counts["vectors"] == graph["vectors"], "vector count")
    print("GRAPH OK", len(sources), dict(counts))
    status = Counter()
    for result, saved, trace in zip(rows("results.jsonl"), rows("ledger/questions.jsonl"),
                                    rows("provenance/queries.jsonl"), strict=True):
        q = saved["entry"]
        qid = q["query_id"]
        require(qid == result["query_id"] == trace["query_id"] and qid not in prompts, qid)
        require(sha(encode(result)) == q["result_sha256"], qid)
        prompts[qid] = (result["question"], result["answer_context"])
        for call in q["calls"]:
            referenced[call["attempt_id"]] = call["file_sha256"]
        trace_sha, result_sha = q.pop("trace_sha256"), q.pop("result_sha256")
        q.update(result=original_order(result, order), trace_sha256=trace_sha, result_sha256=result_sha)
        # Rejoin each trace with the ranked edge list and the common vector map.
        hits = trace.pop("hits")
        tail = {k: trace.pop(k) for k in ("local_fallbacks", "evidence_tokens", "request_tokens", "capacity_rejection")}
        trace["faiss"] = [[dict(edge_index=k, score=score, rank=i)
                           for i, (k, score, _) in enumerate(hits, 1)]]
        trace.update(tail)
        search = trace["searches"][0]
        candidates = [dict(edge_index=k, chunk_id=edges[k]["chunk_id"], decision=reason)
                      for k, _, reason in hits]
        trace["searches"][0] = dict(candidates=candidates, **search)
        retrieval = trace["retrieval"]
        expanded = []
        for y in result["ranked"]:
            edge = edges[int(y["unit_id"].split(":")[1])]
            expanded.append(dict(source=edge["source"], target=edge["target"], label=edge["label"],
                                 sentence=edge["sentence"], score=y["score"], rank=y["rank"],
                                 chunk_id=edge["chunk_id"]))
        trace["retrieval"] = dict(graph_search_s=retrieval["graph_search_s"], chunks=retrieval["chunks"],
                                  edges=expanded, topics=retrieval["topics"], subtopics=retrieval["subtopics"])
        emit(result["ledger_ref"], encode(q, True)+b"\n", saved["sha256"], restore)
        emit(result["trace_ref"], encode(trace, True)+b"\n", trace_sha, restore)
        status[result["status"]] += 1
    require(dict(status) == run["statuses"] and len(prompts) == 2613, status)
    print("QUESTIONS AND TRACES OK", dict(status))
    docs, seen, totals = {}, set(), Counter()
    tables = {k:bytearray() for k in layout["original_hashes"]}
    for saved in rows("ledger/attempts.jsonl"):
        r, a = saved["entry"], saved["audit"]
        key = "ledger/" + a["record"]
        stage, item = r["stage"], r["item"]
        aid = r["attempt_id"]
        require(aid not in seen and (not a["previous_request_id"] or a["previous_request_id"] in seen), aid)
        seen.add(aid)
        totals[stage] += 1
        req = r["request"]
        args = req["messages"]
        system, user = layout["messages"][args["template"]]
        if stage == "build":
            cid = item.split("/")[0]
            if "document" in args:
                docs[cid] = args["document"]
            require(sha(docs[cid].encode()) == sources[cid], cid)
            user = user.replace("\x00D", docs[cid])
        else:
            question, context = prompts[item]
            user = user.replace("\x00Q", question).replace("\x00C", context)
        req["messages"] = [dict(role="system", content=system), dict(role="user", content=user)]
        require(sha(encode(req)) == a["request_sha256"], key)
        emit(key, encode(r, True)+b"\n", saved["sha256"], restore)
        if aid in referenced:
            require(referenced.pop(aid) == saved["sha256"], key)
        summary = {k:v for k,v in r.items() if k not in ("request", "receipt")}
        summary.update(a, request_id=aid)
        line = encode(summary) + b"\n"
        tables["ledger/request_ledger.jsonl"].extend(line)
        if r["status"] != "OK":
            tables["ledger/failures.jsonl"].extend(line)
    require(not referenced and totals == run["requests_by_stage"], "ledger coverage")
    for key, raw in tables.items():
        emit(key, raw, layout["original_hashes"][key], restore)
    print("LEDGER OK", len(seen), dict(totals))
    print("RESTORED" if restore else "VERIFIED (read only)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--restore", action="store_true",
                        help="Recreate original ledger and query files here. Do not replace existing files.")
    verify(parser.parse_args().restore)
