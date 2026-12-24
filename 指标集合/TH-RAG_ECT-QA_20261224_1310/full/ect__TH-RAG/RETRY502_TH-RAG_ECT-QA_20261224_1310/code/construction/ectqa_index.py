"""Build the native shared TH-RAG graph and its local sentence index from checkpoints."""
from collections import Counter, defaultdict

import faiss
import numpy as np
from tqdm import tqdm

import complextr_log as log
import ectqa
from index import bge_m3
from index.edge_embedding import EdgeEmbedderFAISS
from index.json_to_gexf import clean_id, convert_json_to_gexf

PREFIX = "TH-RAG_ECT-QA"
SUFFIXES = (
    "graph.json",
    "graph.gexf",
    "kv_store.json",
    "edge_index.faiss",
    "edge_payloads.npy",
    "documents.json",
    "vector_sources.jsonl",
)


def paths(directory):
    return [directory / f"{PREFIX}_{s}" for s in SUFFIXES]


def verify(directory, dependency):
    info = log.read(directory / "shared_graph.json")
    if info["dependency"] != dependency:
        raise RuntimeError("Graph dependency changed")
    for path in paths(directory):
        if log.checksum(path) != info["files"][path.name]:
            raise RuntimeError("Shared graph artifact changed: " + path.name)
    return info


def source_map(blocks, windows, payloads):
    # Native GEXF is undirected and combines repeated edges. Preserve the actual
    # contributing windows even when the same sentence occurs in several places.
    origins = defaultdict(dict)
    for block in blocks:
        cid = block["chunk_id"]
        for n, t in enumerate(block["triples"]):
            left, _, right = t["triple"]
            pair = frozenset("entity_" + clean_id(label) for label in (left, right))
            sentence = t["sentence"]
            if isinstance(sentence, list):
                sentence = " ".join(s.strip() for s in sentence)
            for part in sentence.strip().split(" / "):
                origins[pair, part.strip()].setdefault(cid, []).append(n)
    for i, edge in enumerate(payloads):
        pair = frozenset((edge["source_id"], edge["target_id"]))
        sentence = edge["sentence"]
        refs = []
        for cid, numbers in origins[pair, sentence].items():
            w = windows[cid]
            pos = w["content"].find(sentence)
            exact = pos >= 0 and w["content"].count(sentence) == 1
            a = w["start"] + pos if exact else w["start"]
            refs.append(
                dict(
                    chunk_id=cid,
                    document_id=w["document_id"],
                    triple_indices=numbers,
                    start=a,
                    end=a + len(sentence) if exact else w["end"],
                    source_sha256=ectqa.text_hash(sentence) if exact else w["source_sha256"],
                    granularity="sentence" if exact else "window",
                )
            )
        if not refs:
            raise ValueError(f"Missing original source of vector {i}")
        # Preserve the native choice if verified. Avoid mapping a sentence to an
        # unrelated edge when the sentence-only lookup collides or returns None.
        if edge.get("chunk_id") not in {ref["chunk_id"] for ref in refs}:
            edge["chunk_id"] = refs[0]["chunk_id"]
        yield dict(vector_id=i, selected_chunk_id=edge["chunk_id"], sources=refs)


def publish(directory, docs, windows, records, dependency, batch_size):
    root = directory.parents[1]
    if (directory / "shared_graph.json").exists():
        return verify(directory, dependency)
    if set(records) != set(windows):
        raise RuntimeError("Pending windows. Refusing to publish a pilot as the shared graph.")
    blocks = [records[cid]["result"] for cid in windows]
    failures = [cid for cid in windows if records[cid]["failed"]]
    if not any(b["triples"] for b in blocks):
        raise RuntimeError("No usable triples. See ledger and failed_windows.jsonl.")
    directory.mkdir(parents=True, exist_ok=True)
    graph, gexf, kv, vectors, payload, documents, mapping = paths(directory)
    log.write(documents, docs)
    log.write(kv, windows)
    log.write(graph, blocks)
    convert_json_to_gexf(str(graph), str(gexf))
    index = EdgeEmbedderFAISS(str(gexf), str(graph), "BAAI/bge-m3", None, str(vectors), str(payload))
    edges = index.edge_records
    if not edges:
        raise RuntimeError("No predicate sentences for FAISS")
    log.write(mapping, source_map(blocks, windows, edges), lines=True)
    flat = faiss.IndexFlatIP(1024)
    for offset in tqdm(range(0, len(edges), batch_size), desc="BGE-M3 batches"):
        sentences = [e["sentence"] for e in edges[offset : offset + batch_size]]
        flat.add(bge_m3.encode(sentences, batch_size=batch_size))
    faiss.serialize_index(flat).tofile(str(vectors))
    np.save(str(payload), np.array(edges, dtype=object))
    index.load_index()
    if index.index.ntotal != len(edges) or index.payloads != edges:
        raise RuntimeError("FAISS reload mismatch")
    info = dict(
        dependency=dependency,
        task_id=ectqa.TASK,
        run_id=root.name,
        documents=len(docs),
        windows=len(windows),
        successful=len(windows) - len(failures),
        failed_windows=failures,
        complete=not failures,
        batch_size=batch_size,
        successful_by_model=Counter(r["model"] for r in records.values() if not r["failed"]),
        triples=sum(len(b["triples"]) for b in blocks),
        nodes=index.graph.number_of_nodes(),
        edges=index.graph.number_of_edges(),
        vectors=index.index.ntotal,
        dimension=index.index.d,
        files={p.name: log.checksum(p) for p in paths(directory)},
    )
    log.write(directory / "shared_graph.json", info)
    return verify(directory, dependency)
