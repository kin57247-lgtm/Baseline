"""Run upstream Local Search while observing its actual ordered inputs."""
from contextlib import ExitStack
from unittest.mock import patch
import time
import pandas as pd

from .common import require, save, sha
from .fixed_windows import load_tables
from .settings import SPEC, LEVEL, config
from .transport import digest

TABLES = "documents text_units entities relationships communities community_reports".split()


def check_graph(path):
    import lancedb
    import networkx as nx
    db = lancedb.connect(str(path/"db"))
    files = {k:path/"graph"/(k+".parquet") for k in TABLES}
    data = {k:pd.read_parquet(f) for k,f in files.items()}
    docs, units, mapping = load_tables()
    require(dict(zip(data["documents"].id,data["documents"].text))==dict(zip(docs.id,docs.text)),"docs")
    require(len(data["text_units"])==len(units) and len(data["documents"])==len(docs), "coverage")
    for row in data["text_units"].itertuples():
        src = units.loc[units.id==row.id].iloc[0]
        require(src.text==row.text and list(row.document_ids)==src.document_ids,"window drift")
    hashes = {k:sha(f) for k,f in files.items()}
    for k,t in [("entities","entity-description"),("text_units","text_unit-text"),
                ("community_reports","community-full_content")]:
        if k=="community_reports" and data[k].empty:
            hashes[t] = None
            continue
        table = db.open_table("default-"+t)
        require(table.count_rows()==len(data[k])>0 and table.schema.field("vector").type.list_size==1024,t)
        import hashlib
        import numpy as np
        check = hashlib.sha256()
        seen = set()
        for batch in table.to_arrow().select(["id","vector"]).to_batches(max_chunksize=128):
            for item in batch.to_pylist():
                vec = np.asarray(item["vector"],dtype="<f4")
                require(vec.shape==(1024,) and abs(float(np.linalg.norm(vec))-1)<1e-4,t+" vector")
                check.update(item["id"].encode()+b"\0"+vec.tobytes())
                seen.add(item["id"])
        require(seen==set(data[k].id),t+" id coverage")
        hashes[t] = check.hexdigest()
    ent, comm, rel = data["entities"], data["communities"], data["relationships"]
    network = nx.from_pandas_edgelist(rel, "source","target")
    lcc = max(nx.connected_components(network),key=len,default=set())
    uncovered = set(ent.id)-set(comm.entity_ids.explode())
    indexed = set(ent.text_unit_ids.explode())
    covered = {m["document_id"] for m in mapping if m["chunk_id"] in indexed}
    report = dict(graph=digest(hashes), hashes=hashes, counts={k:len(v) for k,v in data.items()},
                  outside_largest_component=sorted(set(ent[~ent.title.isin(lcc)].id)),
                  entities_without_community=sorted(uncovered),
                  documents_without_entities=sorted(set(docs.id)-covered),
                  communities_without_report=sorted(map(int,set(comm.community)-set(data["community_reports"].community))),
                  windows_without_entities=sorted(set(units.id)-indexed))
    if (path/"graph_check.json").exists():
        from .common import read
        require(read(path/"graph_check.json")==report, "Frozen graph changed")
    else:
        save(path/"graph_check.json",report)
    return data, report, {m["chunk_id"]:m for m in mapping}


def engine(path, data):
    from graphrag.query import indexer_adapters as ia
    from graphrag.query.factory import get_local_search_engine
    from graphrag.utils.api import get_embedding_store
    cfg = config(path,"online")
    store = get_embedding_store({k:v.model_dump() for k,v in cfg.vector_store.items()},"entity.description")
    communities = data["communities"]
    search = get_local_search_engine(config=cfg,
        reports=ia.read_indexer_reports(data["community_reports"],communities,LEVEL),
        entities=ia.read_indexer_entities(data["entities"],communities,LEVEL),
        text_units=ia.read_indexer_text_units(data["text_units"]),
        relationships=ia.read_indexer_relationships(data["relationships"]),
        covariates={"claims":[]}, description_embedding_store=store,
        response_type=SPEC["response_type"])
    params = search.context_builder_params
    for k in ["text_unit_prop","community_prop","top_k_relationships","max_context_tokens","top_k_entities"]:
        require(params["top_k_mapped_entities" if k=="top_k_entities" else k]==SPEC[k],k)
    require(params["conversation_history_max_turns"]==0 and search.response_type=="Multiple Paragraphs","format")
    save(path/"effective_search.json",dict(params=params,level=LEVEL,response_type=search.response_type,
         entity_oversample=2,relationship_budget="native in-network + 10 per selected entity out-of-network"))
    return search


def ordered(values):
    return list(dict.fromkeys(values))


async def ask(search, gateway, mapping, query):
    from graphrag.query.structured_search.local_search import mixed_context as mc
    from graphrag.query.context_builder import local_context as lc
    from graphrag.vector_stores.base import VectorStoreDocument, VectorStoreSearchResult
    trace = gateway.trace = dict(query_id=query["query_id"])
    builder = search.context_builder
    store = builder.entity_text_embeddings
    selected, native, delivered, details = [], [], [], {}
    start = time.perf_counter()

    def cosine(text, text_embedder, k, **kw):
        require(k==20,"Unexpected native entity search width")
        docs = (store.document_collection.search(text_embedder(text), vector_column_name="vector")
                .metric("cosine").bypass_vector_index().limit(k).to_list())
        details["entity_neighbors"] = [d["id"] for d in docs]
        return [VectorStoreSearchResult(document=VectorStoreDocument(
                 id=d["id"],text=d["text"],vector=d["vector"],attributes={}),
                 score=1-float(d["_distance"])) for d in docs]

    original_context, original_units = builder.build_context, mc.build_text_unit_context
    original_entities, original_filter = mc.map_query_to_entities, lc._filter_relationships
    original_reports = mc.build_community_context

    def entities(*a,**kw):
        matches = original_entities(*a,**kw)
        selected.extend(matches)
        details["selected_entities"] = [x.id for x in matches]
        return matches

    def relationships(*a,**kw):
        rows = original_filter(*a,**kw)
        details["relationship_candidates"] = [str(x.short_id) for x in rows]
        titles = {x.title for x in kw["selected_entities"]}
        details["relationship_topk_excluded"] = sorted(
            {str(x.short_id) for x in kw["relationships"] if x.source in titles or x.target in titles}
            - set(details["relationship_candidates"]))
        return rows

    def reports(*a,**kw):
        details["report_candidates"]=[str(x.short_id) for x in kw["community_reports"]]
        return original_reports(*a,**kw)

    def units(*a,**kw):
        require(not kw["shuffle_data"],"Unexpected shuffle")
        candidates=kw["text_units"]
        native.extend(x.id for x in candidates)
        table, records = original_units(*a,**kw)
        for unit, row in zip(candidates,records["sources"].itertuples()):
            require(str(row.id)==str(unit.short_id) and row.text==unit.text,"source trace")
            delivered.append(unit.id)
        details["source_table"]=table
        return table, records

    def context(*a,**kw):
        result = original_context(*a,**kw)
        trace["context"] = result.context_chunks
        require(details.pop("source_table","") in trace["context"],"missing sources")
        details["kept"] = {k:list(map(str,v["id"])) if "id" in v else []
                           for k,v in result.context_records.items()}
        trace["retrieval_s"] = time.perf_counter()-start
        return result

    with ExitStack() as stack:
        for obj,name,func in [(store,"similarity_search_by_text",cosine),(builder,"build_context",context),
                (mc,"map_query_to_entities",entities),(mc,"build_text_unit_context",units),
                (mc,"build_community_context",reports),(lc,"_filter_relationships",relationships)]:
            stack.enter_context(patch.object(obj,name,func))
        async for _ in search.stream_search(query["question"],conversation_history=None):
            pass
    record = trace["record"]
    def ranking(ids):
        return dict(document_ids=ordered(mapping[k]["document_id"] for k in ids),
                    windows=[mapping[k] for k in ids])
    rejected = record["status"]=="NOT_SENT"
    actual = [] if rejected else delivered
    expanded = [x for e in selected for x in (e.text_unit_ids or [])]
    from collections import Counter
    details.update(source_deduplicated={k:v-1 for k,v in Counter(expanded).items() if v>1},
        source_quota_drops=native[len(delivered):], common_capacity_rejected=delivered if rejected else [],
        document_duplicates=len(actual)-len(ranking(actual)["document_ids"]),
        entity_topk_not_selected=sorted(set(builder.entities)-set(details["entity_neighbors"])),
        entity_quota_drops=sorted({str(e.short_id) for e in selected}-set(details["kept"].get("entities",[]))),
        evidence_tokens=record["evidence_tokens"],request_tokens=record["request_tokens"],
        source_candidates=len(native),source_delivered=len(actual))
    for category,key in [("reports","report_candidates"),("relationships","relationship_candidates")]:
        details[category+"_quota_drops"]=sorted(set(details.get(key,[]))-set(details["kept"].get(category,[])))
    return dict(**query,raw_response_id=record["id"],raw_response=record.get("content",""),
                status=record["status"],retrieval_s=trace["retrieval_s"],
                native=ranking(native),delivered=dict(**ranking(actual),
                    context=None if rejected else trace["context"],
                    receipt="requests/"+record["id"]+".json"), capacity=details)
