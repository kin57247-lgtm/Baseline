"""Offline contract tests. Synthetic data only for extraction, reports, index and search."""
import offline
import asyncio
from collections import Counter
import logging
import json
from pathlib import Path
import tempfile
import time
from unittest.mock import patch

import httpx
import pandas as pd
from adapters.common import CHECK, ROOT, save, sha, read, require, rows
from adapters.transport import Gateway, CURRENT_ITEM, Chat, ROLES, digest
from adapters.fixture import reply
from adapters.settings import prepare, config
from adapters.search import engine, ask
import build_graph as build


class SyntheticEncoder:
    def __init__(self, **kw):
        pass

    def embed(self, text, **kw):
        vec = [0.0]*1024
        vec[int(digest(text)[:8],16)%1024]=1.0
        return vec

    async def aembed_batch(self, text_list, **kw):
        return [self.embed(s) for s in text_list]


def fake_data():
    docs, units, mapping = [], [], []
    for i in range(18):
        did, cid, text = f"d{i}", f"w{i}", f"Offline fixture text {i}."
        docs.append(dict(id=did, title=did, text=text, creation_date=None, metadata={"stock_code":"MOCK"}))
        units.append(dict(id=cid,document_ids=[did],text=text,n_tokens=6))
        mapping.append(dict(chunk_id=cid,document_id=did,start=0,end=len(text)))
    return pd.DataFrame(docs), pd.DataFrame(units), mapping


async def test(directory):
    folder = directory/"GraphRAG-L_ECTQA656_full_20000101_000000"
    binding = prepare(folder,mock=True)
    settings = read(folder/"resolved_config.json")
    save(ROOT/"config"/"experiment.json", {k:v for k,v in settings.items() if k not in ("mock","graph_config")})
    save(ROOT/"config"/"prompt_manifest.json",read(folder/"prompt_manifest.json"))
    require(prepare(directory/"other",mock=True)==binding, "Recovery configuration depends on run folder")
    cfg = config(folder,"build")
    require(cfg.cluster_graph.max_cluster_size == 10 and cfg.cluster_graph.use_lcc and
            cfg.cluster_graph.seed == 3735928559 and not cfg.extract_claims.enabled and
            cfg.extract_graph.max_gleanings == 0, "Config mismatch")
    docs,units,mapping = fake_data()
    save(folder/f"{folder.name}_samples.json",mapping)
    sample_hash = sha(folder/f"{folder.name}_samples.json")
    save(folder/f"{folder.name}_config.json",dict(run_binding=binding))
    (folder/"records").mkdir()
    calls = Counter()
    def provider(req):
        item = CURRENT_ITEM.get()
        calls[item] += 1
        if item == "w0":
            return httpx.Response(429,json={"error":"synthetic rate limit"})
        if item == "w1" and calls[item]<10:
            raise httpx.ReadTimeout("mock timeout")
        if item == "bad-summary":
            return httpx.Response(503,json={"error":"mock"})
        if item in ("bad-report","bad-window"):
            return httpx.Response(200,json={"choices":[dict(finish_reason="stop",message=dict(content="broken"))]})
        response = reply(req)
        if item and item.startswith("w"):
            i = int(item[1:])
            a,b = "DEMO"+str(i%14), "DEMO"+str((i+1)%14)
            data = response.json()
            data["choices"][0]["message"]["content"] = (
                f'("entity"<|>{a}<|>PERSON<|>Example {i})##'
                f'("entity"<|>{b}<|>PERSON<|>Test {i})##'
                f'("relationship"<|>{a}<|>{b}<|>example {i}<|>8)##<|COMPLETE|>')
            return httpx.Response(200,json=data)
        return response
    p = build.Progress(folder,folder.name,time.monotonic(),mapping)
    g = Gateway(folder,binding,mock=provider,file_prefix=folder.name,on_attempt=p.attempt)
    g.on_sample, g.on_send, g.source_runs = p.sample,p.sending,[]
    try:
        with patch("adapters.fixed_windows.load_tables",return_value=(docs,units,mapping)), \
             patch("adapters.bge_m3.LocalBGE",SyntheticEncoder):
            state = await build.construct(folder,p,g,docs)
            require(state=="COMPLETED_WITH_SKIPS" and p.failure==1 and p.success==17, "Skip policy")
            require(calls["w0"]==calls["w1"]==10 and calls["w2"]==1,"Attempt count")
            build.export_run(folder,folder.name,g,p,state,time.time(),binding,sample_hash)
            require(len(rows(folder/"skipped.jsonl"))==1,"skip persistence")
            from adapters.search import TABLES
            tables = {k:pd.read_parquet(folder/"graph"/(k+".parquet")) for k in TABLES}
            require(len(tables["community_reports"])>0, "No synthetic reports")
            from adapters.search import check_graph
            with patch("adapters.search.load_tables",return_value=(docs,units,mapping)):
                _, audit, _ = check_graph(folder)
                require("w0" in audit["windows_without_entities"],"Coverage audit")
            import lancedb
            db = lancedb.connect(str(folder/"db"))
            for key,name in [("entities","entity-description"),("community_reports","community-full_content"),
                             ("text_units","text_unit-text")]:
                tbl = db.open_table("default-"+name)
                require(tbl.count_rows()==len(tables[key]) and tbl.schema.field("vector").type.list_size==1024, name)
            g.on_attempt = g.on_sample = g.on_send = None
            result = await ask(engine(folder,tables),g,{m["chunk_id"]:m for m in mapping},
                               {"query_id":"mock","question":"Who is DEMO1?"})
            require(result["status"]=="OK" and result["delivered"]["context"], "mock answer")
        g.on_attempt = g.on_sample = g.on_send = None
        from graphrag.index.operations.summarize_communities.community_reports_extractor import CommunityReportResponse
        chat = Chat(g,cfg.get_language_model_config(cfg.extract_graph.model_id))
        for item, stage, model in [("bad-summary","summarize",None),("bad-window","extract_graph",None),
                                    ("bad-report","create_community_report",CommunityReportResponse)]:
            tok = CURRENT_ITEM.set(item)
            try:
                response = await chat.achat("broken output fixture",name=stage,json_model=model)
                require(not response.output.content and calls[item]==10,"Malformed output retries")
            finally:
                CURRENT_ITEM.reset(tok)
        blocked = g.request("answer",[{"role":"user","content":"mock"}],"capacity"," token"*66000)
        require(blocked["status"]=="NOT_SENT","Evidence limit")
        blocked = g.request("answer",[{"role":"user","content":" token"*83000}],"capacity2","")
        require(blocked["status"]=="NOT_SENT","Request limit")
        cache = Gateway(directory/"resume",binding,mock=provider,file_prefix="resume")
        cache.source_runs = []
        try:
            build.restore(cache,sample_hash)
            before = calls.copy()
            for item in ("w0","w1"):
                record=next(r for r in g.records() if r["sample_id"]==item)
                token = CURRENT_ITEM.set(item)
                try:
                    result=await Chat(cache,chat.config).achat(record["body"]["messages"][-1]["content"])
                    require(bool(result.output.content)==(item=="w1"),"resume result")
                finally:
                    CURRENT_ITEM.reset(token)
            require(cache.cache_hits==1 and calls==before, "resume repeated completed work")
        finally:
            cache.client.close()
        return dict(passed=True, code=settings["code"], remote_calls=0, mock_only=True,
                    synthetic_windows=len(mapping), failures_expected=1, continued_after_failure=True,
                    attempt_counts=[calls[k] for k in ("w0","w1","w2")], resume_no_duplicate=True,
                    invalid_graph_and_report_rejected=True, local_search=True, vector_tables=3,
                    workflows=cfg.workflows, mock_binding=binding, capacity_guards=True,
                    retry_policy="user override: 10 total build attempts, online 1")
    finally:
        g.client.close()


if __name__ == "__main__":
    for step in ("environment","data","embedding"):
        require(read(CHECK/(step+".json"))["passed"],step)
    with tempfile.TemporaryDirectory(dir=CHECK,prefix="synthetic_") as tmp:
        try:
            report = asyncio.run(test(Path(tmp)))
        finally:
            logging.shutdown()
    save(CHECK/"offline.json",report)
    print("OFFLINE PASS",report)
