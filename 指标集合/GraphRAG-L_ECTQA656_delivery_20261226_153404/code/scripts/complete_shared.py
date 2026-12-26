"""Resume the mixed ECT graph from matched, validated live receipts."""
import argparse
import asyncio
import json
import threading
import time
from collections import Counter, defaultdict
from pathlib import Path
from unittest.mock import patch

import build_graph as bg
from supplement_gpt import OLD, run_dir
from adapters import settings
from adapters.common import ROOT, CHECK, require, read, save, sha
from adapters.transport import Chat, CURRENT_ITEM, Gateway, ROLES, digest, payload, serial

WORKERS = 4
BASE_CONFIG = settings.config


def config(path, role):
    cfg = BASE_CONFIG(path, role)
    if role == "build":
        cfg.models["default_chat_model"].concurrent_requests = WORKERS
    return cfg


def refused(r):
    if r.get("http") != 400:
        return False
    try:
        return str(json.loads(r["receipt_raw"])["error"]["code"]) == "1301"
    except (ValueError, KeyError, TypeError):
        return False


def match(stage, messages, item):
    return stage, digest(messages), item if stage == "extract_graph" else None


def restore(g, frozen, samples):
    g.hits, g.denied, g.tried, g.prior = {}, {}, set(), Counter()
    g.locks = defaultdict(asyncio.Lock)
    g.source_runs = []
    g.successes = Counter()
    g.started_items = Counter()
    g.errors = []
    for d in [OLD, *sorted(OLD.parent.glob("GraphRAG-L_ECTQA656_shared_mixed_full_*"))]:
        if d == g.path or not (d/"requests").is_dir():
            continue
        f = read(d / (d.name + "_resolved_config.json"))
        require(not f["mock"] and all(f[k] == frozen[k] for k in
                ("method", "sources", "prompt_hash")), "Incompatible historical run")
        g.source_runs.append(d.name)
        for intent in (d/"requests").glob("*.intent"):
            receipt = intent.with_name(d.name + "_request_" + intent.stem + ".json")
            require(receipt.exists(), "Unresolved request " + intent.stem)
            r = read(receipt)
            role, body = r["role"], r["body"]
            require(not r["mock"] and not r.get("reused") and r["id"] == intent.stem
                    and r["endpoint"] == ROLES[role]["chat_completions_url"]
                    and body == payload(role, body["messages"])
                    and r["request_sha256"] == digest(body), "Receipt mismatch")
            k = match(r["stage"], body["messages"], r["sample_id"])
            if role == "online":
                g.tried.add(k)
            else:
                g.prior[k] += 1
                if refused(r):
                    g.denied[k] = r["id"]
            if r["status"] == "OK" and r.get("validated"):
                require(r["actual_model"] == ROLES[role]["model"], "Unexpected model")
                g.hits[k] = dict(r, source_run=d.name, source_sample_id=r["sample_id"])
    windows = {k[2]: r for k,r in g.hits.items() if k[0]=="extract_graph"}
    require(set(windows) == {s["chunk_id"] for s in samples} and len(windows)==697
            and sum(r["role"]=="online" for r in windows.values())==12, "Window coverage")
    require(all(k in g.denied for k,r in g.hits.items()
                if k[0]=="extract_graph" and r["role"]=="online"), "Unknown GPT window")


class ResumeChat(Chat):
    async def achat(self, prompt, history=None, **kwargs):
        g = self.gateway
        item = CURRENT_ITEM.get()
        stage = kwargs.get("name") or "extract_graph"
        messages = [*(history or []), dict(role="user", content=prompt)]
        k = match(stage, messages, item)
        g.started_items[stage] += 1
        try:
            require(stage in {"extract_graph","summarize","create_community_report"}
                    and item is not None and self.config.model == ROLES["build"]["model"], "Build stage")
            async with g.locks[k]:
                return await self.complete(stage, item, messages, k, kwargs.get("json_model"))
        except Exception as exc:
            g.errors.append([stage, item, type(exc).__name__])
            save(g.path/"pipeline_errors.json", g.errors)
            raise

    async def complete(self, stage, item, messages, k, schema):
        from graphrag.language_model.response.base import BaseModelOutput, BaseModelResponse
        from json_repair import repair_json
        g = self.gateway
        start = time.monotonic()
        hit = g.hits.get(k)
        require(hit or stage != "extract_graph", "No fresh window charges allowed")
        n = g.prior[k]
        while True:
            role = hit["role"] if hit else ("online" if k in g.denied else "build")
            logical = digest([g.live,g.binding,g.graph,None,stage,item,
                              ROLES[role]["chat_completions_url"],payload(role,messages)])
            if hit:
                require(hit["body"] == payload(role,messages), "Replay mismatch")
                g.success_cache[logical] = dict(hit, logical_id=logical)
                attempt = 1
            elif role == "online":
                require(k not in g.tried, "GPT attempt already recorded")
                g.tried.add(k)
                attempt = 1
            else:
                require(n < bg.ATTEMPTS, "Previous attempt budget exhausted")
                n += 1
                attempt = n
            args = dict(attempt=attempt, sample_id=item, role_override=role)
            if hit:
                r = g.request(stage, messages, **args)
                require(r.get("reused") or r["id"]==hit["id"], "Unexpected live replay")
            else:
                r = await asyncio.to_thread(g.request, stage, messages, **args)
            if role == "online":
                r.update(supplement="provider_refusal_1301", refusal_receipt=g.denied[k],
                         original_model=ROLES["build"]["model"])
            parsed = None
            if r["status"] == "OK":
                require(r["actual_model"] == ROLES[role]["model"], "Model mismatch")
                try:
                    if schema:
                        parsed = schema.model_validate_json(repair_json(r["content"]))
                    if stage == "extract_graph":
                        from graphrag.index.operations.extract_graph.graph_extractor import GraphExtractor
                        graph = await GraphExtractor(self)._process_results({0:r["content"]}, "<|>", "##")
                        require(graph.number_of_nodes()>0, "Empty window")
                    r["validated"] = True
                except Exception as exc:
                    r.update(status="INVALID_FORMAT", validated=False, reason=type(exc).__name__)
            g.update_record(r)
            g.progress.attempt(r)
            if r["status"] == "OK":
                if not hit:
                    g.hits[k] = dict(r,source_run=g.path.name,source_sample_id=item)
                g.successes[stage] += 1
                if stage=="extract_graph":
                    self._sample_finished(item,"SUCCESS",start,0,reused=True)
                return BaseModelResponse(output=BaseModelOutput(content=r["content"]),parsed_response=parsed)
            require(not hit, "Previously validated receipt failed")
            if role=="online":
                break
            if refused(r):
                g.denied[k] = r["id"]
                continue
            if n >= bg.ATTEMPTS:
                break
            await asyncio.sleep(min(2**(n-1),30))
        failure = dict(stage=stage,sample_id=item,role=role,attempts=attempt,
                       last_request_id=r["id"],final_status=r["status"],decision="SKIPPED_CONTINUE")
        g.logical_failures.append(failure)
        with (g.path/"skipped.jsonl").open("a",encoding="utf8") as out:
            out.write(serial(failure)+"\n")
        return BaseModelResponse(output=BaseModelOutput(content=""),parsed_response=None)


async def main():
    for role in ("build","online"):
        bg.resolve_credentials(role)
    proof = read(CHECK/"offline.json")
    require(proof["passed"], "Offline checks missing")
    docs, _, samples = bg.load_tables()
    path, prefix = run_dir()
    print(path, flush=True)
    started = time.time()
    p = bg.Progress(path,prefix,time.monotonic(),samples)
    sample_file = path/(prefix+"_samples.json")
    save(sample_file,samples)
    binding = settings.prepare(path,False,bg.ATTEMPTS,prefix)
    frozen = read(path/(prefix+"_resolved_config.json"))
    require(frozen["code"]==proof["code"], "Preflight outdated")
    extra = dict(script_sha256=sha(Path(__file__)),workers=WORKERS,
                 policy="Replay validated identical requests. GLM 1301 triggers one GPT supplement. No fresh extraction.")
    save(path/(prefix+"_config.json"),dict(resolved_config=frozen,run_binding=binding,**extra))
    g = Gateway(path,binding,live=True,file_prefix=prefix)
    g.progress, g.on_sample, g.on_send = p, p.sample, p.sending
    heartbeat = threading.Thread(target=p.heartbeat,daemon=True)
    heartbeat.start()
    status, error = "FAILED_PIPELINE", None
    try:
        restore(g,frozen,samples)
        p.write(p.progress_line(f"已验证 {len(g.hits)} 个可复用请求"))
        await bg.construct(path,p,g,docs)
        p.set_stage("核验共享图和本地索引")
        from adapters.search import check_graph
        data, report, mapping = check_graph(path)
        comm, reps = data["communities"].community, data["community_reports"].community
        require(len(mapping)==697 and p.reused==697 and len(data["documents"])==384
                and set(mapping)==set(data["text_units"].id)
                and comm.is_unique and reps.is_unique and set(comm)==set(reps)
                and len(comm)>0 and not data["community_reports"].full_content.fillna("").str.strip().eq("").any()
                and not any(report[k] for k in ("windows_without_entities","documents_without_entities",
                                              "communities_without_report"))
                and g.started_items==g.successes and g.successes["create_community_report"]==len(reps)
                and not g.errors and not g.logical_failures, "Incomplete graph")
        status = "COMPLETED"
    except BaseException as exc:
        error = exc
        raise
    finally:
        p.closed.set()
        g.client.close()
        bg.export_run(path,prefix,g,p,status,started,binding,sha(sample_file),error)
        manifest = read(path/"run.json")
        ledger = list(bg.rows(path/(prefix+"_request_ledger.jsonl")))
        gpt = [r for r in ledger if r["role"]=="online"]
        manifest.update(phase="build_with_gpt_supplement",mixed_build=True,original_run=OLD.name,
                        supplement_model=ROLES["online"]["model"],
                        supplement_backend_status=ROLES["online"]["identity_status"],
                        gpt_new_calls=sum(not r.get("reused") for r in gpt),
                        gpt_success_by_stage=Counter(r["stage"] for r in gpt if r.get("validated")),
                        successful_items=g.successes,started_items=g.started_items,errors=g.errors,**extra)
        save(path/(prefix+"_run_manifest.json"),manifest)
        save(path/"run.json",manifest)
        if status=="COMPLETED":
            save(ROOT/"shared_graph.json",dict(task_id="ect__GraphRAG-L",shared_graph_run=prefix,
                 graph_sha256=report["graph"],status=status,mixed_build=True,source_run=OLD.name,
                 counts=report["counts"],gpt_success_by_stage=manifest["gpt_success_by_stage"]))
        p.write(p.progress_line("结束状态 "+status))


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run",action="store_true",required=True)
    parser.parse_args()
    with bg.FileLock(ROOT/"results"/"build.lock",timeout=0), patch.object(settings,"Chat",ResumeChat), \
            patch.object(settings,"config",config), patch.object(bg,"config",config):
        asyncio.run(main())
