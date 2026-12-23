"""Post-freeze offline audit. Do not use these outputs as inputs to parsing."""
import csv
import json
import shutil
import sys
import time
from collections import Counter
from pathlib import Path
from statistics import median
from .freeze import HERE, ROOT, SRC, OUT, RAW, FINAL, PIN, sha, require, replay, lines, save, dump
from .parser_v2 import answer
from complextr329 import score
from temporal583.materials import read, MANIFEST


def csv_export(name, rows):
    with (OUT / name).open("x", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def verify_all():
    freeze = read(OUT / "predictions_frozen.json")
    require(
        freeze["status"] == "PREDICTIONS_FROZEN"
        and not freeze["labels_read"]
        and freeze["source_raw_sha256"] == PIN,
        "freeze",
    )
    require(
        sha(OUT / FINAL) == "cf133bfeaee582fa7351f05c83172db8711388672dfa47f0ed10d05b9ce3f404",
        "prediction drift",
    )
    for n, h in freeze["sha256"].items():
        require(sha(OUT / n) == h, n)
    require(
        sha(HERE / "parser_v2.py") == freeze["parser_sha256"] == sha(OUT / "parser_snapshot.py")
        and sha(HERE / "freeze.py") == sha(OUT / "freeze_snapshot.py"),
        "code",
    )
    require(replay(answer) == lines(OUT / FINAL), "new replay")
    require(
        sha(SRC / "run_manifest.json") == "3a97dd0e46e0e58a4cf513024aca865e926ddf6df5bb099b73d2c97ef9d18ea8",
        "source manifest",
    )
    source = read(SRC / "run_manifest.json")
    require(sha(SRC / "predictions_frozen.json") == source["prediction_freeze_sha256"], "old freeze")
    for n, h in {**source["sha256"], **source["scores_sha256"]}.items():
        require(sha(SRC / n) == h, n)
    require(sha(score.PACKAGE / "manifest.json") == MANIFEST, "handoff version")
    hashes = read(score.PACKAGE / "manifest.json")["files"]
    for n in ("score_answers.py", "native_dyg_evaluate.py", "return_template.json"):
        require(sha(score.PACKAGE / n) == hashes[n]["sha256"], n)
    for name in ("queries.jsonl", "windows.jsonl"):
        require(sha(score.BASE / "input" / name) == hashes["data/complextr112/" + name]["sha256"], name)
    _, raw, old, native, delivered = score.verify(SRC, score.by_id(score.BASE / "input/queries.jsonl"))
    final = score.by_id(OUT / FINAL)
    require(set(final) == set(old), "IDs")
    return freeze, raw, old, final, native, delivered, hashes


def check_delivery(raw, native, sent):
    import tiktoken

    cfg = read(SRC / "resolved_config.json")
    for n in ("tgrag/src/core/querying.py", "tgrag/src/utils/helpers.py", "tgrag/src/temporal_graphrag.py"):
        require(sha(ROOT / n) == cfg["source_sha256"][n], n)
    require(tiktoken.__version__ == cfg["common"]["tiktoken_version"], "version")
    enc = tiktoken.encoding_for_model("gpt-4o-mini")
    windows = {x["chunk_id"]: x for x in lines(score.BASE / "input/windows.jsonl")}
    sizes = {k: len(enc.encode(v["text"])) for k, v in windows.items()}
    capacity = score.by_id(SRC / "capacity_drops.jsonl")
    runtime = score.by_id(SRC / "query_runtime.jsonl")
    requests = {
        r["id"]: r
        for r in lines(SRC / "request_ledger.jsonl")
        if r["stage"] == "online" and r["template"] == "local_rag_response"
    }
    checks = {}
    for k, info in native.items():
        limit = runtime[k]["query_param"]["local_max_token_for_text_unit"]
        require(limit == 4000 and runtime[k]["query_param"]["top_k"] == 50, "parameter")
        c, d = capacity[k], sent[k]
        rank = info["native_source_ranking"]
        ids = [x["window_id"] for x in rank]
        for j, x in enumerate(rank, 1):
            require(
                x["rank"] == j
                and all(x[key] == windows[x["window_id"]][key] for key in ("document_id", "start", "end")),
                "rank",
            )
        require(info["document_ids"] == list(dict.fromkeys(windows[w]["document_id"] for w in ids)), "native")
        used = 0
        chosen = []
        for w in ids:
            if used + sizes[w] > limit:
                break
            chosen.append(w)
            used += sizes[w]
        stopped = ids[len(chosen) :]
        require(
            chosen == c["selected"] == [x["window_id"] for x in d["evidence"]]
            and stopped == c["drops"]["text_quota"],
            k,
        )
        require(d["document_ids"] == list(dict.fromkeys(windows[w]["document_id"] for w in chosen)), k)
        if d["sent"]:
            req = requests[d["request_id"]]
            msgs = req["body"]["messages"]
            require(
                req["query_id"] == k
                and msgs[-1]["content"] == raw[k]["question"]
                and d["context"] in msgs[0]["content"],
                k,
            )
            for x in d["evidence"]:
                require(
                    x["text"]
                    == windows[x["window_id"]]["text"]
                    == d["context"][x["context_start"] : x["context_end"]],
                    k,
                )
        checks[k] = dict(
            limit=limit,
            used=used,
            remaining=limit - used,
            ids=ids,
            chosen=chosen,
            stopped=stopped,
            common_drop=bool(c["drops"]["common_capacity"] or c["drops"]["pre_send_rejection"]),
            evidence_proxy=c["evidence_proxy_tokens"],
            request_proxy=c["request_proxy_tokens"],
        )
    return checks, windows, sizes


def loss_audit(checks, windows, sizes, labels, native, sent, old, final, raw):
    rows = []
    for k, info in native.items():
        ref = labels[k]["reference_document_ids"][0]
        if (
            info["status"] != "KNOWN"
            or sent[k]["status"] != "KNOWN"
            or ref not in info["document_ids"]
            or ref in sent[k]["document_ids"]
        ):
            continue
        v = checks[k]
        ids = v["ids"]
        block = v["stopped"][0]
        left = v["remaining"]
        targets = [w for w in ids if windows[w]["document_id"] == ref]
        first = targets[0]
        require(
            all(w in v["stopped"] for w in targets) and not v["common_drop"] and sizes[block] > left,
            "lost source",
        )
        # Counterfactuals use the existing ranking only. No requests, no new answer predictions.
        available = left
        skip = []
        for w in v["stopped"]:
            if sizes[w] <= available:
                skip.append(w)
                available -= sizes[w]
        rows.append(
            dict(
                query_id=k,
                question=raw[k]["question"],
                reference_document_id=ref,
                first_ref_doc_rank=info["document_ids"].index(ref) + 1,
                first_ref_window_rank=ids.index(first) + 1,
                reference_windows="|".join(targets),
                first_ref_window_tokens=sizes[first],
                selected_count=len(v["chosen"]),
                used_tokens=v["used"],
                remaining_tokens=left,
                quota=v["limit"],
                blocking_window=block,
                blocking_tokens=sizes[block],
                blocking_rank=ids.index(block) + 1,
                reason="first_overflow" if block == first else "after_early_stop",
                any_ref_window_fits=any(sizes[w] <= left for w in targets),
                simulated_skip_would_deliver=bool(set(targets) & set(skip)),
                prefix_tokens_to_first_ref=sum(sizes[w] for w in ids[: ids.index(first) + 1]),
                evidence_proxy=v["evidence_proxy"],
                request_proxy=v["request_proxy"],
                v1=old[k]["status"],
                v2=final[k]["status"],
                request_status=raw[k]["status"],
            )
        )
    require(len(rows) == 123, "loss count")
    return rows, dict(
        n=len(rows),
        reason=Counter(x["reason"] for x in rows),
        any_fits=sum(x["any_ref_window_fits"] for x in rows),
        skip_only=sum(x["simulated_skip_would_deliver"] for x in rows),
        median_remaining=median(x["remaining_tokens"] for x in rows),
        median_ref_rank=median(x["first_ref_window_rank"] for x in rows),
        median_prefix=median(x["prefix_tokens_to_first_ref"] for x in rows),
        fixed_prefix_simulation={
            str(limit): sum(x["prefix_tokens_to_first_ref"] <= limit for x in rows)
            for limit in (4000, 6000, 8000)
        },
        max_evidence_proxy=max(x["evidence_proxy"] for x in rows),
        max_request_proxy=max(x["request_proxy"] for x in rows),
        v1=Counter(x["v1"] for x in rows),
        v2=Counter(x["v2"] for x in rows),
    )


def main():
    sys.addaudithook(score.offline)
    freeze, raw, old, final, native, sent, hashes = verify_all()
    checks, windows, sizes = check_delivery(raw, native, sent)
    print("Verified all spans, IDs, frozen inputs, rankings and delivery quotas")
    if (OUT / "run_manifest.json").exists():
        for n, h in read(OUT / "run_manifest.json")["sha256"].items():
            require(sha(OUT / n) == h, n)
        print("Already scored, hashes verified")
        return
    # This is the first access to reference labels in the offline workflow.
    require(sha(score.PACKAGE / score.LABEL) == hashes[score.LABEL]["sha256"], "label hash")
    labels = score.by_id(score.PACKAGE / score.LABEL)
    scores, rows, retrieval = score.calculate(OUT, score.PACKAGE, raw, final, native, sent)
    prior = read(SRC / "scores.json")
    v1 = {x["query_id"]: x for x in prior["per_question"]}
    v2 = {x["query_id"]: x for x in scores["per_question"]}
    require(v1.keys() == v2.keys() == final.keys() and len(rows) == 329, "score IDs")
    losses, loss_summary = loss_audit(checks, windows, sizes, labels, native, sent, old, final, raw)
    loss_ids = {x["query_id"] for x in losses}
    transitions = []
    for k, x in old.items():
        y = final[k]
        ref = labels[k]["reference_document_ids"][0]
        group = (
            "unknown"
            if sent[k]["status"] != "KNOWN"
            else "delivered"
            if ref in sent[k]["document_ids"]
            else "quota_loss"
            if k in loss_ids
            else "not_retrieved"
        )
        transitions.append(
            dict(
                query_id=k,
                question=raw[k]["question"],
                old_status=x["status"],
                new_status=y["status"],
                old_rule=x["rule"],
                new_rule=y["rule"],
                old_answer=x["final_answer"],
                new_answer=y["final_answer"],
                old_abstention=x.get("abstention_text"),
                new_abstention=y.get("abstention_text"),
                source_disclaimer_reversal=y["rule"] == "asserted_after_source_disclaimer",
                old_hit=v1[k]["Accuracy_contains_gold"],
                new_hit=v2[k]["Accuracy_contains_gold"],
                context=group,
                raw_response=raw[k]["raw_response"],
            )
        )
    ab = [r for r in transitions if r["old_status"] == "ABSTAIN"]
    require(len(ab) == 201, "abstentions")
    summary = dict(
        original=SRC.name,
        derived=OUT.name,
        n=len(rows),
        quota_loss=loss_summary,
        status_changes=Counter(x["old_status"] + " -> " + x["new_status"] for x in transitions),
        old_abstentions=Counter(x["new_status"] for x in ab),
        old_abstentions_context=Counter(x["context"] for x in ab),
        new_abstentions_context=Counter(x["context"] for x in transitions if x["new_status"] == "ABSTAIN"),
        hits_by_transition=Counter(
            x["old_status"] + " -> " + x["new_status"] for x in transitions if x["new_hit"]
        ),
        changed_from_abstention=[x["query_id"] for x in ab if x["new_status"] != "ABSTAIN"],
        original_metrics=prior["Common_percent"],
        updated_metrics=scores["Common_percent"],
        gains=sum(x["new_hit"] > x["old_hit"] for x in transitions),
        losses=sum(x["new_hit"] < x["old_hit"] for x in transitions),
        original_hits=prior["Common_correct_contains_gold"],
        updated_hits=scores["Common_correct_contains_gold"],
        multi=scores["multi_answer_subset"],
        original_reference=scores["OriginalReference_percent"],
        original_status=prior["statuses"],
        updated_status=scores["statuses"],
        native=scores["DyG_native_percent"],
    )
    print(json.dumps(summary, ensure_ascii=False, indent=1))
    require(retrieval == read(SRC / "retrieval_metrics.json"), "changed retrieval")
    require(
        scores["full_response_diagnostic_percent"] == prior["full_response_diagnostic_percent"],
        "changed visible responses",
    )
    # Preserve wire evidence unchanged; only derived parsing and scoring metadata change.
    for n in [
        RAW,
        "raw_frozen.json",
        "query_runtime.jsonl",
        "delivered_evidence.jsonl",
        "native_ranking.jsonl",
        "capacity_drops.jsonl",
        "request_ledger.jsonl",
        "prompt_manifest.json",
        "construction_cost.json",
    ]:
        shutil.copyfile(SRC / n, OUT / n)
        require(sha(OUT / n) == sha(SRC / n), n)
    score.write_results(OUT, scores, rows, retrieval)
    save(OUT / "audit_summary.json", summary)
    csv_export("quota_losses_123.csv", losses)
    csv_export("abstentions_201.csv", ab)
    csv_export("transitions_329.csv", transitions)
    dump(
        OUT / "failures.jsonl",
        (
            dict(
                query_id=k,
                status=r["status"],
                rule=r["rule"],
                reason=raw[k]["failure_reason"],
                requests=raw[k]["request_ids"],
                abstention_text=r.get("abstention_text"),
            )
            for k, r in final.items()
            if r["status"] != "PARSED"
        ),
    )
    cfg = read(SRC / "resolved_config.json")
    cfg.update(
        original_parser=cfg["parser_sha256"],
        parser_version=freeze["version"],
        parser_sha256=freeze["parser_sha256"],
        offline_derivation=True,
        original=SRC.name,
        additional_api_calls=0,
        raw_freeze_scope="raw_frozen.json is the historical v1 pre-parse record. Derived predictions are locked separately.",
    )
    patch = (SRC / "official_commit_and_patch.diff").read_bytes()
    for name in ("freeze.py", "parser_v2.py", "audit.py", "test_parser.py"):
        p = HERE / name
        cfg["source_sha256"]["complextr_review/" + name] = sha(p)
        src = p.read_text(encoding="utf8").splitlines()
        rel = "complextr_review/" + name
        patch += (
            "\ndiff --git a/"
            + rel
            + " b/"
            + rel
            + "\nnew file mode 100644\n--- /dev/null\n+++ b/"
            + rel
            + f"\n@@ -0,0 +1,{len(src)} @@\n"
            + "".join("+" + line + "\n" for line in src)
        ).encode()
    (OUT / "official_commit_and_patch.diff").write_bytes(patch)
    shutil.copyfile(HERE / "audit.py", OUT / "audit_snapshot.py")
    save(OUT / "resolved_config.json", cfg)
    from tgqa.reports import latency

    usage = read(SRC / "provider_usage_and_latency.json")
    usage.update(
        status_counts=scores["statuses"],
        status_rates={k: v / 329 for k, v in scores["statuses"].items()},
        parse_rules=Counter(r["rule"] for r in final.values()),
        final_answer_characters=latency(len(r["final_answer"]) for r in final.values()),
        additional_calls=0,
        usage_scope="Original online run only. Reused without new model calls.",
    )
    save(OUT / "provider_usage_and_latency.json", usage)
    required = read(score.PACKAGE / "return_template.json")["required_per_run"]
    require(all((OUT / n).is_file() for n in required if n != "run_manifest.json"), "handoff")
    verify_all()
    save(
        OUT / "run_manifest.json",
        dict(
            status="SCORED",
            scored=True,
            offline_replay=True,
            source_run=SRC.name,
            method="TG-RAG",
            dataset="ComplexTR329",
            questions=329,
            original_manifest_sha256=sha(SRC / "run_manifest.json"),
            parser_sha256=freeze["parser_sha256"],
            frozen_at=freeze["frozen_at"],
            prediction_freeze_sha256=sha(OUT / "predictions_frozen.json"),
            labels_read_during_parsing=False,
            labels_read_during_scoring=True,
            model_calls_added=0,
            network_calls=0,
            label_sha256=hashes[score.LABEL]["sha256"],
            ended=time.time(),
            statuses=freeze["statuses"],
            required_per_run=required,
            sha256={p.name: sha(p) for p in OUT.iterdir() if p.is_file()},
        ),
    )
    print("SCORED", OUT)


if __name__ == "__main__":
    main()
