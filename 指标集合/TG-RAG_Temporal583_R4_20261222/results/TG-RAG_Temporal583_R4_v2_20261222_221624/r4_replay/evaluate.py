"""Pass 2. Validate the frozen spans first. Use the pinned offline scorer only."""
import argparse
import csv
import importlib.util
import json
import re
import shutil
import statistics
import sys
import time
from collections import Counter
from .freeze import ROOT, SOURCE, PREFIX, SOURCE_LOCK, RAW, FINAL, PARSER, check, validate, sha, read, save, by_id, dump_rows

PACKAGE = ROOT.parent/"Temporal583_ComplexTR329_基线补实验交接_20261207"
MANIFEST = "8ac6e04c60a2d43b9626d5ba7bb8e6dc8ad1243e47dacbe90c31a4d45fa056bd"
LABEL = "evaluation/temporal583_labels.jsonl"


def offline(event,args):
    if event in ("socket.connect","socket.getaddrinfo","subprocess.Popen"):
        raise PermissionError("Offline only")


def table(path, rows):
    with path.open("x", encoding="utf-8-sig", newline="") as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def evaluate(name, expected_hash):
    check(re.fullmatch(PREFIX+r"\d{8}_\d{6}",name),"Invalid replay name")
    folder=ROOT/"results"/name
    freeze=folder/"predictions_frozen.json"
    check(sha(freeze)==expected_hash, "Freeze digest mismatch")
    meta=read(freeze)
    check(meta["status"]=="PREDICTIONS_FROZEN" and meta["labels_read"] is False
          and meta["questions"]==583 and meta["parent"]==SOURCE.name and
          meta["parser_sha256"]==sha(PARSER), "Freeze check failed")
    check(sha(SOURCE/"predictions_frozen.json")==SOURCE_LOCK and
          meta["source_raw_sha256"]==sha(SOURCE/RAW), "Source mismatch")
    check(not (folder/"run_manifest.json").exists(),"Already scored")
    for n,h in meta["sha256"].items():
        check(sha(folder/n)==h,n)
    raw=by_id(SOURCE/RAW)
    new=by_id(folder/FINAL)
    check(raw.keys()==new.keys(), "Question mismatch")
    for i,x in new.items():
        validate(x,raw[i])
    check(sha(PACKAGE/"manifest.json")==MANIFEST, "Package drift")
    files=read(PACKAGE/"manifest.json")["files"]
    for n in ("score_answers.py","return_template.json","data/temporal305/queries.jsonl",
              "data/temporal305/documents.jsonl"):
        check(sha(PACKAGE/n)==files[n]["sha256"],n)
    queries=by_id(PACKAGE/"data/temporal305/queries.jsonl")
    check(queries.keys()==raw.keys() and all(queries[i]["question"]==raw[i]["question"] for i in raw),
          "Source question mismatch")

    # Only now may the scoring process access the original scores or evaluation labels.
    parent=read(SOURCE/"run_manifest.json")
    original_hashes=parent["sha256"] | parent["scores_sha256"]
    for n,h in original_hashes.items():
        check(sha(SOURCE/n)==h,n)
    check(sha(PACKAGE/LABEL)==files[LABEL]["sha256"],"Label checksum")
    gold=by_id(PACKAGE/LABEL)
    check(gold.keys()==raw.keys(),"Label IDs")
    spec=importlib.util.spec_from_file_location("handoff_scorer",PACKAGE/"score_answers.py")
    scorer=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(scorer)
    old=scorer.score(PACKAGE,"Temporal583",SOURCE/FINAL)
    original=read(SOURCE/"scores.json")
    check(all(original[k]==v for k,v in old.items()),"Old score mismatch")
    scores=scorer.score(PACKAGE,"Temporal583",folder/FINAL)
    check(scores["statuses"]==meta["statuses"],"New status mismatch")
    from tgqa.score import doc_scores, literal, METRICS
    docs={x["document_id"]:x["text"] for x in scorer.read_jsonl(PACKAGE/"data/temporal305/documents.jsonl")}
    delivered=by_id(SOURCE/"delivered_evidence.jsonl")
    native=by_id(SOURCE/"native_ranking.jsonl")
    prev={str(x["query_id"]):x for x in old["per_question"]}
    csv_rows, changes=[],[]
    transitions={k:Counter() for k in old["statuses"]}
    for answer in scores["per_question"]:
        i=str(answer["query_id"])
        x,y=prev[i],new[i]
        transitions[x["status"]][y["status"]]+=1
        ref=gold[i]
        diagnostic=scorer.common_score(raw[i]["raw_response"],ref["answer"])
        row=dict(**answer,question=raw[i]["question"],raw_response_id=y["raw_response_id"],
                 **{"full_response_"+k:v for k,v in diagnostic.items()})
        refs=set(ref["reference_document_ids"])
        for label,obj in (("Native",native[i]),("Delivered",delivered[i])):
            check(obj["status"]=="KNOWN",i)
            row.update({label+"_"+k:v for k,v in doc_scores(obj["document_ids"],refs).items()})
        facts=literal(ref["evidence"],refs,delivered[i]["evidence"],docs)
        check(facts,i)
        row.update({"Literal_"+k:v for k,v in facts.items()})
        csv_rows.append(row)
        changes.append(dict(query_id=i,old_status=x["status"],new_status=y["status"],
                       old_answer=x["final_answer"],new_answer=y["final_answer"],new_rule=y["rule"],
                       old_hit=x["Accuracy_contains_gold"],new_hit=answer["Accuracy_contains_gold"],
                       old_EM=x["EM"],new_EM=answer["EM"],old_F1=x["F1"],new_F1=answer["F1"],
                       abstention_text=y.get("abstention_text",""),question=raw[i]["question"],
                       visible_response=raw[i]["raw_response"]))
    retrieval=read(SOURCE/"retrieval_metrics.json")
    for group in ("Native","Delivered","Literal"):
        for k,v in retrieval[group]["full_mean"].items():
            check(abs(statistics.mean(row[group+"_"+k] for row in csv_rows)-v)<1e-12,group+k)
    scores.update(scorer_sha256=sha(PACKAGE/"score_answers.py"),
                  full_response_diagnostic_percent={
                      k:100*statistics.mean(row["full_response_"+k] for row in csv_rows) for k in METRICS})
    check(scores["full_response_diagnostic_percent"]==original["full_response_diagnostic_percent"],"Raw drift")
    # All source artifacts are read-only. Copy unchanged evidence and provenance.
    reused=[RAW,"native_ranking.jsonl","delivered_evidence.jsonl","request_ledger.jsonl",
            "retrieval_metrics.json","construction_cost.json","capacity_drops.jsonl",
            "prompt_manifest.json","official_commit_and_patch.diff"]
    for n in reused:
        shutil.copyfile(SOURCE/n,folder/n)
        check(sha(folder/n)==original_hashes[n], n)
    code=folder/"r4_replay"
    code.mkdir()
    for p in PARSER.parent.glob("*.py"):
        shutil.copyfile(p,code/p.name)
    cfg=read(SOURCE/"resolved_config.json")
    cfg["offline_replay"]=dict(parent=SOURCE.name,source_prediction_freeze=expected_hash,
        nonanswer_policy=meta["nonanswer_policy"],parser_version=meta["parser_version"],
        source_files={p.name:sha(p) for p in code.glob("*.py")}, unchanged_files=reused,
        note="Original model usage and parameters are inherited. No new retrieval, provider calls or model charges.")
    save(folder/"resolved_config.json",cfg)
    usage=read(SOURCE/"provider_usage_and_latency.json")
    usage.update(parse_rules=meta["rules"],status_counts=meta["statuses"],
                 status_rates={k:v/583 for k,v in meta["statuses"].items()},
                 inherited_usage_from=SOURCE.name,new_requests=0,additional_cost=0)
    save(folder/"provider_usage_and_latency.json",usage)
    dump_rows(folder/"failures.jsonl",(dict(query_id=i,status=y["status"],reason=y["rule"],
              raw_response_id=y["raw_response_id"],requests=raw[i]["request_ids"],
              retry_count=raw[i]["retry_count"],abstention_text=y.get("abstention_text"))
              for i,y in new.items() if y["status"]!="PARSED"))
    save(folder/"scores.json",scores)
    table(folder/"per_question_scores.csv",csv_rows)
    table(folder/"comparison.csv",changes)
    def summary(report):
        per=report["per_question"]
        return dict(percent=report["Common_percent"],statuses=report["statuses"],
                    hits=report["Common_correct_contains_gold"],EM=sum(z["EM"] for z in per),
                    hits_on_abstentions=sum(z["Accuracy_contains_gold"] for z in per if z["status"]=="ABSTAIN"),
                    hits_with_zero_token_overlap=sum(z["Accuracy_contains_gold"] for z in per if not z["F1"]))
    comparison=dict(original=summary(old),replay=summary(scores),transition=transitions,
                    delta_percentage_points={k:scores["Common_percent"][k]-old["Common_percent"][k] for k in METRICS},
                    lost_hits=sum(c["old_hit"]>c["new_hit"] for c in changes),
                    gained_hits=sum(c["new_hit"]>c["old_hit"] for c in changes),
                    retrieval_unchanged=True, full_response_unchanged=True, denominator=583)
    save(folder/"comparison.json",comparison)
    required=read(PACKAGE/"return_template.json")["required_per_run"]
    check(all((folder/n).is_file() for n in required if n!="run_manifest.json"),"Incomplete outputs")
    for n,h in original_hashes.items():
        check(sha(SOURCE/n)==h, "Original changed: "+n)
    check(sha(freeze)==expected_hash and sha(folder/FINAL)==meta["sha256"][FINAL],"Frozen outputs changed")
    hashes={p.relative_to(folder).as_posix():sha(p) for p in folder.rglob("*") if p.is_file()}
    save(folder/"run_manifest.json",dict(dataset="Temporal583",method="TG-RAG",status="SCORED",scored=True,
         parent=SOURCE.name,questions=583,labels_read_during_parsing=False,labels_read_during_scoring=True,
         frozen_at=meta["frozen_at"],ended=time.time(),parser_sha256=meta["parser_sha256"],
         scorer_sha256=scores["scorer_sha256"],label_sha256=files[LABEL]["sha256"],sha256=hashes,
         statuses=scores["statuses"],required_per_run=required,additional_model_calls=0))
    print(json.dumps(comparison,ensure_ascii=False,indent=2))


if __name__=="__main__":
    sys.addaudithook(offline)
    cli=argparse.ArgumentParser()
    cli.add_argument("folder")
    cli.add_argument("freeze_sha256")
    args=cli.parse_args()
    evaluate(args.folder,args.freeze_sha256)
