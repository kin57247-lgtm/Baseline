"""Publish a new, offline-only handoff from an already frozen and scored run."""
import csv
import json
import shutil
import hashlib
import zipfile
from collections import Counter
from pathlib import Path

from .replay_r4 import ORIGINAL, WORK, RUN, PRIMARY, current, ev, log

BASE = log.RUN
MID = BASE / "shared_graph"
GRAPH = BASE / "shared_graph_160"
ONLINE = BASE.parent / RUN
PROTOCOL = ev.data.HANDOFF
NAME = ORIGINAL.name + "_R4v2"
OUT = WORK / "staging" / NAME


def copy(source: Path, target: Path) -> None:
    target.parent.mkdir(exist_ok=True, parents=True)
    shutil.copyfile(source, target)
    assert log.checksum(source) == log.checksum(target), source


def request_audit() -> tuple[list, dict]:
    rows = []
    groups = {}
    changes = []
    by_id = {}
    for phase, source in [("base", BASE), ("terra", MID), ("supplement", GRAPH), ("query", ONLINE)]:
        name = (RUN + "_" if phase == "query" else "") + "request_ledger.jsonl"
        batch = ev.jsonl(source / name)
        groups[phase] = len(batch)
        for r in batch:
            rid = r["request_id"]
            rel = Path(r["record"])
            assert rid not in by_id and not rel.is_absolute() and rel.parent == Path("requests")
            rec = log.read(source / rel)
            for key in ("request_id", "item", "status", "stage", "fingerprint", "http_status"):
                assert rec[key] == r[key], (key, rid)
            assert rec["request"]["messages"] and rec["request"]["model"] == r["model"]
            assert not set(rec["request"]) & {"api_key", "headers", "authorization"}
            copy(source / rel, OUT / rel)
            by_id[rid] = r
        rows.extend(batch)
    assert groups == dict(base=158, terra=4, supplement=10, query=658)
    assert len(rows) == len(set(r["record"] for r in rows)) == 830
    old = {r["request_id"]: r for r in ev.jsonl(ORIGINAL / "request_ledger.jsonl")}
    delta = set(by_id) - set(old)
    assert delta == {r["request_id"] for r in ev.jsonl(MID / "request_ledger.jsonl")}
    assert len(old) == 826 and all(by_id[rid] == r for rid, r in old.items())
    windows = ev.jsonl(GRAPH / "windows.jsonl")
    assert (
        len(windows)
        == len({w["request_id"] for w in windows})
        == len({w["chunk_id"] for w in windows})
        == 160
    )
    assert len({w["document_id"] for w in windows}) == 112
    for w in windows:
        r = by_id[w["request_id"]]
        assert w["status"] == "EXTRACTED" and r["status"] == "OK" and r["model"] == w["model"]
        if r["request_id"] in delta:
            origin = by_id[w["original_refusal"]]
            assert r["model"] == "gpt-5.6-terra" and r["http_status"] == 200
            assert (
                origin["request_id"] == r["construction_refusal"] and origin["http_status"] == 400
            )
            assert r["item"] == origin["item"] == w["document_id"]
            changes.append(dict(**w, record=r["record"], sha256=log.checksum(OUT / r["record"])))
    assert len(changes) == 4
    audit = dict(
        **groups,
        construction_requests=172,
        ledger_total=len(rows),
        unique_request_ids=len(by_id),
        unmatched_aggregate_requests=0,
        added_terra_requests=changes,
    )
    for row in ev.jsonl(OUT / "raw_predictions.jsonl"):
        for stage, rid in row["request_ids"].items():
            r = by_id[rid]
            assert (r["stage"], r["item"], r["status"]) == (stage, row["query_id"], "OK")
        assert row["request_ids"]["answer"] == row["raw_response_id"]
        rec = log.read(OUT / by_id[row["raw_response_id"]]["record"])
        assert rec["receipt"]["choices"][0]["message"]["content"] == row["raw_response"]
    log.write(OUT / "request_ledger.jsonl", rows, lines=True)
    stages = {
        k: log.summary([r for r in rows if r["stage"] == k]) for k in ("build", "keyword", "answer")
    }
    assert stages["build"] == log.read(GRAPH / "combined_build_usage.json")
    assert [stages[k]["requests"] for k in ("build", "keyword", "answer")] == [172, 329, 329]
    models = {
        k: log.summary([r for r in rows if r["stage"] == "build" and r["model"] == k])
        for k in stages["build"]["models"]
    }
    log.write(
        OUT / "construction_cost.json",
        dict(
            **stages["build"],
            by_model=models,
            scope="Shared build counted once. Unknown monetary amounts remain null.",
            phases={
                k: log.read(folder / "construction_cost.json")
                for k, folder in (("base", BASE), ("terra", MID), ("supplement", GRAPH))
            },
        ),
    )
    log.write(
        OUT / "provider_usage_and_latency.json",
        dict(
            total=log.summary(rows),
            stages=stages,
            construction=stages["build"],
            online_query=log.read(ONLINE / (RUN + "_provider_usage_and_latency.json")),
            combined_request_ledger_records=len(rows),
            notes="Historical calls only. Reasoning is part of output. Unknown costs are not zero.",
        ),
    )
    log.write(OUT / "construction/request_reconciliation.json", audit)
    log.write(
        OUT / "construction/request_reconciliation.txt",
        "158 initial + 4 Terra adjudications + 10 supplementary = 172 build attempts.\n"
        "329 keywords + 329 answers = 658 online attempts. 830 unique requests and matching records.\n"
        "All build usage fields match combined_build_usage.json. No new requests.\n",
        text=True,
    )
    return rows, audit


def attach_sources() -> dict:
    for f in BASE.iterdir():
        if f.is_file():
            copy(f, OUT / "construction/base" / f.name)
    for source, folder in ((MID, "terra"), (GRAPH, "shared_graph_160")):
        for f in source.iterdir():
            if f.is_file():
                copy(f, OUT / "construction" / folder / f.name)
    for name in ["windows.jsonl", "build_manifest.json", "combined_build_usage.json"]:
        copy(GRAPH / name, OUT / "construction" / name)
    graph = log.read(GRAPH / "build_manifest.json")
    assert graph["status"] == "complete" and graph["missing_extractions"] == []
    assert log.checksum(GRAPH / "windows.jsonl") == graph["window_sha256"]
    for name, sha in graph["files"].items():
        rel = Path("storage/complextr329") / name
        assert log.checksum(GRAPH / rel) == sha
        copy(GRAPH / rel, OUT / "shared_graph" / rel)
    assert len(graph["files"]) == 12
    cfg = log.read(ONLINE / (RUN + "_config.json"))
    assert cfg["graph_id"] == graph["graph_id"] and cfg["input_hashes"] == graph["input_hashes"]
    cfg.update(
        packaged_graph="shared_graph/storage/complextr329",
        construction_config="construction/base/resolved_config.json",
        extraction_model_windows=graph["models"],
        parse_rule_version=ev.VERSION,
    )
    log.write(OUT / "resolved_config.json", cfg)
    copy(BASE / "official_commit_and_patch.diff", OUT / "official_commit_and_patch.diff")
    copy(ONLINE / (RUN + "_run_manifest.json"), OUT / "query_run_manifest.json")
    prompt = log.read(BASE / "prompt_manifest.json")
    original = log.read(ONLINE / (RUN + "_prompt_manifest.json"))
    entries = []
    for key, obj in prompt["templates"].items():
        assert original[key] == obj["value"] and log.digest(obj["value"]) == obj["sha256"]
        stage = (
            "keyword"
            if key.startswith("keywords")
            else "answer"
            if key in ("kg_query_context", "rag_response")
            else "build"
        )
        entries.append(
            dict(
                role=stage,
                template_name=key,
                official_template_path="lightrag/prompt.py",
                official_commit=prompt["official_commit"],
                template_sha256=obj["sha256"],
                native_response_type=prompt["response_type"],
                expanded_system_and_user_messages_reference=f"request_ledger.jsonl (stage={stage}) -> record -> request.messages",
                allowed_adapter_diff="No change to native templates. See official_commit_and_patch.diff.",
            )
        )
    log.write(OUT / "prompt_manifest.json", dict(**prompt, entries=entries))
    copy(
        ONLINE / (RUN + "_prompt_manifest.json"),
        OUT / "audit/query_original" / (RUN + "_prompt_manifest.json"),
    )
    for f in (ORIGINAL / "audit/query_original").iterdir():
        copy(f, OUT / "audit/query_original" / f.name)
    for name in (
        ev.FINAL,
        "per_question_scores.csv",
        "scores.json",
        "failures.jsonl",
        "run_manifest.json",
        "request_ledger.jsonl",
        "handoff_manifest.json",
    ):
        copy(ORIGINAL / name, OUT / "audit/v1" / name)
    for name in (
        "return_template.json",
        "metrics_protocol_zh.txt",
        "score_answers.py",
        "native_dyg_evaluate.py",
    ):
        copy(PROTOCOL / name, OUT / "protocol" / name)
    for name in (
        "evaluate.py",
        "ledger.py",
        "dataset.py",
        "__init__.py",
        "replay_r4.py",
        "test_span_replay.py",
        "publish_r4.py",
    ):
        copy(Path(__file__).with_name(name), OUT / "audit/code" / name)
    return graph


def main() -> None:
    if not __debug__:
        raise RuntimeError("Assertions must be enabled")
    target = BASE / "handoff" / NAME
    archive = target.with_suffix(".zip")
    assert not target.exists() and not archive.exists()
    replay = log.read(WORK / "replay_summary.json")
    assert replay["frozen_sha256"] == log.checksum(WORK / "frozen.json")
    audit = log.read(WORK / "frozen.json")
    snap = WORK / audit["methods"][PRIMARY]["snapshot"]
    assert ev.verify(snap) == audit["methods"][PRIMARY]["freeze"]
    assert log.checksum(snap / "scores.json") == replay["methods"][PRIMARY]["score_sha256"]
    OUT.mkdir(exist_ok=True, parents=True)
    for path in snap.iterdir():
        if path.is_file():
            copy(path, OUT / path.name)
    graph = attach_sources()
    rows, account = request_audit()
    report = log.read(OUT / "scores.json")
    raw = ev.jsonl(OUT / "raw_predictions.jsonl")
    finals = ev.jsonl(OUT / ev.FINAL)
    joint = list(zip(raw, finals, report["per_question"], strict=True))
    failures = [r for r in rows if r["status"] != "OK"]
    template = log.read(PROTOCOL / "return_template.json")
    for p in log.read(OUT / "prompt_manifest.json")["entries"]:
        assert set(template["prompt_manifest_fields"]) <= p.keys()
    for r, a, s in joint:
        assert (
            r["query_id"] == a["query_id"] == s["query_id"] and r["graph_id"] == graph["graph_id"]
        )
        assert set(template["final_answer_fields"]) <= a.keys() and a["status"] == s["status"]
        assert s["final_answer"] == a["final_answer"]
        if a["status"] == "PARSED":
            assert (
                r["raw_response"][a["start"] : a["end"]] == a["final_answer"] and a["final_answer"]
            )
        else:
            failures.append(
                dict(
                    stage="answer_extraction",
                    query_id=a["query_id"],
                    status=a["status"],
                    reason=a["rule"],
                    request_ids=r["request_ids"],
                )
            )
    log.write(OUT / "failures.jsonl", failures, lines=True)
    with (OUT / "per_question_scores.csv").open(encoding="utf-8-sig", newline="") as stream:
        csv_rows = list(csv.DictReader(stream))
    assert len(csv_rows) == len(joint) == 329 and all(
        a["query_id"] == b["query_id"] and a["final_answer"] == b["final_answer"]
        for a, b in zip(csv_rows, finals)
    )
    scoring = {k: v for k, v in report.items() if k != "per_question"}
    log.write(OUT / "metrics.json", scoring)
    original = log.read(ORIGINAL / "run_manifest.json")
    counts = report["statuses"]
    log.write(
        OUT / "run_manifest.json",
        dict(
            method=PRIMARY,
            dataset="ComplexTR329",
            graph_id=graph["graph_id"],
            construction=original["construction"],
            query=original["query"],
            request_records=account,
            source_handoff=ORIGINAL.name,
            source_manifest_sha256=log.checksum(ORIGINAL / "handoff_manifest.json"),
            scoring=dict(
                version=ev.VERSION,
                status="OFFLINE_RESCORED",
                valid_predictions=counts["PARSED"],
                statuses=counts,
                denominator=329,
                freeze_sha256=log.checksum(OUT / "freeze.json"),
                score_sha256=log.checksum(OUT / "scores.json"),
            ),
            offline_replay=dict(
                frozen=audit["created"],
                scored=replay["created"],
                methods=list(audit["methods"]),
                unavailable=audit["unavailable"],
                parser_sha256=log.checksum(OUT / "parser.py"),
                model_calls=0,
                network_calls=0,
            ),
        ),
    )
    common = report["Common_percent"]
    note = f"""# LightRAG-H · ComplexTR329 离线重评交付说明

运行 {RUN}，解析器 {ev.VERSION}。原始问答全部完成。共享图覆盖 112 篇文档、160 个已抽取窗口，共 3,817 个节点、4,172 条边。图 ID 为 {graph['graph_id']}。

## 评分结果
按全部 329 题计分。提取成功 {counts['PARSED']} 题，模型回复表示信息不足或拒答 {counts['REFUSAL']} 题，无法唯一解析 {counts['UNPARSED']} 题。后两类以空答案计入分母。解析状态由规则判定，未作人工语义判分。
Common 包含式字面命中 {report['Common_correct_contains_gold']}/329（{common['Accuracy_contains_gold']:.2f}%），EM {common['EM']:.2f}%，Precision {common['Precision']:.2f}%，Recall {common['Recall']:.2f}%，F1 {common['F1']:.2f}%。
历史主分沿用发布版首个答案。完整参考答案 ANY、ALL、coverage 及 DyG 原生分数分别见 metrics.json。整段命中仅供诊断。原生提示要求多段回答，回复长度和引用会影响解析。

## 解析与复核
冻结前仅用问题与可见回复，去掉参考文献区，优先处理显式字段与结论，按问题关系定位答案。只在原文中截取连续区间 [start,end)，按 Unicode 字符计数。列表保留原有顺序、内部格式和条目说明，可能影响精确匹配及字面命中。冲突、指代不清等情况保留未解析状态。具体规则和逐题片段见 parser.py 与 final_answers_with_spans.jsonl。
本次沿用原回答、检索和共享图，未重新调用模型。先冻结可用的六组 ComplexTR329 预测，再用原交接评分代码重评。T-GRAG 暂无该数据集的原始回答。其他方法的派生结果单独存放。分数变化来自解析规则更新。
检索指标沿用同一批证据。Native 顺序无法核验，329 题均为未知。Delivered 仅为上下文文档诊断。原评分与旧账本见 audit/v1，原始运行记录见 audit/query_original，仅供追溯。最新结果以根目录为准。

## 账本和文件
构图有 158 次初始请求、4 次 Terra 补判和 10 次补充请求，合计 172 次。抽取覆盖为 GLM 155 个窗口、Terra 5 个窗口。问答含 329 次关键词提取和 329 次回答。共 830 条历史记录，按 request_ledger.jsonl 中的 record 从包根目录定位回执。费用未知处保留 null。补入的四条回执及原拒绝 ID 见 construction/request_reconciliation.json。
failures.jsonl 分列构图历史失败尝试与答案提取状态。construction 子目录保存分阶段原始文件，阶段内旧账本保留源路径。shared_graph 保存最终图。handoff_manifest.json 列出自身之外每个文件的 SHA-256 与字节数。
离线复核时，在原交接目录使用 score_answers.py，传入 --dataset ComplexTR329 和 --predictions 指向本包 final_answers_with_spans.jsonl，--output 指向新的文件。原标签留在原交接目录。
"""
    log.write(OUT / "README_交付说明.txt", note, text=True)
    required = template["required_per_run"]
    assert all((OUT / f).is_file() and (OUT / f).stat().st_size > 0 for f in required)
    ev.verify(OUT)
    files = [
        dict(path=p.relative_to(OUT).as_posix(), bytes=p.stat().st_size, sha256=log.checksum(p))
        for p in sorted(OUT.rglob("*"))
        if p.is_file() and p != OUT / "handoff_manifest.json"
    ]
    log.write(
        OUT / "handoff_manifest.json",
        dict(
            package=NAME,
            created=current(),
            required_template_files=required,
            required_files_present=True,
            files_count=len(files),
            request_records=len(rows),
            status_counts=counts,
            unique_request_ids=830,
            verified_graph_files=12,
            verified_answer_spans=counts["PARSED"],
            files=files,
        ),
    )
    temp = OUT.with_suffix(".zip")
    with zipfile.ZipFile(temp, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=5) as z:
        for p in sorted(OUT.rglob("*")):
            if p.is_file():
                z.write(p, NAME + "/" + p.relative_to(OUT).as_posix())
    with zipfile.ZipFile(temp) as z:
        check = files + [
            dict(path="handoff_manifest.json", sha256=log.checksum(OUT / "handoff_manifest.json"))
        ]
        assert len(check) == len(z.namelist())
        for entry in check:
            with z.open(NAME + "/" + entry["path"]) as stream:
                assert hashlib.file_digest(stream, "sha256").hexdigest() == entry["sha256"]
    assert (
        OUT.resolve().parent == (WORK / "staging").resolve()
        and target.resolve().parent == (BASE / "handoff").resolve()
    )
    assert OUT.resolve().is_relative_to(BASE.resolve()) and target.resolve().is_relative_to(
        BASE.resolve()
    )
    OUT.rename(target)
    temp.rename(archive)
    log.write(
        archive.with_suffix(".zip.sha256"),
        log.checksum(archive) + "  " + archive.name + "\n",
        text=True,
    )
    print(target, len(files), archive.stat().st_size, log.checksum(archive))


if __name__ == "__main__":
    main()
