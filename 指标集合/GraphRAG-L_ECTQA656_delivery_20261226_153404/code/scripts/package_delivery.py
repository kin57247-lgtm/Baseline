"""Assemble an auditable, self-contained ECT-QA GraphRAG-L delivery folder."""
from __future__ import annotations

import json
import shutil
import sys
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from adapters.common import ROOT, INPUT, read, rows, save, sha, require

BUILD_ID = "GraphRAG-L_ECTQA656_shared_mixed_full_20261226_120944"
QA_ID = "GraphRAG-L_ECTQA656_qa656_20261226_131840"
BUILD = ROOT / "results" / BUILD_ID
QA = ROOT / "results" / QA_ID
DEST = ROOT / "delivery" / "GraphRAG-L_ECTQA656_delivery_20261226_153404"


def copy_file(src: Path, dst: Path):
    require(src.is_file(), f"Missing delivery source: {src}")
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)


def main():
    require(read(ROOT / "shared_graph.json")["shared_graph_run"] == BUILD_ID, "Shared pointer changed")
    require(read(BUILD / "run.json")["status"] == "COMPLETED", "Build is incomplete")
    require(read(QA / "run.json")["status"] == "COMPLETED_WITH_FAILURES", "QA run changed")
    DEST.mkdir(parents=True, exist_ok=True)

    for name in ("graph", "db"):
        shutil.copytree(BUILD / name, DEST / "graph" / name, dirs_exist_ok=True)
    for name in ("graph_check.json", f"{BUILD_ID}_resolved_config.json",
                 f"{BUILD_ID}_config.json", f"{BUILD_ID}_prompt_manifest.json",
                 f"{BUILD_ID}_run_manifest.json", f"{BUILD_ID}_usage.json",
                 f"{BUILD_ID}_failures.json", f"{BUILD_ID}_samples.json",
                 f"{BUILD_ID}_request_ledger.jsonl", f"{BUILD_ID}_progress.log",
                 "run.json"):
        copy_file(BUILD / name, DEST / "graph" / name)
    shutil.copytree(BUILD / "requests", DEST / "graph" / "requests", dirs_exist_ok=True)
    copy_file(ROOT / "shared_graph.json", DEST / "graph" / "shared_graph.json")

    for name in ("graph_check.json", "effective_search.json",
                 f"{QA_ID}_config.json", f"{QA_ID}_failures.json",
                 f"{QA_ID}_predictions.jsonl", f"{QA_ID}_request_ledger.jsonl",
                 f"{QA_ID}_run_manifest.json", f"{QA_ID}_samples.json",
                 f"{QA_ID}_usage.json", f"{QA_ID}_progress.log", "run.json"):
        copy_file(QA / name, DEST / "qa" / ("results.jsonl" if name.endswith("_predictions.jsonl") else name))
    shutil.copytree(QA / "requests", DEST / "qa" / "requests", dirs_exist_ok=True)

    for name in ("documents.jsonl", "windows.jsonl", "queries.jsonl", "window_map.jsonl"):
        copy_file(INPUT / name, DEST / "input" / name)
    for name in ("README.md", "shared_graph.json"):
        copy_file(ROOT / name, DEST / "project" / name)
    for name in ("build_graph.py", "complete_shared.py", "supplement_gpt.py",
                 "run_qa.py", "package_delivery.py", "offline.py", "04_preflight.py"):
        copy_file(ROOT / "scripts" / name, DEST / "code" / "scripts" / name)
    for source in sorted((ROOT / "adapters").glob("*.py")):
        copy_file(source, DEST / "code" / "adapters" / source.name)
    for source in sorted((ROOT / "prompts").glob("*.txt")):
        copy_file(source, DEST / "code" / "prompts" / source.name)
    for name in ("experiment.json", "prompt_manifest.json"):
        copy_file(ROOT / "config" / name, DEST / "code" / "config" / name)
    for name in ("environment.json", "installed.txt", "offline.json"):
        source = ROOT / ("config" if name == "installed.txt" else "preflight") / name
        copy_file(source, DEST / "code" / "preflight" / name)
    copy_file(ROOT.parent / "baseline_handoff_3057212701c8" / "config.json",
              DEST / "code" / "handoff_config.json")
    copy_file(ROOT.parent / "baseline_handoff_3057212701c8" / "manifest.json",
              DEST / "code" / "handoff_manifest.json")

    qa_rows = rows(DEST / "qa" / "results.jsonl")
    graph_check = read(DEST / "graph" / "graph_check.json")
    manifest = read(DEST / "qa" / "run.json")
    require(len(qa_rows) == 656 and len({r["query_id"] for r in qa_rows}) == 656, "QA rows")
    require(sum(r["status"] == "OK" for r in qa_rows) == 655
            and sum(r["status"] != "OK" for r in qa_rows) == 1, "QA status totals")
    require(manifest["graph"] == graph_check["graph"], "QA/build graph hash mismatch")

    readme = f"""# GraphRAG-L × ECT-QA 656 题交付包

## 运行结论

- 构图状态：COMPLETED。384 篇文档、697 个固定窗口、{graph_check['counts']['entities']} 个实体、{graph_check['counts']['relationships']} 条关系、{graph_check['counts']['communities']} 个社区及 {graph_check['counts']['community_reports']} 份社区报告。
- 问答状态：{manifest['status']}。656 题均保留结果，655 题收到回答，1 题因证据容量超限而未发送。
- 共享图 SHA-256：{graph_check['graph']}。
- 在线模型标识：gpt-5.6-terra 兼容通道，服务后端身份尚未独立认证。
- 问答评测关闭。未计算 Accuracy、Token F1 或 Doc F1，不能把 HTTP 成功率当回答正确率。
- 费用未估算。服务商价格未提供。请求用量见 qa/{QA_ID}_usage.json。

## 目录

- graph/graph/ 和 graph/db/ 保存唯一一份最终图与三类向量索引。
- graph/requests/ 保存构图原始请求意图及脱敏回执，graph/*request_ledger.jsonl 提供汇总账本。
- qa/results.jsonl 按原题顺序保存 656 条逐题回答、实际交付证据、窗口/文档映射、重试记录和状态。
- qa/requests/ 保存问答请求意图及脱敏回执。qa/*request_ledger.jsonl 为摘要账本。
- input/ 保存固定输入。code/ 保存适配代码、原生提示导出、运行配置和环境清单。
- checksums.sha256 覆盖本包全部文件，但不包含自身。

## 已知限制与失败项

- ectqa:local:base:261 问题“{qa_rows[261]['question']}”未发送。请求证据为 65,883 tokens，超过 65,536 tokens 上限。预测行保留空回答及容量原因。
- ectqa:local:base:2 前 5 次请求因 input_tokens_out_of_range 收到 HTTP 400，第 6 次连接超时，第 7 次再次 HTTP 400，第 8 次成功。连接超时的服务端处理和费用状态无法从现有回执确认。
- qa/results.jsonl 保留原始实验字段。检索适配器没有导出可复核的完整候选排序分数，因此不能从提示中的证据顺序推断 ranked 排名。
- 本包不含 Gold 或参考答案，待授权评测后再补充评分结果。
- qa/ 有意不重复存放逐题 records/、预测 JSON 数组和第二份图/向量库。原始逐题结果、全部问答请求及唯一图副本均已保留。
- 原始工作区运行目录未修改。密钥及 .env 未打包。
"""
    (DEST / "README_交付说明.md").write_text(readme, encoding="utf-8")
    package_info = dict(
        task_id="ect__GraphRAG-L", package=DEST.name, build_run=BUILD_ID, qa_run=QA_ID,
        graph_sha256=graph_check["graph"], qa_rows=len(qa_rows),
        qa_success=sum(r["status"] == "OK" for r in qa_rows),
        qa_failed=sum(r["status"] != "OK" for r in qa_rows),
        omitted_duplicates=["QA records/ per-row copies", "QA predictions JSON array", "QA second graph/db snapshot"],
        evaluation=False, credentials_included=False)
    save(DEST / "package_manifest.json", package_info)

    entries = []
    for path in sorted(p for p in DEST.rglob("*") if p.is_file()
                       and p.name != "checksums.sha256"):
        entries.append(f"{sha(path)}  {path.relative_to(DEST).as_posix()}")
    (DEST / "checksums.sha256").write_text("\n".join(entries) + "\n", encoding="utf-8")
    print(json.dumps(dict(path=str(DEST), files=len(entries),
                          bytes=sum(p.stat().st_size for p in DEST.rglob("*") if p.is_file()),
                          sha256=sha(DEST / "checksums.sha256")), ensure_ascii=False))


if __name__ == "__main__":
    main()
