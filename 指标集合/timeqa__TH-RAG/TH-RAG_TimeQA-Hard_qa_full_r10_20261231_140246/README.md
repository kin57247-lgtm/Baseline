# TH-RAG · TimeQA-Hard 交付说明

任务 `timeqa__TH-RAG`，正式批次 `TH-RAG_TimeQA-Hard_qa_full_r10_20261231_140246`。输入为 2026-12-29 版 TimeQA_Hard_DyG，版本与输入哈希见 [run.json](run.json)。[results.jsonl](results.jsonl) 是原始 UTF-8 答卷，保留原序和独立题号。共 2,613 题，OK 2,305，ABSTAIN 308，FAILED 和 NO_RECEIPT 均为 0。拒答是文本标记。正确率等指标由主实验方统一评测。

## 运行与差异

使用作者短答入口，K1=30，K2=5。3,159 篇文档共 3,324 窗。3,300 窗由 GLM 抽出三元组，23 个明确拒绝窗口经授权用 Terra 原提示各补一次。T1585.0 仅含年份，离线核对空列表后保留零三元组，原始异常回执仍在。最终共享图含 50,961 条三元组，39,474 条向量对应记录。

**重试与交接要求有差异。** SDK 重试为 0。原始构图和问答使用最多 10 次应用重试，补建单独禁用自动重试。无评审调用。所有阶段实参见 [run.json](run.json) 和 [历史会话](provenance/sessions/)。

| 阶段 | 模型 | 请求数（含重试） | 自动重试 | 用量缺失 |
|---|---|---:|---:|---:|
| 初建 | glm-5.3-flash | 3,363 | 39 | 23 |
| 补建 | gpt-6.1-terra | 23 | 0 | 0 |
| 问答含导航 | gpt-6.1-terra | 26,298 | 19 | 18 |

[usage.csv](usage.csv) 的 build 已合计初建与补建。online_total 已合计 topic、subtopic 和 answer，其中含前次中断批次的 20 次请求，本次新增 26,278 次。不要重复累加。词元只合计已知值，缓存和推理词元是细项。未提供价格或实报费用的调用保留未知。

## 离线核验

在本目录用 Python 3.10 或以上运行 `python -B -X utf8 verify_restore.py`。只读核对交付清单，并按原始哈希逐条还原检查请求、回执、构图、题级账本和检索轨迹。若需直接打开原答卷中 ledger_ref 和 trace_ref 指向的逐个文件，再执行 `python -B -X utf8 verify_restore.py --restore`，会在本目录生成额外文件。两条命令均不联网。

官方检查使用原始输入包中的 verify.py，在输入包目录执行 `python -B -X utf8 verify.py timeqa__TH-RAG "<本目录的绝对路径>\results.jsonl"`。

## 文件对应关系

- [ledger/attempts.jsonl](ledger/attempts.jsonl) 按物理尝试保存脱敏回执。entry.attempt_id 唯一，audit.previous_request_id 关联上一次尝试，audit.record 相对 ledger/。实际请求由 [templates.json](ledger/templates.json) 的模板编号和原文变量复原。构图正文仅保留在首次请求中，问答题面与上下文直接取答卷。
- ledger/build.jsonl 按窗口引用图记录。ledger/questions.jsonl 和 provenance/queries.jsonl 与答卷同序。每条 hits 按 FAISS 返回顺序保存向量编号、分数、过滤决定。排序和实际送答证据分别见答卷的 ranked 和 delivered。
- [最终索引记录](provenance/index_fc9f06cf3553caa5/) 含原图 JSON、向量到句边的对应表、原文偏移和索引清单。shared_graph.json 记录原运行全部索引哈希。本目录省去 GEXF、FAISS、NPY、文档及窗口缓存、模型权重与环境。需要原始二进制时，从 TH-RAG 项目的 `results/timeqa__TH-RAG/TH-RAG_TimeQA-Hard_qa_full_r10_20261231_140246/provenance/index_fc9f06cf3553caa5/` 按清单取回并校验。还原脚本仅展开账本与轨迹。
- code/ 保留适配脚本、提示、上游差异和环境锁。初建时不同的 4 个文件见 code/initial_build/，对应设置见 provenance/sessions/original_settings.json。交付校验清单为 checksums.sha256。
