# DyG-RAG × ECT-QA Local base 交付说明

**2026-12-27 完成 · 656 题 · GLM 与 Terra 混合构图 · 评分待汇总方执行**

解压后进入 `ect__DyG-RAG/DyG-RAG_ECTQA656_qa_20261227_201240/`。评测输入为 [results.jsonl](results.jsonl)，运行配置和各项差异见 [run.json](run.json)。题目按原顺序排列，ID 从 `ectqa:local:base:0` 到 `ectqa:local:base:655`。文件名中的四位序号从 0001 开始。

## 结果和适用范围

| 项目 | 核对结果 |
|---|---|
| 语料 | 384 篇原文，697 个固定窗口，保留原始字符偏移 |
| 构图 | 9,644 个事件节点，42,130 条无向边，9,644 个向量 |
| 事件覆盖 | 384 篇文档，692 个窗口。另 5 个窗口的 GLM 原始事件列表为空 |
| 问答 | 656 条记录，656 个不同 ID。运行器标记 OK 656 条，ABSTAIN、FAILED、NO_RECEIPT 均为 0 |
| 证据 | 送达 45,234 个事件单元和 12,168 个窗口单元，含跨题重复。所有来源已逐条核对 |
| 运行时间 | 问答阶段含预检共 2 小时 46 分 06 秒，2026-12-27 22:58:37（UTC+8）结束 |

OK 表示程序取得完整回答。程序只用固定前缀和接口标记识别拒答，回答正文仍可能表达信息不足。未读取标准答案、未调用评委或盲提取模型。准确率、Token F1 与 Doc F1 留待汇总方按交接协议计算。

## 需要保留的实验差异

1. **混合构图**。glm-5.3-flash 首轮成功 684 窗，13 窗收到明确拒绝（HTTP 400，代码 1301）。这 13 窗保留原提示，各用 gpt-5.6-terra 补抽一次，新增 350 个事件节点。复用原节点和向量，以单进程顺序重算全图关系。逐窗对应见 [mixed_window_provenance.json](provenance/build/mixed_window_provenance.json)。原始 GLM 账本和补抽账本合并在 [ledger/build.jsonl](ledger/build.jsonl)，构图子目录另有相同账本副本，统计时只计一次。
2. **重试**。交接默认自动重试为 0。按实验负责人指示，构图和问答的临时错误允许应用层最多重试 10 次，SDK 自动重试为 0。GLM 实际未重试。问答并发为 1，共 3 题发生 10 次重试，全部在最终回答阶段。第 75 题连接超时两次，第 256 题 HTTP 502 七次，第 394 题读取超时一次。所有回执和无回执记录独立保留。配置快照中的 common 对应交接默认，实际问答策略见 run.json 的 automatic_retries 和 retry_policy。
3. **原生问答**。DyG 联合抽取时间和实体，使用 query_keywords 上限 8,192，最终回答上限 65,536。保留 Time-CoT 和完整可见回答。时间只取自题面，缺失参考日期使用 static。保留原生交叉编码器和随机游走，BM25 关闭。ranked 为来源窗口按事件频次排序的结果，delivered 包括实际送达的事件及窗口。事件按时间展示，不赋相关性分数。原生 top_k 共排除 2,911 个窗口候选，没有触发共同预算二次裁剪。最大证据代理计数为 62,993，最大回答请求代理计数为 64,041。
4. **用量**。原始账本中 13 次构图拒绝和 10 次在线异常没有用量。下表仅累计供应商已报告的 token，未对缺失用量或金额作估算。详见 [costs.json](costs.json)。

| 阶段 | 尝试次数 | 已知 token | 缺用量次数 |
|---|---:|---:|---:|
| GLM 事件抽取 | 697 | 4,099,100 | 13 |
| Terra 构图补抽 | 13 | 96,705 | 0 |
| Terra 时间与实体抽取 | 656 | 675,795 | 0 |
| Terra 最终回答 | 666 | 29,638,678 | 10 |
| 合计 | 2,032 | 34,510,278 | 23 |

## 离线核验

在包含本说明的运行目录中执行以下命令。只需 Python 3.10 以上标准库，无需密钥或模型权重。

```powershell
python -B -X utf8 .\audit\verify_delivery.py
```

脚本检查文件哈希、原始快照、题序、逐次请求、最终原回答、提示中的证据切片、原文偏移和用量。可用原交接包中的 verify.py 再执行官方自检。将下方第一行改为交接包的本机路径。

```powershell
$handoff = 'D:\Desktop\jxc实验\baseline_handoff_3057212701c8'
python -B -X utf8 (Join-Path $handoff 'verify.py') ect__DyG-RAG .\results.jsonl
```

## 文件索引

- [audit/report.json](audit/report.json) 汇总逐条核对结果、重试清单及边界样例。首题可查 top_k，第二题可查缺失时间端点，第十题可查多来源事件。
- `records/` 保存逐题检查点。每行结果的 ledger_refs 按时间顺序列出全部请求，ledger_ref 指向最终回执。`provenance/0001.json` 至 `0656.json` 保存时间探测、候选、重排和图游走轨迹。
- `provenance/input/` 含 ECT 三份原始输入及原交接包配置、说明和清单。交接清单另列的其他数据集不在本包范围。`provenance/glm/` 保留首轮指标和拒绝明细。`provenance/build/` 含合并后的完整索引、13 份补抽回执和构图审计。
- `code/code/` 是问答时的源码快照，`code/build_snapshot/` 是首轮构图时的适配代码。上游提交为 ca37e449f0bfba188644bd5e66809473578c30bf。代码目录还含依赖锁、模型清单、补丁、提示与重现命令。复现实验需另备完整交接包、本地模型和服务凭据。在干净目录中按原仓库布局放置代码，将 provenance/build 复制至 runs/ect__DyG-RAG/DyG-RAG_ECTQA656_mixed_from_20261227_135716 后可复用混合图。重跑会产生模型费用，校验交付包无需重跑。
- [audit/original_run.json](audit/original_run.json) 和 [audit/original_checksums.sha256](audit/original_checksums.sha256) 是运行结束时的原始快照。交付版 run.json 补充了状态计数、上游默认值与差异说明。根级 [checksums.sha256](checksums.sha256) 覆盖本运行目录除该清单自身外的全部文件。
