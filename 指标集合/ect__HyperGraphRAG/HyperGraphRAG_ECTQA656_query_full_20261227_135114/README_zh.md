# HyperGraphRAG · ECT-QA Local base

任务 \`ect__HyperGraphRAG\` · 主运行 \`HyperGraphRAG_ECTQA656_query_full_20261227_135114\`

使用本目录的 \`results.jsonl\` 评测。共 656 题，按原题顺序排列，所有题目均已收到最终回答。运行状态 OK 指模型返回了有效文本，包含明示证据不足的回答。答案正确性和拒答是否合理由汇总方评审。本包没有 Gold，也没有计算 QA Accuracy、Token F1 或 Doc F1。

## 交付内容

| 文件 | 用途 |
|---|---|
| run.json | 运行时间线、上游提交、真实参数、适配差异、模型标识和提示哈希 |
| results.jsonl | 每题一行，含原答、原生答案、实际证据和可回查的窗口来源 |
| ledger/attempts.jsonl | 按 attempt_id 去重的账本索引。ref 指向请求体和原始回执，包含失败与中断 |
| provenance/graph/ | GraphML、384 篇原文、697 个固定窗口、三个 1024 维索引 |
| provenance/build_windows.jsonl | 按实际入图顺序排列的窗口、尝试、调用依赖与原生解析计数 |
| provenance/summary_sources.jsonl | 1,459 次入图摘要的来源窗口及回执引用 |
| provenance/answer_evidence.jsonl | 回答器消息中的证据位置、两路候选数、配额裁剪及 Token 数 |
| provenance/runs/ | 各阶段原始配置和运行记录。进度日志使用 [PROJECT] 代替本机工程路径 |
| costs.csv、costs.json | 构图、在线及分模型用量。合计行与分项行有重叠，请勿重复求和 |
| code/ | 运行时源码、上游补丁、依赖锁、提示、参数与复现说明 |
| checksums.sha256 | 以本目录为基准的逐文件 SHA-256，不含清单本身 |

## 运行差异和补跑

原图有 631 个成功窗口。经授权对 66 个失败窗口用 GLM 最多再尝试 10 次，56 个由 GLM 补回，其余 10 个由 GPT 补回。最终图是混合构图，含 14,285 个实体、17,559 个超边和 33,611 条连接。原文未二次切块。模型渠道、并发和重试差异见 run.json。首次补跑因限流中断，原始状态文件保留 RUNNING，已在时间线中标记中断。最终图由 build_final 标识。

原问答有 643 题成功。补跑只替换题号后缀 500 和 576–587。500 原关键词只返回结束标记，576 复用了成功的关键词和原证据，其余 11 题从关键词开始。其余 643 行与补跑前逐字节相同。原异常行在 provenance/query_before_retry/，合并清单记录的是实验目录当时的路径和哈希。应以 results.jsonl 每行的 ledger_ref 查最终轨迹，所有引用均相对本目录。

## 检索与证据

原生 Hybrid 只提供分路排序。ranked 为空的原因见 ranked_reason。ledger_ref 对应文件的 trace.routes 保存实体和超边各自的排名与余弦分数，trace.quotas 保存截断前候选、保留数和配额。delivered 按实际出现顺序编号。偏移均为 Unicode 字符左闭右开区间，消息索引从 0 开始。图节点和边的 source_id 以 <SEP> 分隔。股票代码、财年、季度和 URL 日期保留在文档 metadata 中。

共核对 139,774 个送达单元，未发现空送达或来源缺失。最大证据和完整回答请求分别为 33,362 和 33,635 个代理 Token。原生配额在全部题目中至少裁剪过一路候选。抽查 0 题的跨季度表述、多来源实体和裁剪记录，24 题保留了明确证据不足的原话，576 题保留了部分指标缺失的说明。未出现零召回样例。provenance/audit.json 中的文本匹配只用于定位抽查样例。

## 用量与核验

账本共 3,743 条记录，含 52 条只有 RESERVED 的记录及 62 条 NO_RECEIPT。共 3,488 条报告用量，合计 26,284,757 Token。没有供应商金额或统一单价，缺失用量与是否扣费均未知。未将失败或无回执按零费用处理。

解压后进入本目录，运行 \`python -B check_delivery.py\` 可离线校验文件、记录、原回答、证据与来源。交接方也可在原交接包中运行以下命令，将示例路径替换为实际路径。

\`\`\`powershell
python -B verify.py ect__HyperGraphRAG "D:\提交\ect__HyperGraphRAG\HyperGraphRAG_ECTQA656_query_full_20261227_135114\results.jsonl"
\`\`\`

本包含原始语料与模型回复，请仅在获授权的范围内共享。
