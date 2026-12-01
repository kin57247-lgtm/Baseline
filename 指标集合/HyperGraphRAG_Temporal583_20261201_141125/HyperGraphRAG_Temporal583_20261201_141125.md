# HyperGraphRAG Temporal583 指标

## 实验信息

| 项目 | 内容 |
|---|---|
| 方法 | HyperGraphRAG（hybrid） |
| 数据集 | Temporal583 |
| 正式配置 | `Temporal583-GoldDocUnion305-v3` |
| 运行编号 | `HyperGraphRAG_Temporal583_GoldDocUnion305_V3_QA_20261201_141126_job391222` |
| 问题数／评分分母 | 583／583 |
| 语料文章数／原文窗口数 | 305／381 |
| Slurm 作业号 | 391222 |
| 提交时间 | 2026-12-01 14:11:25（Asia/Shanghai） |
| 开始运行时间 | **2026-12-01 14:11:25（Asia/Shanghai）** |
| 作业完成时间 | 2026-12-01 17:37:53（Asia/Shanghai） |
| 最终评估报告生成时间 | 2026-12-01 17:37:47（Asia/Shanghai） |
| 作业耗时 | 3 小时 26 分 28 秒 |
| 实验状态 | COMPLETED；退出码 0:0 |
| 原始源码提交 | `d587cdf8c3fe2be7719557f845324cb3a321f5e2`，本地适配随冻结代码和补丁交付 |
| 解析协议 | `thrag_temporal583_golddocunion305_v3`；使用冻结的 `reassessment_rules_temporal583_v3.json` |
| 报告版本 | `HGR_TEMPORAL583_PROTOCOL_REPORT_V3` |
| 本轮适配 | 将实际检索原文对应的公共来源元数据交给 Answer，并核验实际请求；元数据 schema 为 `HGR_SELECTED_SOURCE_PUBLIC_METADATA_V1` |
| 评分依据 | `/data/user/hd53286/jx/最新要求/scoring_rules_zh.txt`，连同该目录的执行协议、配置和范围清单 |

文件名时间采用 Slurm 实际开始时间 `20261201_141125`；运行目录中的 `141126` 是脚本开始创建输出目录时生成的时间，两者相差 1 秒。作业开始、完成和耗时以 Slurm 记账为准；最终报告时间来自 `protocol_report.json.created_at`，已从 UTC 转为 Asia/Shanghai。

## 答案指标

| 指标 | 数值 |
|---|---:|
| Exact Match（EM） | **54.3739%（317/583）** |
| Token Precision | **54.7341%** |
| Token Recall | **55.2316%** |
| Token F1 | **54.8742%** |
| Contains-Gold Accuracy | **55.2316%** |
| 收到回答响应正文 | 583/583（100.0000%） |
| 已解析答案 | 583/583（100.0000%） |
| 原始格式直接通过 | 583/583（100.0000%） |
| 离线格式恢复 | 0/583（0.0000%） |
| UNPARSED | 0/583（0.0000%） |
| 解析子集 EM（诊断值） | 54.3739%（317/583） |
| 明确合法拒答率 | 35.1630%（205/583） |
| 整题全部子问拒答 | 202/583（34.6484%） |
| 仅部分子问拒答 | 3/583（0.5146%） |
| Answer 调用失败率 | 0.0000% |
| 供应方错误／未知派发／超时／截断／空答／缺记录／容量异常 | 均为 0 |
| RETRIEVAL_EMPTY／检索阶段供应方错误 | 0／0 |

EM、Token P/R/F1、Contains-Gold 均固定除以 583；主表使用解析后的 `final_answer`，不从 `explanation` 中寻找答案标签。归一化和 token 指标复用冻结 TH 作者的 `normalize`、`compute_metrics` 两个纯函数。题目协议由问题文本和声明的输出格式生成；答案、协议、代码和请求回执冻结后才读取 Gold，离线评分模型调用为 0。

本方法原始输出合同为恰好包含 `final_answer` 和 `explanation` 两个字符串字段的 JSON，583 题均通过。共享解析器与本方法的格式恢复计数口径分别保留在原始评分文件中，本表以声明的 JSON 合同为原始格式口径。

本轮 317 题完整 token 匹配，5 题存在部分 token 匹配，261 题 token 零重叠，因此主指标并不完全相等。205 道含合法拒答的题本轮均未获得 EM，其中 202 题全部子问拒答、3 题部分拒答；`Insufficient evidence` 作为合法答案参与评分，不改为 `No`。Contains-Gold 是规范化字符串的子串判定，不等同语义正确率。

### 原始整段回复诊断

| 指标 | 数值 |
|---|---:|
| 原始整段回复 EM | 0.0000% |
| 原始整段回复 Token Precision | 0.1981% |
| 原始整段回复 Token Recall | 7.5758% |
| 原始整段回复 Token F1 | 0.3829% |
| 原始整段回复 Contains-Gold | 76.3293% |

以上来自 `scores_583.json.raw_scoring_string_fixed_583`，分母 583，按原始 `message.content`（包含 JSON 容器及解释）评分，仅用于诊断。`results_raw.json` 明确记为无旧版原生成绩可归档，不将其 NA 填成分数；正式主表使用合格的最终答案。

## 检索与证据交付

| 排序类型 | K（唯一文档） | P@K | R@K | nDCG@K | AllDoc@K | 有效题数 | 未知题数 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Native | 5 | NA | NA | NA | NA | 0 | 583 |
| Native | 10 | NA | NA | NA | NA | 0 | 583 |
| Native | 20 | NA | NA | NA | NA | 0 | 583 |
| Delivered | 5 | 22.8816% | 49.3139% | 49.6705% | 20.9262% | 583 | 0 |
| Delivered | 10 | 11.4408% | 49.3139% | 49.6705% | 20.9262% | 583 | 0 |
| Delivered | 20 | 5.7204% | 49.3139% | 49.6705% | 20.9262% | 583 | 0 |

HyperGraphRAG 原生排名单元为实体和超边，已记录两路候选，但没有可核验的原生文档排名，因此 Native 文档指标为 NA，不能将实体／超边排名冒充文档顺序。`top_k=60` 对应每路实体或超边候选数，不是 60 篇文档或 60 个原文窗口。

Delivered 为实际进入 Answer 的 Sources 原文表顺序，通过原文逐字匹配、来源映射及实际请求核验后，按 URL 首次出现去重。原生 hybrid 合并器的 CSV-like 排版保留；没有修复或重排原文表。元数据附表仅描述已选中的原文，不新增检索来源。候选不足 K 时，P@K 空槽计零；本轮各题参考文档命中在前 5 篇内已全部覆盖，故 K=10、20 时 R、nDCG 和 AllDoc 不再增加。

| 完整交付／参考句指标 | 可核验子集均值 | 有效题数 | 未知题数 | 已核实题目覆盖 /583 | 已核实指标贡献 /583 |
|---|---:|---:|---:|---:|---:|
| 完整交付文档 Precision | 46.1893% | 583 | 0 | 100.0000% | 46.1893% |
| 完整交付文档 Recall | 49.3139% | 583 | 0 | 100.0000% | 49.3139% |
| 完整交付文档 F1 | 45.7878% | 583 | 0 | 100.0000% | 45.7878% |
| AllDoc-delivered | 20.9262%（122/583） | 583 | 0 | 100.0000% | 20.9262% |
| Native MRR（完整文档排名） | NA | 0 | 583 | 0.0000% | NA |
| Delivered MRR（完整交付文档顺序） | 66.1578% | 583 | 0 | 100.0000% | 66.1578% |
| 严格字面参考句 Recall | 47.9131% | 583 | 0 | 100.0000% | 47.9131% |
| AllLiteralFact-delivered | 20.2401%（118/583） | 583 | 0 | 100.0000% | 20.2401% |
| 空白规范化参考句 Recall（附表） | 47.9131% | 583 | 0 | 100.0000% | 47.9131% |
| 空白规范化参考句全齐率（附表） | 20.2401% | 583 | 0 | 100.0000% | 20.2401% |

Delivered 文档和字面指标均有 583 题可核验、0 题未知，因此有效子集均值与固定 583 题的已核实贡献一致。100% 表示日志和来源可核验，不表示证据齐全或答案正确。Native 全部不可核验，相应分数保留 NA，不作为 0 分。

严格字面指标在实际交付、同文档、连续原文中逐字匹配，坐标为 Python Unicode 半开区间 `[start,end)`。仅合并同源重叠或相邻区间，不跨未交付区间或文档拼接。实体／超边摘要、标题及元数据不作为原文字面参考句命中；空白规范化单列附表。

### 多篇报道覆盖诊断

| 参考报道交付情况 | 题数 | EM 正确 | 含合法拒答 |
|---|---:|---:|---:|
| 未命中任何参考报道 | 115 | 41 | 64 |
| 只交付部分参考报道 | 346 | 167 | 137 |
| 全部参考报道均已交付 | 122 | 109 | 4 |
| 合计 | 583 | 317 | 205 |

205 道含拒答题中，201 题未交付完整参考报道；全部交付的 122 题中 109 题 EM 正确（89.3443%）。这是条件诊断，不能替代 583 题主表，也不能将参考文档齐全直接认定为语义证据链完整。Gold 参考报道仅在冻结并评分后进入本诊断，不反馈到在线检索。

### 缺少独立标签的指标

| 指标 | 结果 | 原因 |
|---|---|---|
| 句级 Precision／F1 | NA | 缺少独立逐句相关性标签 |
| 语义完整证据链准确率 | NA | 缺少必要命题、跨文档连接、范围限定的独立标签 |
| Temporal Consistency／Constraint Accuracy | NA | 缺少逐题必要时间条件的独立标签 |
| 语义 All-evidence Coverage@K | NA | 仅有参考文档及参考事实标签，已分别报告 AllDoc@K 和字面覆盖，不能改名为语义覆盖 |

## 请求、延迟与容量

| 指标 | 数值 |
|---|---:|
| 本轮构建 LLM 请求 | 0 次，共享图直接复用 |
| 检索中间 LLM 实际发送／成功 | 583／583 次 |
| 最终回答实际发送／成功 | 583／583 次 |
| 本轮在线实际发送合计 | 1,166 次 |
| 供应方错误／未知派发 | 0／0 次 |
| 检索中间／Answer 成功缓存复用 | 0／0 次 |
| 检索中间／Answer 缓存命中率 | 0.0000%／0.0000% |
| 实测峰值 HTTP 并发 | 1 |
| 自动重试／judge | 0／关闭 |
| 关键词请求时延 P50／P95 | 9.658710／35.574523 秒 |
| Answer 请求时延 P50／P95 | 4.324990／25.424445 秒 |
| 单题检索时延 P50／P95 | 9.820353／35.738547 秒 |
| 单题总时延 P50／P95 | 14.864309／56.112692 秒 |
| 在线检索与回答阶段墙钟（含等待） | 12,311.897 秒 |
| 预检阶段墙钟 | 2.446 秒 |
| 答案冻结阶段墙钟 | 7.229 秒 |
| 离线评分及报告阶段记录耗时 | 20.526 秒 |
| 最终索引哈希核验阶段墙钟 | 0.115 秒 |
| 驱动记录累计耗时 | 12,343.268 秒 |
| 容量统计题数 | 583 |
| 发送入口容量拦截题数／受影响题比例 | 0／0.0000% |
| 发送入口容量丢弃单元／裁掉的代理 token | 0／0 |
| 输出截断题数 | 0 |
| 记录费用 | NA：无已核实价格或账单 |

各时延有效分母为 583，分位数使用 `(n-1)*q` 位置线性插值。请求时延包含网络，不含缓存读取或信号量排队；单题检索时延包含关键词模型、向量编码、原生图检索及记录在内的等待。在线阶段未独立拆分纯检索和 Answer 墙钟，不能把它们相加为两个阶段。驱动耗时不含环境解包、作业间隔及最后报告刷新；完整 Slurm 耗时为 12,388 秒。

| 代理 token | 最小值 | 最大值 | 均值 |
|---|---:|---:|---:|
| 实际证据（含实体、超边、原文和来源元数据） | 13,824 | 30,128 | 20,954.350 |
| 完整 Answer 请求 | 14,381 | 30,757 | 21,543.220 |

代理计数采用 `tiktoken==0.14.0` 的 `o200k_base`，对默认分隔符的 `json.dumps(x, ensure_ascii=False, sort_keys=True)` 编码后加 32。证据上限 65,536、完整请求上限 81,920；本轮元数据和容器均纳入计数。本地代理值与 provider 实报用量分别记录。

### 原生类别配额筛选

| 筛选位置 | 累计候选出现数 | 保留数 | 丢弃数 | 丢弃率 |
|---|---:|---:|---:|---:|
| 局部实体来源原文 | 37,307 | 954 | 36,353 | 97.4428% |
| 局部实体关联超边 | 105,013 | 59,290 | 45,723 | 43.5403% |
| 全局超边 | 34,980 | 34,980 | 0 | 0.0000% |
| 全局超边关联实体 | 50,684 | 28,147 | 22,537 | 44.4657% |
| 全局超边来源原文 | 13,821 | 989 | 12,832 | 92.8442% |
| 合计 | 241,805 | 124,360 | 117,445 | 48.5701% |

以上为 583 题、2,915 次原生选择操作的累计单元出现次数，同一窗口或实体可在不同题和不同环节重复出现，不能当作唯一文档数或必要证据损失率。原生配额筛选影响 583/583 题，累计裁掉 102,410,147 代理 tokens（同样按操作累计）。它发生在检索上下文选择阶段，区别于发送入口的共同容量检查；本轮发送入口丢弃为 0，不代表检索阶段没有筛选。

实际每题平均交付 2.681 篇唯一文档、2.726 段原文，均为最少 1、最多 6；实体和超边各返回 60 个候选。原生类别配额保持原文、全局、局部各 4,000，不追加 rerank 或按 Gold 补检索。

### Provider 实报用量

| 阶段 | 用量 | 可观察总数 | 有用量回执的请求数 | 未知请求数 |
|---|---|---:|---:|---:|
| 检索中间 LLM | prompt_tokens | 8,837,526 | 583 | 0 |
| 检索中间 LLM | completion_tokens | 356,130 | 583 | 0 |
| 检索中间 LLM | reasoning_tokens | 33,700 | 360 | 223 |
| Answer | prompt_tokens | 18,377,430 | 583 | 0 |
| Answer | completion_tokens | 49,916 | 583 | 0 |
| Answer | reasoning_tokens | 2,582 | 29 | 554 |

Reasoning tokens 是 completion tokens 的子项，不重复相加；未上报 reasoning 的请求保留未知，不能推断为零推理。两阶段 prompt 与 completion 的算术合计为 27,621,002 tokens，该合计不另加 reasoning，也不用于推算未经核实的费用。

## 索引与计算复用

| 指标 | 数值 |
|---|---|
| 固定图版本 | `HyperGraphRAG_Temporal583_GoldDocUnion305_V3_GPTMerge_20261129_172955_job390745` |
| 图构建清单 SHA256 | `8fe3a2afb425abbbbd0b568dacf073583e7bcb1d930d20fb147cc17274e06497` |
| 构图窗口成功数 | 381/381；缺失 0 |
| 实体／超边／图连接数 | 11,719／9,166／19,372 |
| NetworkX 图节点数 | 20,885，含实体节点和超边节点 |
| 存储后端 | JSON KV + NetworkX + NanoVectorDB，本地文件 |
| 向量维度／原文向量数 | 1,024／381 |
| 实体向量／超边向量数 | 11,719／9,166 |
| 构图模型来源 | 380 个窗口为 `glm-5.3-flash`；`chunk-00247` 为已授权 `gpt-5.6-terra` 例外 |
| 独立人工恢复记录 | `chunk-00757` 在已授权的一次 Flash 恢复中成功，保留原始失败记录 |
| 本轮新构图／重编码索引向量 | 0／0；固定图和索引原样复用 |
| 本轮检索／回答 | 583 题重新检索，583 次新 Answer 请求 |
| 旧答案或旧关键词结果复用 | 0 |
| 在线查询编码 | 通过原生实体和超边两路查询使用 GPU BGE-M3，本轮不导入旧查询向量缓存 |
| 本轮编码设备／批大小 | NVIDIA GeForce RTX 4090／配置批大小 4 |
| 本轮资源请求 | 4090 分区，1 GPU，8 CPU，32G 内存请求 |

这是混合构图模型的共享图，不表述为纯 Flash 构图。381 窗口实际索引范围已在 QA 前重新导出并验收；新进程 GPU 重加载为 PASS_RELOAD，QA 后再次核验固定索引哈希。共享构建成本不重复摊入每题或本轮在线用量。

### 共享构图历史成本（单列，不计入本轮新增）

| 指标 | 记录值 |
|---|---:|
| 归档中可观察的 BUILD 实际发送 | 403 次 |
| 成功／失败／未知结果 | 400／3／0 次 |
| 有用量回执／用量未知 | 400／3 次 |
| prompt_tokens（400 次可观察回执） | 2,188,189 |
| completion_tokens（400 次可观察回执） | 1,184,766 |
| reasoning_tokens（completion 子项） | 103,206 |
| 初次构建驱动记录耗时 | 7,715.269 秒 |
| 其中原文向量及一致性检查 | 46.466 秒 |
| 其中原生抽取、聚合、摘要和派生向量 | 7,664.610 秒 |
| 另记增量整合耗时 | 14.776 秒 |
| 整个共享构建端到端墙钟／费用 | NA／NA |

历史成本仅涵盖共享图包中已归档物理回执，不包含未归档试运行或独立合成验证；也不是单纯的 381 个窗口抽取调用数。初次驱动和增量整合之外的排队、环境准备、发布、重加载等未推断补齐，因此不合成为一个虚构的端到端构图耗时。

## 模型与容量配置

| 项目 | 配置 |
|---|---|
| 官方源码 | HyperGraphRAG，提交 `d587cdf8c3fe2be7719557f845324cb3a321f5e2` |
| 构建模型 | 以 `glm-5.3-flash` 为主；共享图含 1 个窗口的已授权 GPT 例外，见上表 |
| 正常 Flash 构建请求 | `thinking={"type":"enabled"}`，`reasoning_effort=low`，物理 `max_tokens=65536` |
| 检索中间／最终回答模型 | `gpt-5.6-terra` 兼容通道 |
| 在线 reasoning_effort／n／stream | `low`／1／false |
| 在线 max_completion_tokens | 关键词 8,192；Answer 65,536 |
| 在线省略字段 | temperature、top_p、thinking、max_tokens |
| Embedding | `BAAI/bge-m3` |
| Embedding revision | `5617a9f61b028005a4858fdac845db406aefb181` |
| 向量格式 | dense only、原生 CLS、FP32、1,024 维、L2 归一化、cosine |
| BGE 最大长度 | 8,192 tokens；禁止静默截断 |
| 分块 | 381 个冻结原文窗口，关闭默认重新分块 |
| 检索 | 原生 `hybrid`，`top_k=60`，余弦阈值 0.2 |
| 原生类别配额 | 原文／全局／局部各 4,000 tokens |
| 原生构图参数 | gleaning 0，实体摘要目标 500 |
| 回答格式 | JSON：`final_answer` 只含最短完整答案，理由放 `explanation`；复合子问按顺序输出 |
| 来源元数据交付 | 发布时间（保留原时区）、媒体、标题、URL、文档ID、窗口ID、corpus_index、原文坐标和 SHA256；按 Sources 行号对应 |
| 时间说明 | 发布时间与事件发生时间分开解释，不从标题或 URL 猜造时间 |
| 证据／完整请求代理 token 上限 | 65,536／81,920 |
| 供应方声明上下文／最大输出 | 200,000／65,536；按已有通道能力配置逐题校验 |
| 网络失败策略 | HTTP 并发 1、自动重试 0；429 后下一请求至少等待 60 秒，401/403 停止后续派发 |
| 额外检索增强 | 无额外 reranker、时间过滤或按题参考文档补检索，保留原生关键词抽取及实体／超边来源回取 |

供应方声明输入加预留输出容量检查通过，发送入口无拒收；兼容通道模型标识、原始响应和 usage 已留存，真实后端模型身份及声明上下文能力未独立认证。评分阶段禁止网络，judge 关闭。

## 与上一轮的差异及核验

前一轮为作业 390806，本轮新增已检索原文的公共元数据交付及请求核验。原文、实体和超边表的原生文本与排序保留，图和索引不重建；元数据计入实际证据和完整请求容量，不当作原文字面事实。

| 指标 | 上轮 390806 | 本轮 391222 |
|---|---:|---:|
| EM | 58.4906%（341/583） | 54.3739%（317/583） |
| Token F1 | 59.1624% | 54.8742% |
| 明确合法拒答 | 175/583（30.0172%） | 205/583（35.1630%） |
| 格式通过率 | 99.6569% | 100.0000% |
| 全部参考文档交付率 | 21.6123% | 20.9262% |

逐题对比中，65 题由不正确变为正确、89 题由正确变为不正确，净少 24 题。53 题由拒答转正确，82 题由正确转拒答。两轮都交付齐参考报道的 100 题，正确数从 73 增至 87，但这属于条件子集诊断。

两轮 583 个关键词 HTTP 请求正文一致，原始返回文本全部不同；只有 206 题交付文档集合相同，精确原生 Answer 上下文仅 1 题相同。本轮同时包含关键词抽取、检索上下文和回答重新生成的变化，不能把主分下降全部解释为元数据的因果效果。两轮均为单次运行，不表述为多次平均或显著性结论。

本轮 583 题原文来源和元数据实际交付全部通过核验，答案与报告冻结清单哈希可复核。元数据适配的 21 项离线测试通过，预检确认 305 篇／381 窗口范围及所有公共字段；运行前 CUDA 与 BGE-M3 实测检查通过。本次归档按既有评分产物整理，没有新调用模型或改动原始分数。

### 评分限制与需复核条目

| 限制 | 说明 |
|---|---|
| Gold 与声明选项不一致 | `question_id=1102、1542、1873、2123` 的 Gold 为 `Consistent`，`question_id=2136` 的 Gold 为 `Win`，未落入问题派生协议的声明选项；保持原 Gold 和分数，不自动折叠到 Yes/No |
| 宏类别 F1 仅作诊断 | 76.3950%，分母为 560 道预定义单子问标签题；类别数及支持不均衡，不等于主表 Token F1 |
| 语义与时间标签不足 | 独立语义证据链、时间约束和句级精度指标保留 NA |
| 原生文档排名不可核验 | 保留实体／超边候选日志，Native 文档指标仍为 NA |
| 构图模型例外 | 共享图有已授权 1 个 GPT 窗口，不能称为全 Flash 构图 |
| 不完整报道与错误前提 | 参考报道未齐和“题目断言被原文否定”需区分；不能把全部拒答统一改成 No |

已知声明选项与 Gold 不一致的问题不影响 583 题计数完整性，但限制了“全部答案格式通过”作为语义协议正确性的解释。该表如实保留既有结果，不宣称已经修复这 5 题。

## 结果文件

以下 36 项文件及目录已复制到本报告所在目录，表中链接指向本地副本。原始实验产物保持不变；完整运行目录、共享图、请求回执等目录均已实际复制，日志链接已转为独立文件。6,758 个文件副本逐项 SHA256 校验一致，原始路径、目标路径和校验值见 [copy_manifest.json](copy_manifest.json)。

同名脚本分别保留为 `run_hypergraphrag_temporal583_v3_qa_frozen.sbatch`（本轮冻结快照）和 `run_hypergraphrag_temporal583_v3_qa.sbatch`（重跑入口副本）。脚本内容保留原始工作区路径，此次复制用于归档，没有修改为可移植运行环境。

| 文件 | 路径 |
|---|---|
| 本轮输出目录 | [HyperGraphRAG_Temporal583_GoldDocUnion305_V3_QA_20261201_141126_job391222](HyperGraphRAG_Temporal583_GoldDocUnion305_V3_QA_20261201_141126_job391222) |
| 完整评测报告 | [protocol_report.md](protocol_report.md) |
| 全部汇总指标 JSON | [protocol_report.json](protocol_report.json) |
| 全部汇总指标 CSV | [protocol_metrics.csv](protocol_metrics.csv) |
| 答案评分结果 | [scores_583.json](scores_583.json) |
| 逐题答案评分 | [per_question_scores.csv](per_question_scores.csv) |
| 检索、逐题字面指标与效率 | [retrieval_delivery_metrics.json](retrieval_delivery_metrics.json) |
| 多篇报道交付诊断 | [source_coverage_report.md](source_coverage_report.md) |
| 逐题缺失报道明细 | [source_coverage_per_question.csv](source_coverage_per_question.csv) |
| 冻结预测（583 行） | [predictions_frozen.jsonl](predictions_frozen.jsonl) |
| 题目协议 | [question_protocols.jsonl](question_protocols.jsonl) |
| 冻结解析规则 | [rules_frozen.json](rules_frozen.json) |
| 解析及回执冻结清单 | [freeze_manifest.json](freeze_manifest.json) |
| 原生成绩可用性说明 | [results_raw.json](results_raw.json) |
| 复核案例 | [review_cases.csv](review_cases.csv) |
| 评分产物清单 | [reassessment_manifest.json](reassessment_manifest.json) |
| 最终报告清单 | [protocol_report_manifest.json](protocol_report_manifest.json) |
| 实际 QA 配置 | [resolved_config.json](resolved_config.json) |
| 实验计划、参数及源码哈希 | [experiment_plan.json](experiment_plan.json) |
| QA 实际窗口范围回执 | [scope_qa_receipt.json](scope_qa_receipt.json) |
| QA 实际窗口导出 | [qa_source_windows.jsonl](qa_source_windows.jsonl) |
| 阶段墙钟记录 | [protocol_timings.json](protocol_timings.json) |
| 原始请求与回执 | [runtime/llm/requests](requests) |
| 对外命名结果及校验表 | [results](results) |
| 共享图版本与构建清单 | [共享V3图版本目录](HyperGraphRAG_Temporal583_GoldDocUnion305_V3_GPTMerge_20261129_172955_job390745) |
| 两轮结果分析及核验 | [analysis_zh.md](analysis_zh.md) |
| 两轮逐题对比 | [per_question_comparison.csv](per_question_comparison.csv) |
| 元数据适配测试及补丁 | [source_metadata_fix_20261130_125552](source_metadata_fix_20261130_125552) |
| 运行前 GPU／BGE 就绪检查 | [readiness.json](readiness.json) |
| 本轮提交记录 | [submitted_job391222.json](submitted_job391222.json) |
| GPU 完整依赖锁 | [requirements-gpu.lock.txt](requirements-gpu.lock.txt) |
| 作业标准输出 | [run.out](run.out) |
| 作业标准错误及诊断 | [run.err](run.err) |
| 本轮冻结运行脚本 | [scoring_code中的sbatch快照](run_hypergraphrag_temporal583_v3_qa_frozen.sbatch) |
| 重跑入口 | [run_hypergraphrag_temporal583_v3_qa.sbatch](run_hypergraphrag_temporal583_v3_qa.sbatch) |
| 运行与评分说明 | [README_temporal583_v3_qa_zh.md](README_temporal583_v3_qa_zh.md) |

重跑应使用上述 V3 专用入口并生成独立目录。旧 `run_hypergraphrag_temporal583_full.sbatch` 对应 609 篇历史实验，不用于本文件的正式 V3 结果。
