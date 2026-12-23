# LightRAG-H · ComplexTR329 离线重评交付说明

运行 LightRAG-H_ComplexTR329_full_20261218_001709，解析器 ComplexTR329-R4-span-v2。原始问答全部完成。共享图覆盖 112 篇文档、160 个已抽取窗口，共 3,817 个节点、4,172 条边。图 ID 为 31aa5803d34dd1c31cb1d49f38a3249ac33905c962a9fb097f382f619fcec6e8。

## 评分结果
按全部 329 题计分。提取成功 251 题，模型回复表示信息不足或拒答 75 题，无法唯一解析 3 题。后两类以空答案计入分母。解析状态由规则判定，未作人工语义判分。
Common 包含式字面命中 162/329（49.24%），EM 31.00%，Precision 43.23%，Recall 57.37%，F1 44.87%。
历史主分沿用发布版首个答案。完整参考答案 ANY、ALL、coverage 及 DyG 原生分数分别见 metrics.json。整段命中仅供诊断。原生提示要求多段回答，回复长度和引用会影响解析。

## 解析与复核
冻结前仅用问题与可见回复，去掉参考文献区，优先处理显式字段与结论，按问题关系定位答案。只在原文中截取连续区间 [start,end)，按 Unicode 字符计数。列表保留原有顺序、内部格式和条目说明，可能影响精确匹配及字面命中。冲突、指代不清等情况保留未解析状态。具体规则和逐题片段见 parser.py 与 final_answers_with_spans.jsonl。
本次沿用原回答、检索和共享图，未重新调用模型。先冻结可用的六组 ComplexTR329 预测，再用原交接评分代码重评。T-GRAG 暂无该数据集的原始回答。其他方法的派生结果单独存放。分数变化来自解析规则更新。
检索指标沿用同一批证据。Native 顺序无法核验，329 题均为未知。Delivered 仅为上下文文档诊断。原评分与旧账本见 audit/v1，原始运行记录见 audit/query_original，仅供追溯。最新结果以根目录为准。

## 账本和文件
构图有 158 次初始请求、4 次 Terra 补判和 10 次补充请求，合计 172 次。抽取覆盖为 GLM 155 个窗口、Terra 5 个窗口。问答含 329 次关键词提取和 329 次回答。共 830 条历史记录，按 request_ledger.jsonl 中的 record 从包根目录定位回执。费用未知处保留 null。补入的四条回执及原拒绝 ID 见 construction/request_reconciliation.json。
failures.jsonl 分列构图历史失败尝试与答案提取状态。construction 子目录保存分阶段原始文件，阶段内旧账本保留源路径。shared_graph 保存最终图。handoff_manifest.json 列出自身之外每个文件的 SHA-256 与字节数。
离线复核时，在原交接目录使用 score_answers.py，传入 --dataset ComplexTR329 和 --predictions 指向本包 final_answers_with_spans.jsonl，--output 指向新的文件。原标签留在原交接目录。
