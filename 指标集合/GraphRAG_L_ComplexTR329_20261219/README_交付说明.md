# GraphRAG-L × ComplexTR329 交付包

"
        "本包依据 `Temporal583_ComplexTR329_基线补实验交接_20261207` 的交付模板整理。

"
        "## 已完成

"
        "- 112 篇原文、160 个固定窗口、329 道问题。
"
        "- GraphRAG-L 图和 LanceDB 向量库已包含在 `artifacts/`。
"
        "- 社区报告 779/779，窗口覆盖 160/160。
"
        "- 329 道问答均收到 `gpt-5.6-terra` 的 HTTP 200 回执，失败数为 0。
"
        "- 构图使用 `glm-5.3-flash`，窗口 `complextr-chunk-0095` 使用 `gpt-5.6-terra` 做增量补图，已在构图记录中披露。
"
        "
## 尚未完成

"
        "- 本次只整理原始问答回执和检索证据，尚未执行确定性最终答案抽取。
"
        "- 尚未读取 evaluation 标签，因此没有生成答案指标。`scores.json` 明确标记为 `NOT_SCORED`。
"
        "- 供应商费用金额不在本地回执中，`construction_cost.json` 只记录为 `UNKNOWN`。
"
        "
## 目录

"
        "- `artifacts/` 是可复用的构图和向量产物。
"
        "- `runs/GraphRAG-L_ComplexTR329_build_20261218_145609/` 是构图交付记录。
"
        "- `runs/GraphRAG-L_ComplexTR329_qa329_20261219_144129/` 是问答原始结果、检索证据和请求账本。
"
        "- `reference/` 是本次采用的交接协议和来源审计文件。
"
        "
本包不包含 `.env`、API Key 或 evaluation 标签。
