# TimeQA-Hard · NuggetIndex（跨数据集适配）

[正式问答结果](NuggetIndex_TimeQA-Hard_qa_full_20261230_232657/results.jsonl) · [问答配置](NuggetIndex_TimeQA-Hard_qa_full_20261230_232657/run.json) · [最终索引配置](NuggetIndex_TimeQA-Hard_build_full_20261230_185210/run.json)

本目录对应 timeqa__NuggetIndex。原序保留 2,613 个题号，包括两对同文题。OK 1,860，ABSTAIN 753，失败 0。拒答为文本规则识别，未做正确率评审。外部输入包使用 20261229 版 TimeQA_Hard_DyG，manifest 哈希见 run.json。

| 运行目录尾号 | 用途 | 新请求 | 用量缺失 | 供应商报告的总 tokens |
|---|---|---:|---:|---:|
| 111411 | GLM 初建，3,312 个成功窗口和 12 个拒绝 | 3,328 | 12 | 10,744,921 |
| 185210 | GPT 补建 12 窗，复用 3,312 窗，最终 43,212 条事实 | 12 | 0 | 964,423 |
| 232657 | GPT 全库问答 | 2,613 | 0 | 182,085,371 |

初建和问答允许最多 10 次应用重试，与交接要求的零重试有差异。初建实际重试 4 次，问答 0 次。12 个 GLM 1301 拒绝窗口经授权用 gpt-6.1-terra 原提示各补一次。最终无失败窗口，9 条非法事实保留跳过记录。用量仅累加实报值，缺失不补零。部分 GPT 输入用量明显高于请求代理计数，须与供应商核账。

## 文件定位与复核

- 每个目录的 run.json 记录实参、命令及起止时间。usage.csv 与 ledger/attempts.jsonl 逐行对应，按 attempt_id 关联。只计新增调用，原始拒绝和补建通过 previous_attempt_id 关联。
- 185210 保留唯一完整 SQLite 和事实导出。provenance/windows.jsonl 按窗口记入库、去重、冲突和来源，ledger.origin 相对任务目录。原始事实见对应回执，source_mapping 为同序映射。代码和依赖以该目录 code 为准，复核初建时用 111411/code 的两份同名脚本替换。上游提交和配置见 run.json。
- 232657 的 results.jsonl 为未改动原件。provenance/traces.jsonl 与题目同序。为减少重复，时间过滤的排除项按原因保存为事实导出文件的行号，从 0 开始。原始题号和账本引用不变。
- 在本目录用 Python 3.11 运行以下首条命令，可只读检查文件、索引、答案以及全部回执和轨迹的还原哈希。第二条命令仅在需要逐文件访问原始引用时使用，会展开到各运行目录。两条命令均不联网。每组 checksums.sha256 对应精简交付文件，restore.sha256 对应可恢复的原始小文件。

~~~powershell
python -B -X utf8 verify_restore.py
python -B -X utf8 verify_restore.py --restore
~~~

官方验收可在 TimeQA_Hard_DyG 输入包目录执行 python -B verify.py timeqa__NuggetIndex <正式 results.jsonl 的绝对路径>。
