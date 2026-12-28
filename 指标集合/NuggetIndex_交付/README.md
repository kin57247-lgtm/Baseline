# NuggetIndex（跨数据集适配）

每个任务目录可单独交付。点击题数打开正式问答结果。构图历史按原目录名保留，最终索引由问答 run.json 的 build_run 指定。

| 数据集 | 题数 | OK | ABSTAIN | 失败 | 事实数 |
|---|---:|---:|---:|---:|---:|
| [Temporal583](temp__NuggetIndex/交付说明.md) | [583](temp__NuggetIndex/NuggetIndex_Temporal583_qa_full_20261227_232017/results.jsonl) | 412 | 171 | 0 | 7661 |
| [ComplexTR329](ctr__NuggetIndex/交付说明.md) | [329](ctr__NuggetIndex/NuggetIndex_ComplexTR329_qa_full_20261227_235559/results.jsonl) | 245 | 84 | 0 | 3948 |
| [ECT-QA Local base](ect__NuggetIndex/交付说明.md) | [656](ect__NuggetIndex/NuggetIndex_ECT-QA-Local-base_qa_full_20261228_001109/results.jsonl) | 495 | 161 | 0 | 6952 |
| **合计** | **1,568** | **1,152** | **416** | **0** | **18,561** |

原始问答和构图文件按各运行的校验清单复制，未附密钥或环境文件。评测由汇总方完成。实际启用了应用层重试，ComplexTR329 包含一次 GPT 补建。每组交付说明列出运行差异及用量。

在此目录运行以下命令，可检查文件、索引和逐题账本关联。指定原交接包路径后还会调用包内 verify.py。

~~~powershell
python -B -X utf8 verify_delivery.py ../baseline_handoff_3057212701c8
~~~
