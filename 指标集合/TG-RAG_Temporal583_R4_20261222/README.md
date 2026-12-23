# TG-RAG × Temporal583 交付清单

解压后先打开 [交付报告](REPORT.html)。本包供接收方审核，覆盖交接矩阵中的一个实验位置。原始结果与 R4 v2 分开保存，两份账本相同，计算资源只计一次。交付包未附密钥、环境文件、Gold 标签、模型权重或图数据库。实发提示、原文、完整回执和运行路径属于实验审计资料，请限制在项目授权范围内使用。

## 接收结论

- [R4 v2 候选结果](results/TG-RAG_Temporal583_R4_v2_20261222_221624/scores.json) 包含式命中 93/583，EM 85/583，F1 14.78%。[原始结果](results/TG-RAG_Temporal583_QA_20261222_154838/scores.json) 保留 124/583。未逐题择优。
- **需确认的协议偏差**　交接要求自动重试为 0，构图、问答实际配置为 10。构图窗口 chunk-00146 出现供应商拒绝，使用 GLM 继续请求后成功。具体记录见 [delivery.json](delivery.json) 和 [异常与恢复表](audit/attempt_exceptions.csv)。不得将本包标作严格零重试实验。
- **解析边界**　只核验了 TG-RAG。跨方法比较前应统一回放解析规则。正文证据不足规则涉及 132 条，可能将带保留意见的回答标为拒答。正式修改解析规则时应重新冻结并全量回放。
- 两个运行目录各保留 [交接清单](protocol/return_template.json) 要求的 16 个原始文件及冻结记录。优先读取候选版的 run_manifest.json、scores.json、per_question_scores.csv、retrieval_metrics.json，随后可用 comparison.csv 逐题比对。程序中保留的本机绝对路径用于追溯，接收方使用相对路径和下方入口即可。

## 独立离线核验

在解压后的本目录打开 PowerShell，使用 Python 3.10 或更高版本。默认仅需标准库，无联网、无模型调用。

```powershell
python -B -X utf8 .\verify_delivery.py
```

脚本检查 SHA256.json 中每个文件的哈希、两份原始清单、固定语料、逐题参数、答案与拒答跨度、原始请求和证据关联，并使用两版冻结解析器逐题回放。默认只比较已保存的逐题得分和汇总，不读取标签。PASS 表示完整性校验通过，协议偏差仍然存在。

若原交接包与本交付文件夹位于同一父目录，以下命令会在上述检查通过后核对交接包与标签哈希，并用原版 score_answers.py 在内存中复算两版。也可将路径改为原交接包所在目录。

```powershell
python -B -X utf8 .\verify_delivery.py --handoff '..\Temporal583_ComplexTR329_基线补实验交接_20261207'
```

## 文件与统计口径

| 文件或目录 | 内容 |
|---|---|
| REPORT.html | 可离线阅读或打印的中文实验报告 |
| results/TG-RAG_Temporal583_R4_v2_20261222_221624 | 重评、冻结解析器、对比表及所有逐题记录 |
| results/TG-RAG_Temporal583_QA_20261222_154838 | 原始冻结结果、实发消息、请求回执、计费与补丁 |
| audit/acceptance.json | 接收、拒绝、截断、格式恢复、读入覆盖率和版本迁移。百分数的分母随项列明 |
| audit/query_runtime.jsonl | 逐题实际 QueryParam、图检索与总耗时（秒）、原生对象数量 |
| audit/question_audit.csv | 以 query_id 关联两版状态、配额、实发证据、请求及耗时。参考命中与排名仅在冻结后用于诊断 |
| audit/attempt_exceptions.csv | 16 条异常及关联链中的 11 条成功恢复记录。构图用 attempt_id，在线用请求 id。parent 指向前次尝试 |
| audit/build_freeze.json、preflight.json、parser_v1.py | 构图冻结、离线预检及原始解析器。原始图文件哈希在两版 resolved_config.json |
| protocol/ | 交接资料子集，含原协议、模板、评分脚本、固定文档、窗口和问题。manifest.json 是完整交接包的来源清单，本包文件以根目录 SHA256.json 为准 |

以 query_id 关联逐题文件，raw_response_id 关联最终回答请求，request_ids 顺序对应各阶段尝试。request_ledger.jsonl 内 body.messages 是实际提示，receipt 是供应商原始回执。回答跨度使用可见回复的 Python 字符下标 [start,end)。R4 v2 的 ABSTAIN、UNPARSED 保留分母，答案置空。failures.jsonl 也包含解析状态，不能直接作为 HTTP 失败计数。

原生回复类型为 Multiple Paragraphs，无强制 JSON 或短答格式，结构通过率记 NA。另列完整可见回复率及原版 UNPARSED 转为 v2 PARSED 的确定性恢复率。question_audit.csv 的 evidence_group 取值 no_hit、quota、partial、all，分别指候选未命中、命中但全在原文配额外、实际交付部分及全部参考文档。对齐时间戳数为 0 只说明列表为空。

构图首请求至末响应的跨度含跨作业等待。construction_cost.json 中 elapsed_seconds 为两次作业时长之和。API Token 用量按已有回执统计，未知数单列。图检索不消耗远程模型 Token。构建和问答共享同一批固定窗口，未改变正式检索配额。
