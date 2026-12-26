# GraphRAG-L × ECT-QA 656 题交付包

## 运行结论

- 构图状态：COMPLETED。384 篇文档、697 个固定窗口、2997 个实体、5532 条关系、604 个社区及 604 份社区报告。
- 问答状态：COMPLETED_WITH_FAILURES。656 题均保留结果，655 题收到回答，1 题因证据容量超限而未发送。
- 共享图 SHA-256：1c391f20f813fe8413c9cacc2424f2437c17f3bf52a2252d027a2122be76bf84。
- 在线模型标识：gpt-5.6-terra 兼容通道，服务后端身份尚未独立认证。
- 问答评测关闭。未计算 Accuracy、Token F1 或 Doc F1，不能把 HTTP 成功率当回答正确率。
- 费用未估算。服务商价格未提供。请求用量见 qa/GraphRAG-L_ECTQA656_qa656_20261226_131840_usage.json。

## 目录

- graph/graph/ 和 graph/db/ 保存唯一一份最终图与三类向量索引。
- graph/requests/ 保存构图原始请求意图及脱敏回执，graph/*request_ledger.jsonl 提供汇总账本。
- qa/results.jsonl 按原题顺序保存 656 条逐题回答、实际交付证据、窗口/文档映射、重试记录和状态。
- qa/requests/ 保存问答请求意图及脱敏回执。qa/*request_ledger.jsonl 为摘要账本。
- input/ 保存固定输入。code/ 保存适配代码、原生提示导出、运行配置和环境清单。
- checksums.sha256 覆盖本包全部文件，但不包含自身。

## 已知限制与失败项

- ectqa:local:base:261 问题“What were the operating margins of Home Depot Inc, Skechers U.S.A., Inc., and JD.com in Q1 2023?”未发送。请求证据为 65,883 tokens，超过 65,536 tokens 上限。预测行保留空回答及容量原因。
- ectqa:local:base:2 前 5 次请求因 input_tokens_out_of_range 收到 HTTP 400，第 6 次连接超时，第 7 次再次 HTTP 400，第 8 次成功。连接超时的服务端处理和费用状态无法从现有回执确认。
- qa/results.jsonl 保留原始实验字段。检索适配器没有导出可复核的完整候选排序分数，因此不能从提示中的证据顺序推断 ranked 排名。
- 本包不含 Gold 或参考答案，待授权评测后再补充评分结果。
- qa/ 有意不重复存放逐题 records/、预测 JSON 数组和第二份图/向量库。原始逐题结果、全部问答请求及唯一图副本均已保留。
- 原始工作区运行目录未修改。密钥及 .env 未打包。
