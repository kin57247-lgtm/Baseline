# TG-RAG × ComplexTR329 实验交付说明

2026-12-23 · R4 · hanjiale/Temporal-GraphRAG · 58a57e0bc173064fa0ad7ccf595cf6e266523619

本包只对应交接清单中的 TG-RAG × ComplexTR329 一个实验位置。建议先打开 [REPORT.html](REPORT.html)。[原始运行](results/TG-RAG_ComplexTR329_QA_20261223_164203/) 与 [无 Gold 解析重评](results/TG-RAG_ComplexTR329_R4_v2_20261223/) 均按 `protocol/return_template.json` 保存 16 件必交材料及附加审计文件。两版共享同一批请求、原始回复和检索，算一次成本。没有逐题择优拼接。完整账本含服务回执、模型返回的推理字段和原文，仅供授权接收方使用。

## 1. 成绩与适用范围

| 版本 | 包含式命中 | Common EM | Precision | Recall | F1 | DyG 原生 Accuracy | DyG 原生 EM |
|---|---:|---:|---:|---:|---:|---:|---:|
| v1 原始 | 16/329（4.86%） | 1.52% | 3.51% | 6.94% | 4.19% | 4.86% | 1.52% |
| v2 重评 | 51/329（15.50%） | 7.90% | 13.62% | 18.07% | 14.82% | 15.50% | 7.60% |

- 主分按发布版标量答案计算。70 道原始多答案题取发布版首个答案。v2 在 329 题完整标注上的 ANY、ALL、平均覆盖率依次为 17.02%、15.20%、16.11%，在 70 题子集上为 10.00%、1.43%、5.71%。两版全精度对照见 [comparison.csv](audit/comparison.csv)，各版 scores.json 保留 Common、DyG-native 和 OriginalReference 独立口径。DyG 原生多值分支使用覆盖比例。
- 原始全文包含字符串共 76/329，仅作诊断。主分只取可见回复中的确定性连续跨度。无标签开发的 v2 针对日期推算、陈述关系、资料不足后的肯定回答和多值结论做全量重放，未根据逐题得分改写预测。新版解析在同批回复上开发，尚未验证跨数据集泛化。若作横向比较，须统一解析协议后再比较，不能把新增 35 个净命中解释为模型或检索提升。
- 预测与标签读取分进程。v1 的 raw_frozen.json 记录首次解析前的文件，v2 保留这份历史记录。核对历史哈希时以 v1 为根。v2 的独立预测锁见 predictions_frozen.json，完整输出以其 run_manifest.json 为准。两版原始结果逐字节保留，较早日志中的绝对路径是源环境记录。

## 2. 构建与查询

- 全部问题共用 112 篇文档和 160 个既定窗口，最大 3,000 token，48 处重叠各 300 token。原文、窗口与图谱 KV 已逐条核对。未按问题缩库，未添加文章时间。独立图含 4,012 个实体、5,206 条关系、742 个时间节点、534 条时间边、742 份社区报告和 1,978 个关系向量。图附件包含验收图的 8 个文件和最终构图 SQLite 账本。模型权重和密钥不随包返回。
- 模型、版本和代码哈希见 resolved_config.json。沿用官方提示、示例及默认金融实体类型，可能不完全适配人物传记，未加自研本体。回答格式为 Multiple Paragraphs，无强制 JSON 格式通过率。跨方法即使共享语料与模型，提示、原生检索配额、实际上下文和回复长度仍可能不同。
- 329 个实际 QueryParam 均核验为 local，top_k 50，relations 种子，sub_graph=true，mix_relation=false，三项局部配额 4000/6000/2000。社区摘要开启，增强检索、季节性匹配与增量构建关闭，gleaning 为 0。见 query_runtime.jsonl。所有模型调用按 template 与 body.messages 追踪提示。
- **混合构图**。两次构图作业共 944 次实发，Flash/low 938 次（931 成功，7 次 400/1301），Terra/low 6 次显式恢复（4 个窗口、2 份报告），6 次均成功且与父请求消息一致。第 796 次拒绝对应的旧社区输入已变化，记录由第 921 次取代。最终图实际采纳 160 个窗口与 742 份报告的回执，其中 896 个 Flash、6 个 Terra。中间作业失败与重算开销保留在原始账本。见 [恢复明细](audit/build_recovery.csv) 和 audit/build/build/complete.json。
- **一次在线运行**。Terra/low 实发 985 次，时间提取和层级识别各 329 次，最终回答 327 次。323 题得到完整可见回复。query:16、19、20、25 返回 HTTP 502，query:296、327 仅有两次规划请求，未获得最终回答回执，未推断具体内部原因。6 题均按空答案留在分母，详见 [失败表](audit/online_failures_6.csv)。
- 自动重试为 0，构图各作业和问答实际峰值均为 1。两次构图作业墙钟合计 12,160.34 秒，未计停机间隔，原问答至评分 5,510.24 秒。缺失 usage 记未知，金额 NA，推理 token 是输出的一部分。分阶段时延、成功率与队列可用性见 [stage_usage.csv](audit/stage_usage.csv) 和 [acceptance.json](audit/acceptance.json)。账本的重评副本不重复计费。

## 3. 检索和拒答

327 题文档排序可核验，2 题 UNKNOWN。关联文档覆盖率 Native 202/327，Delivered 79/327。仅作单一 context 文档诊断；完整事实句、语义链和独立时间约束准确率均 NA。两个口径各有 P/R/F1、@5/10/20、nDCG、MRR、有效均值及固定分母下界。重复文档是去重计数，同一文档的其他窗口可能仍已交付。123 道命中后未进入回答输入的情况均复现为 4,000 token 原文配额截断。配额模拟未进入正式预测。

原 201 条拒答中 197 条保留、4 条改为解析成功。另有 37 条改判为拒答。该判定依据可见文本，无独立人工拒答标签。参见 [复核报告](results/TG-RAG_ComplexTR329_R4_v2_20261223/复核报告.md)、[329 题追踪](audit/question_trace_329.csv) 和 [新旧判定](results/TG-RAG_ComplexTR329_R4_v2_20261223/transitions_329.csv)。

## 4. 离线验收

在解压后的主包目录运行。基础校验只需 Python 3.10 以上标准库，不启动 TG-RAG。附加校验需提供原交接目录和已解压图附件。后者可单独以 --graph 指定，复算评分需 pandas（本机验证版本 2.3.3）。脚本不联网、不修改两版结果。

```powershell
python -B -X utf8 .\verify_delivery.py
python -B -X utf8 .\verify_delivery.py --handoff 'D:\Desktop\jxc实验\Temporal583_ComplexTR329_基线补实验交接_20261207' --graph '..\TG-RAG_ComplexTR329_graph_20261223'
```

- SHA256.json 覆盖除自身外的主包文件。每个 ZIP 另有 .sha256。delivery.json 指向两版结果，并记录图附件 ZIP 校验值。protocol 仅复制适用的协议、评分器和无标签输入，manifest.json 是原交接包完整清单，未复制 evaluation 标签和无关数据集。评分后审计表含关联文档信息，禁止重新送入上游。
- source 提供适配器、两版解析器、评分脚本和关键官方文件快照。依赖以指定上游提交和各版 official_commit_and_patch.diff 为准。源脚本使用实验机路径和冻结哈希，重建运行环境时需恢复原项目布局。接收方仅验收和复算成绩无需调用付费入口。
- audit/build 保留预检记录、两次构建的阶段日志和验收信息。预检报告内模拟测试与初始失败记录不代表最终构图状态。以最终 COMPLETE、两版 SCORED 为准。
