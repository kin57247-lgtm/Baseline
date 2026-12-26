# GraphRAG-L × ECT-QA Local base

任务为 `ect__GraphRAG-L`。工作目录与 GraphRAG-L 源码、baseline_handoff_3057212701c8、models 并列。使用同名 GraphRAG-L Conda 环境。384 篇文档、697 个固定窗口和 656 道题。构图只加载原文和窗口。文档保留股票代码、财务年度、季度、URL 日期，原始 ID 与 Unicode 偏移见 input/window_map.jsonl。

## 运行

```powershell
Set-Location -LiteralPath 'D:\Desktop\jxc实验\GraphRAG-L_ECTQA656'
conda activate GraphRAG-L
python -X utf8 .\scripts\build_graph.py
```

以上命令仅预览。确认服务、余额和预算后，正式构图使用下面的命令，会产生 GLM 调用费用。

```powershell
python -X utf8 .\scripts\build_graph.py --run
```

入口只执行构图、社区报告、向量索引和本地核验，不启动 656 题问答。每次运行生成独立 results/GraphRAG-L_ECTQA656_full_日期_时间/。重启时使用同一命令，保留以前的目录。成功回执须通过格式校验，且代码、配置、输入、原生提示及完整请求匹配才会复用。会重新执行本地图处理，变化的下游请求可能计费。禁止同一任务多进程重复启动。

- 构图固定使用 glm-5.3-flash，单并发，SDK 隐式重试关闭。窗口抽取、描述摘要和社区报告各自按逻辑请求计数。按用户要求覆盖交接包零重试设置，含首次共 10 次，逐次等待 1、2、4、8、16、30、30、30、30 秒。第 10 次失败后保留失败状态，继续下一项。挂起时每 30 秒显示心跳。已预留但未拿到回执的尝试也占次数，需对账。每次请求都可能计费，不自动切换账户或模型。
- 本次不使用 GPT 补图。在线适配器按配置使用 gpt-5.6-terra，未验证远端身份。凭据优先从进程环境读取，其次读取上级目录单独提供的 .env。地址及密钥变量分别为 GRAPH_BUILD_API_URL、GRAPH_BUILD_API_KEY 与 ANSWER_API_URL、ANSWER_API_KEY。构图只需要前一组。不要把密钥写进脚本、配置或日志。
- 697/697 仅代表窗口抽取结束。继续查看描述摘要、社区报告和向量生成阶段。以 run.json 结束状态和 graph_check.json 为准。COMPLETED_WITH_SKIPS 表示存在跳过或覆盖缺口。缺少有效实体或关系时无法生成有效图，依赖、磁盘和 CUDA 等系统性错误会单独报错。
- requests/ 保存请求意图、脱敏回执及用量。records/ 保存窗口结果。skipped.jsonl 实时追加耗尽的条目。*_failures.json 区分单次失败和最终跳过。*_progress.log 为进度日志。*_usage.json 为分阶段实际用量，未提供价格时金额为空。graph/ 为 Parquet 表，db/ 为独立 LanceDB 索引。
- 配置见 config/experiment.json，原生提示见 prompts/。交接包共同参数中的 automatic_retries=0 为原始规定，实际构图上限以 build_max_attempts=10 为准。正式构图和预检严格分开，preflight/ 中的模拟请求、合成数据和输入往返检查均不参与正式恢复。

## 复查准备工作

以下脚本均不发真实模型请求。若重新部署脚本，先建齐目录，依次执行以下命令，任一步失败先处理该项。03 仅核对本地凭据格式和入口。04 用模拟服务与合成样本检查失败后继续、成功记录复用及原生检索，不能验证远端可用性。

```powershell
python -X utf8 .\scripts\00_check_env.py
python -X utf8 .\scripts\01_prepare_data.py
python -X utf8 .\scripts\02_check_embedding.py
python -X utf8 .\scripts\03_check_local_credentials.py
python -X utf8 .\scripts\04_preflight.py
```
