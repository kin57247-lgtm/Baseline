# DyG-RAG × TimeQA-Hard

版本 timeqa-hard-dyg-20261229-v1，任务 timeqa__DyG-RAG。只用交接包的 3,159 篇原文、3,324 个窗口和 2,613 个问题位置。原始 ID 有跳号，两对同文题独立处理，禁止用行号推断文档。构图进程不读取题目。全库检索只用当前任务封存的图。没有参考答案或文档金标，不调用评委和盲提模型，不算 Doc F1。

## 1. 离线检查

在 PowerShell 切到仓库。脚本直接使用本机 DyG-RAG 环境，设置 PYTHONHASHSEED=42，离线加载本地权重。时间源不使用系统日期。预检验证交接包、提交、代码补丁、固定来源、词表、权重、请求体和凭据变量是否存在，无法确认余额与联网状态。Smoke 使用人工语料及模拟回执。

```powershell
Set-Location -LiteralPath 'D:\Desktop\jxc实验\DyG-RAG'
.\experiments\timeqa_hard\run_preflight.ps1 -Smoke
.\experiments\timeqa_hard\run_build_timeqa_hard_glm-5.3-flash.ps1
```

## 2. 正式构图

按 task_id 确认分工和费用授权后执行。下文带 -Build 或 -Run 的命令会调用外部模型。默认构图并发 2，每次一个窗口，问答串行。请把同一账户下其他进程计入 8 路总上限。工作区 .env 中 GRAPH_BUILD_API_KEY 用于 GLM，ANSWER_API_KEY 用于 Terra。不要将密钥文件放入结果目录。

```powershell
.\experiments\timeqa_hard\run_build_timeqa_hard_glm-5.3-flash.ps1 -Build
```

构图结果位于 runs/timeqa__DyG-RAG/DyG-RAG_TimeQA_Hard_full_启动时间。GLM 显式 temperature=0、thinking enabled、low、max_tokens=65536。保留原生事件提示和固定窗口，不二次切分，单进程计算关系。写入 run.json、sealed.sha256、usage.csv、请求账本、失败明细和 index。意外中断时使用以下命令，替换目录。

```powershell
$build = '实际的构图目录'
.\experiments\timeqa_hard\run_build_timeqa_hard_glm-5.3-flash.ps1 -Build -ResumeDir $build
```

### 重试策略与交接差异

本实验按负责人指定采用 `0_脚本.md` 的重试次数。交接包原值 `common.automatic_retries=0` 保留作比对，实际应用层每个请求首次发送 1 次，失败后最多重试 10 次，SDK 重试 0 次。构图、联合解析、最终回答和已授权补跑分别计数。HTTP 401、403、408、429、500、502、503、504、524、网络异常、空回复和结构异常共用当次请求的额度。重试前依次等 2、4、6、8、10、12、14、16、18、20 秒。成功立即停止。重试可能增加用量和费用，尤其是没有收到回执的超时请求。

明确拒绝和有效拒答单列，禁止自动切模型。耗尽后立即写失败、原编号、次数和原因，继续下一条。所有窗口都失败时保存账本，状态为 failed_no_graph，不发布索引。配置、日志、run.json 和 costs.json 标注 protocol_deviation。usage.csv 逐次列出请求 ID、前次 ID、重试序号、耗时和用量。

每次正式启动创建新时间戳目录，原目录保留。普通启动自动续接最近中断的同配置作业，复用成功回执，退避中断保留已用次数，不自动重发状态未明的在途请求。每 30 秒记录一次等待进度。-Fresh 只在尚无请求回执时生效。封存后补发须先核账，普通启动不会再次提交已耗尽次数的请求。

```powershell
.\experiments\timeqa_hard\run_build_timeqa_hard_glm-5.3-flash.ps1 -RetryFailedFrom $build
.\experiments\timeqa_hard\run_build_timeqa_hard_glm-5.3-flash.ps1 -Build -RetryFailedFrom $build -ApprovedLedger '已核对的ledger_sha256'
```

第一条只列出可补发的 GLM 失败请求。第二条仅在获得授权后执行，使用相同 GLM 参数。每次补跑选择最近一次目录，保留历史尝试。

## 3. 可选的明确拒绝补抽

只在构图已封存、GLM 明确拒绝且另获补抽授权时使用。第一条只核对并打印可补窗口及原账本 SHA-256。第二条仅在批准该窗口集合和哈希后执行。Terra 按原提示每窗只启动一轮授权补抽，技术失败按上述策略重试，记录与原拒绝的关联。保留原图，独立生成新时间戳目录并标记 mixed_build。中断时使用 -Build -ResumeDir 指定最新目录，复用已记录尝试。超时、限流、空事件和格式错误不会转给 Terra。

```powershell
.\experiments\timeqa_hard\run_build_timeqa_hard_glm-5.3-flash.ps1 -SupplementFrom $build
.\experiments\timeqa_hard\run_build_timeqa_hard_glm-5.3-flash.ps1 -SupplementFrom $build -ApprovedLedger '已核对的原账本SHA256' -Build
```

## 4. 问答

只有一份封存图时自动选取。若有多份，请在以下命令加 -BuildDir 并传入选定的构图目录。构图仍有失败时默认阻止付费问答，只有经确认接受缺失后才加 -AllowPartialBuild。先执行第一条核验索引，再执行第二条启动。第三条仅用于续跑。

```powershell
.\experiments\timeqa_hard\run_qa_timeqa_hard_gpt-6.1-terra.ps1
.\experiments\timeqa_hard\run_qa_timeqa_hard_gpt-6.1-terra.ps1 -Run
.\experiments\timeqa_hard\run_qa_timeqa_hard_gpt-6.1-terra.ps1 -Run -Resume
```

在线模型为 gpt-6.1-terra，reasoning_effort=low。每题一次联合时间实体解析（query_keywords，8192），一次最终回答（65536）。在线省略 temperature、top_p、thinking、max_tokens。无来源发布日期，未知事件时间为 static。以题面联合解析的起止端点分别保留粒度，未消歧不取首年，不填当前日期。回执保留原始表达，轨迹记录端点、时间向量检索、排序、CE 和图游走。完整保存 Time-CoT 回答。按窗口事件频次记录预算前排名，事件按时间展示，送答单元保留上下文切片和实际支持窗口。代理预算超限先从尾部移除完整窗口，再移除事件。无排序或无送答时说明原因。

封存问答后补发失败项时，先核对第一条输出的目标和 approved_sha256。获批后第二条仅补发对应失败阶段，复用先前成功的解析和回答，禁止跨题复用。使用含缺失窗口的图仍需显式 -AllowPartialBuild。

```powershell
$qa = '实际的问答目录'
.\experiments\timeqa_hard\run_qa_timeqa_hard_gpt-6.1-terra.ps1 -RetryFailedFrom $qa
.\experiments\timeqa_hard\run_qa_timeqa_hard_gpt-6.1-terra.ps1 -Run -RetryFailedFrom $qa -ApprovedLedger '已核对的approved_sha256'
```

## 5. 校验与交付

问答目录在 runs/timeqa__DyG-RAG 下。结束时调用交接 verify.py，失败与无回执仍保留原位置，状态为 INCOMPLETE 时不要宣称结果已收齐。可在无网络的情况下执行打包，目录不唯一时补充 -RunDir。

```powershell
.\experiments\timeqa_hard\run_package.ps1
```

交付目录为 delivery/timeqa__DyG-RAG/问答运行名。先传 01_results.zip 和 SHA256SUMS.txt，再传 02_evidence.zip。两包解压到同一空目录后按 checksums.sha256 校验。报告中的 token 以供应商实报为准，缺失用量记 null。构图和问答账本分开，每次尝试只计一次。不含原始输入副本、模型权重、虚拟环境或本地逐题续跑检查点。

复现时以 run.json 记录的提交为基准应用 code/graphrag.diff，复制 code/code/ 下的适配代码到仓库根，按 code/requirements.lock.txt 准备环境、交接包和本地模型。若需恢复交付包中省略的两份固定语料存储，使用 DyG-RAG 环境在仓库根执行以下离线命令。文件哈希须与原运行完全一致。

```powershell
python -B -X utf8 -m experiments.timeqa_hard.restore '解压后的问答运行目录'
```
