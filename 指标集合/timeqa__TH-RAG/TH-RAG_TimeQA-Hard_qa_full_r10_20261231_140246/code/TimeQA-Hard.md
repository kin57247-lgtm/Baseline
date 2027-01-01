# TH-RAG × TimeQA-Hard 运行说明

任务为 `timeqa__TH-RAG`，协议为 `timeqa-hard-dyg-20261229-v1`。使用 12 月 29 日交接包内的 DyG 发布版，独立建图，固定 3,159 篇、3,324 窗、2,613 题。输入路径相对 TH-RAG 为 `../20261229说要加的实验/TimeQA_Hard_DyG/TimeQA_Hard_DyG/`。使用同版本、同策略的本方法断点。禁止拼接其他模型、旧数据或其他方法的结果。

## 1. 先做离线检查

```powershell
Set-Location 'D:\Desktop\jxc实验\TH-RAG'
.\run_timeqa.cmd check
```

启动器使用 `D:\Software\Anaconda\envs\jxc-rag\python.exe`。离线检查调用交接包 verify.py，验证数据、固定窗口原文偏移、仓库提交、提示、BGE-M3 权重、词表和全部构图请求的代理词元长度。此步骤不验证网络、余额或密钥。只要不指定 --run，build、qa 和 supplement 都只做检查。

## 2. 配置本批获准使用的接口

确认任务认领和费用授权后使用。默认从本次 PowerShell 进程的 TIMEQA_BUILD_API_KEY 和 TIMEQA_ONLINE_API_KEY 分别获得构图、在线密钥。URL 和模型由交接包固定。另一种方式是明确指定本批授权的凭据文件。只有文件里的账户已获准用于此批时，才执行以下示例。

```powershell
$env:TIMEQA_ENV_FILE = 'D:\Desktop\jxc实验\.env'
```

指定文件后，仅从该文件读取。兼容 GRAPH_BUILD_API_KEY、ANSWER_API_KEY 及可选的 GRAPH_BUILD_API_URL、ANSWER_API_URL。URL 若与配置不符即停止。不要把凭据复制到代码或交付目录。不同账户、不同机器和未使用相同文件锁的程序需自行协调总并发。启动器默认 2，所有使用工作区 .complextr-api-slots 的进程合计最多 8 次并发请求。

## 3. 构图

```powershell
.\run_timeqa_build_glm-5.3-flash.cmd --run --workers 2
```

若先试前 10 窗，可在以上命令末尾加 `--limit 10`。再执行不带 limit 的命令时新建目录并复用匹配的检查点。仅构图时不会读取题面。每窗一次 glm-5.3-flash，low、thinking enabled、temperature=0、max_tokens=65536。全部窗口都有记录后合并共享图并构建本地 BGE-M3 索引。默认 batch 16，显存不足可调低。只恢复本地合并和索引使用 `.\run_timeqa.cmd index --batch-size 8`，不发 API 请求。

检查 progress.json 和 failed_windows.jsonl。正式交接模式没有自动补发，包括 502 和超时。无回执、解析失败、限流、空三元组及拒绝分别留痕。核账并另获补建授权后，以下命令仅使用相同提示对已保存的 GLM 明确拒绝窗口以 Terra 补一次。无需补建时跳过。

```powershell
.\run_timeqa_supplement_gpt-6.1-terra.cmd --run --workers 2
```

若尚有失败，默认阻止问答。经复核决定接受不完整图时才在首次 QA 命令末加 `--allow-partial-index`，运行记录将标注差异。问答开始后冻结索引。不要把以前 ECT-QA 的 502 重试脚本应用到本批。

## 4. 全库问答

```powershell
.\run_timeqa_qa_gpt-6.1-terra.cmd --run --workers 2
```

试前 10 题可加 `--limit 10`。按文件原序恢复，limit 包含已完成记录。两对同文题 ID 934/935 和 3075/3076 分别调用并独立记账。全库共用一份共享图。使用作者短答提示，K1=30、K2=5，主题 5–10，每主题子主题 10–25，候选不足按作者逻辑收缩。在线 gpt-6.1-terra 的 max_completion_tokens 依次为 4096、8192、65536，不发 temperature、top_p、thinking、max_tokens。证据和完整请求超过 65536、81920 时记录容量异常。原方法无额外时间模块，保留题面与正文的时间表达，来源发布日期未知。

正式模式中断后用原命令继续。保留失败和无回执记录，已成功请求不重发。检测到账户问题、限流、模型不匹配或连续三次无回执会暂停派发。运行中不要改代码、提示、语料或模型配置。若配置变化会拒绝拼接旧版记录。

## 5. 重试策略与断点

两份说明对同一请求的重试次数有不同要求。默认按 TimeQA-Hard 交接包使用 `--retries 0`。需要单独按《0_脚本.md》运行时，以下命令分别用于构图、问答、导出。按阶段执行，先核对构图结果再做问答。此模式偏离正式交接设置，配置和 run.json 均会标记，不能混作正式结果。

```powershell
.\run_timeqa_build_glm-5.3-flash.cmd --run --workers 2 --retries 10
.\run_timeqa_qa_gpt-6.1-terra.cmd --run --workers 2 --retries 10
.\run_timeqa.cmd export --retries 10
```

同一实验所有阶段都要使用相同的 `--retries`，包括本地索引和另获授权的补图。SDK 重试始终为 0。十次模式中，同一 API 请求的 HTTP 401、403、408、429、500、502、503、504、524、网络异常、空回复、截断与异常响应共用十次重试，依次等待 2 至 20 秒，每次增加 2 秒。首次加重试合计最多 11 次。耗尽后记录该条并继续下一条。保留明确拒绝，不自动切模型。重跑相同命令只补未完成或失败条目，保留可复用的成功子请求。没有可用三元组时仅保存报告，不建空图。

构图和问答都支持 `--fresh`。它会跳过该阶段的断点并可能产生重复费用，仅在明确授权另开独立批次时使用。问答即使加此参数也使用已封存的图。每次续跑或导出会复制所需文件，旧目录不变。全量运行可从前 N 条扩展。请预留索引及账本副本所需磁盘空间。

## 6. 日志和本地文件

在 `results/timeqa__TH-RAG/` 下为每次作业创建 `TH-RAG_TimeQA-Hard_阶段_范围_r重试次数_YYYYMMDD_HHMMSS/`，使用本机启动时间，重名追加 `_01` 等序号。预检不创建实验目录。目录名同时用作本地文件前缀。

- `*_progress.log` 和终端同步显示阶段、样本编号、完成数、复用、本次成功和失败、耗时与预计剩余时间。每 30 秒刷新。已封存的历史失败单列。ETA 只估算逐条处理，后续合并、索引与打包另计。查看 `progress.json` 可获取最新状态。
- `*_config.json`、`*_samples.json` 和 `records/*_record_编号.json` 分别保存配置、原始样本和单条处理详情。
- `*_predictions.json` 按输入顺序收录有效结果，含原答及账本、检索路径引用。构图记录通过 source 指向三元组。TH-RAG 不生成推理程序。
- `*_failures.json`、`*_metrics.json` 记录错误、有效数、失败数及本次总耗时。没有金标或跳数，Accuracy、Macro-F1 与分跳指标为 null。进度到 100% 时仍需查看失败数。

## 7. 核验与交付

```powershell
.\run_timeqa.cmd export
```

导出不调用模型。本地进度和带时间戳的辅助文件留在作业目录，交付文件保留规范固定名。run.json 保存实际会话命令、时间、环境、索引和差异。全部题目处理后按 2,613 行保存 results.jsonl，并运行官方校验。有 FAILED 或 NO_RECEIPT 时标为 incomplete，退出码 2，保留结果并单列 unresolved.jsonl。仅试跑的 partial_results.jsonl 不交付。usage.csv 的 online_total 已包含三个在线阶段，不能再次相加。sent 为含历史在内的原始请求总数，this_run_sent 是本批新增，prior_sent 是继承量。多批核账只累加各批新增量。缓存词元、推理词元是细分用量，未报告的值记 null。

交付目录为 `deliverables/<run_id>/`。先交 summary.zip，对方可先检查配置、压缩结果、用量与逐文件清单。另交 artifacts.zip 和 SHA256SUMS.txt。两卷解压至同一目录，合并为 `timeqa__TH-RAG/<run_id>/`。脚本不会上传或发送文件。两份本地语料缓存不随包重复分发。若需恢复，将同版交接数据放到上述位置，在本项目运行 `python -B timeqa_export.py <解压后的运行目录>`，按索引清单哈希验证恢复值。评分由主实验方统一执行。本批不推导 Doc F1。

代码按 Tiabet/TH-RAG 的 6543fc2a8f5aadecd3032352d7d31dcd5791ec73 版本运行，依赖版本见 code/environment.lock。可在该版本上应用 code/upstream.diff，复制 code/ 下新增脚本与适配文件，保留路径和文件字节。使用 Python 3.11 或当前 jxc-rag 环境，模型文件位置见 timeqa_bge.py，计数词表须已缓存。
