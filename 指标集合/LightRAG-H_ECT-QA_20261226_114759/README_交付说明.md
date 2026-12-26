# LightRAG-H · ECT-QA Local base 交付清单

**任务 ect__LightRAG-H，共 656 题。** 汇总时只读取本目录的 [results.jsonl](results.jsonl)。按原序从 ectqa:local:base:0 到 655，每题一行，656 条 OK，0 条失败。OK 表示取得有效回复，回复中的自然语言拒答仍按原文保留。QA Accuracy、Token F1、Doc F1 由汇总方统一评定。本包没有 Gold、评委结果或盲提取结果。

## 文件索引

| 路径 | 核查内容 |
|---|---|
| [run.json](run.json) | 交付编号、三个阶段的起止时间和原始运行编号、输入与模型版本、检索参数 |
| [results.jsonl](results.jsonl)、records/ | 原始回答、原生答案、排序候选、实际送达内容、字符偏移、来源和账本引用 |
| [构图清单](provenance/shared_graph/build_manifest.json) | 384 篇文档、697 个窗口均已抽取，5,754 个实体和 8,957 条关系。storage/ect384 保留图与向量，windows.jsonl 连接原窗口与抽取请求 |
| provenance/queries/ | 每题检索、裁剪、引用及送达记录。实体、关系和窗口各自排序，跨列表没有统一相关性分数。缺少直接向量命中时分数可为空 |
| ledger/build/ | requests 保存构图有效记录，retries 保存逐次补发。构图记录内 ledger/retries 路径在此包对应 ledger/build/retries |
| ledger/requests/、[在线索引](ledger/request_ledger.jsonl) | 全量及补跑共 1,343 次在线请求，含错误、回执与用量。索引中 record 相对所属账本目录解析 |
| [分阶段用量](ledger/stage_usage.json)、[原始统计](ledger/usage.json) | 前者逐次核算，后者保留运行时汇总、时延和构图恢复信息 |
| history/build/、history/full/、history/retry347/ | 原运行清单、构图预检和进度、全量日志、原 347 记录、旧校验清单。补跑日志与空失败列表保留在根目录 |
| code/ | 固定环境、原生提示、完整增量适配源码、特殊恢复脚本和离线验包工具。上游 lightrag/ 未修改 |
| [checksums.sha256](checksums.sha256) | 根清单覆盖除自身外全部文件，包含历史清单。历史清单仅用于还原原运行，不能代替根清单 |

## 合并经过

1. 使用 ect384_v2 发布的共享图。GLM 有 15 个逻辑请求被拒绝，Terra 对原消息补判，最终 13 个窗口使用 Terra 抽取，684 个窗口使用 GLM 抽取，另有 2 项 Terra 摘要。见 [恢复报告](provenance/recovery_report.json)。
2. 全量运行从 2026-12-26 00:17:52 至 03:47:54（UTC+8），655 题成功。编号 347 的关键词成功，回答阶段 11 次均无回执。
3. 当日 11:47:59 开始补跑。复用原问题、关键词、146 条送达证据及完整请求体，新增一次回答请求成功。只替换编号 347 的结果，其余 655 行保持原字节。该题 latency_ms 仅计本次补跑，prior_latency_ms 记录原耗时。原始失败轨迹见 [347.json](history/full/347.json)。验包工具用原记录替换回这一行后复算原始全量文件摘要，无需再保存一份重复大文件。

## 分阶段用量

按发送尝试计数。输入和输出仅累加供应商实报 token，含原格式异常回复。推理 token 已包含在输出中，缓存 token 已包含在输入中。

| 阶段 | 尝试 | OK | 已知输入 | 已知输出 | 缺少用量 |
|---|---:|---:|---:|---:|---:|
| 实体关系抽取 | 713 | 697 | 2,734,818 | 1,463,940 | 15 |
| 合并摘要 | 703 | 701 | 576,330 | 248,063 | 2 |
| 关键词 | 663 | 656 | 435,559 | 43,537 | 7 |
| 全量回答 | 679 | 655 | 36,911,280 | 232,981 | 24 |
| 347 补跑 | 1 | 1 | 55,727 | 201 | 0 |
| **合计** | **2,759** | **2,710** | **40,713,714** | **1,988,722** | **48** |

构图共 1,413 个逻辑请求，含历史重试共 1,416 次尝试。两条恢复链分别是 EPD 首次格式异常后两次拒绝、EPAM US 首次无回执后一次成功。主账本已经保存最终状态，逐笔汇总改用这两项的初始状态和重试明细，以免重复计算。共 16 次拒绝涉及 15 个逻辑请求。全流程另有 30 次无回执和 2 次 HTTP 502。缺失用量与账单金额均保留为未知，不能推定免费。供应商未提供可核实金额，本包未套用估算费率。

## 参数差异

上游采用 HKUDS/LightRAG 提交 453dce83d6d0354a06e46c8d4029a0895c4e054b。默认值按无环境覆盖的 base.py、constants.py 与 lightrag.py 记录。核查 [生效配置](code/resolved_config.json)、[原生提示](code/prompts.json) 和请求体。

| 参数 | 上游默认 | 交接约定 | 实际使用 |
|---|---|---|---|
| 模式、重排开关 | mix、开 | hybrid、关 | hybrid、关，无额外重排器 |
| top_k、chunk_top_k | 40、20 | 40、20 | 40、20 |
| 实体、关系、总预算 | 6000、8000、30000 | 6000、8000、60000 | 6000、8000、60000 |
| cosine、gleaning | 0.2、1 | 0.2、0 | 0.2、0 |
| 输出样式 | Multiple Paragraphs | 同左 | 同左 |
| 向量批量 | 由后端设置 | 参考 16，允许调低 | 4，预检与 16 的最小余弦为 0.99999994 |
| 并发、重试 | 由调用方设置 | 账户至多 8 并发，重试 0 | 串行，传输层 0。按授权在线临时异常最多追加 10 次，构图初始 0，特殊恢复上限 10。347 另行授权补跑 |

输入沿用 697 个固定窗口，3000 token 上限、300 重叠，不重新切块。BAAI/bge-m3 使用固定版本 5617a9f61b028005a4858fdac845db406aefb181，1024 维 CLS、float32、L2 归一化，最大 8192，无查询前缀。证据及回答请求预算分别为 65536、81920，使用 o200k_base。全量按题序执行，无抽样种子。

构图使用 glm-5.3-flash，启用 thinking，max_tokens 为 65536。关键词与回答使用兼容通道 gpt-5.6-terra，max_completion_tokens 分别为 8192、65536，不发送 temperature、top_p、thinking 或 max_tokens。两类模型均使用 low、n=1、非流式。通道后端身份未经独立核实。

## 离线验包

在本交付目录打开 PowerShell。第一条 Python 命令仅需 Python 3.11 及以上标准库，第二条需原交接包。移动目录后调整 $Pack。不要在交付包内生成日志或缓存，否则根清单将报告新增文件。

~~~powershell
conda activate jxc-lightrag
$Pack = 'D:\\Desktop\jxc实验\baseline_handoff_3057212701c8'
python -B -X utf8 .\code\audit_delivery.py
python -B -X utf8 "$Pack\verify.py" ect__LightRAG-H .\results.jsonl
~~~

验包工具核对文件集合、逐文件摘要、共享图、请求体、回执、轨迹、用量和原始全量摘要。交接程序核对输入、题序对应、来源区间及证据切片，实际输出见 [校验记录](history/verify_output.txt)。校验无法判断答案语义正误。

## 复现实验

以下命令适用于已有 jxc-lightrag 环境和同级原始仓库的本机。使用独立工作树避免改动交付包和原实验。准备 Python 3.11.14、[98 项依赖锁](code/experiments/ectqa/requirements.lock)、CUDA 环境、已缓存的 o200k_base 和同级 models/BAAI/bge-m3/固定版本目录。模型权重、交接输入包、Git 仓库与密钥另备。按原环境校验源码、解释器和模型文件指纹。

~~~powershell
$Delivery = (Get-Location).Path
$Parent = 'D:\\Desktop\jxc实验'
$Repo = Join-Path $Parent 'LightRAG-H'
$Work = Join-Path $Parent 'LightRAG-H-ECT-repro'
if (Test-Path -LiteralPath $Work) { throw '请指定未使用的复现目录' }
git -c safe.directory=D:/Desktop/jxc实验/LightRAG-H -C $Repo worktree add --detach $Work 453dce83d6d0354a06e46c8d4029a0895c4e054b
if ($LASTEXITCODE -ne 0) { throw '工作树创建失败' }
Copy-Item -LiteralPath "$Delivery\code\experiments" -Destination $Work -Recurse
Set-Location -LiteralPath $Work
$env:PYTHONPATH = $Work
conda activate jxc-lightrag
python -B -X utf8 -m experiments.ectqa.build preflight
python -B -X utf8 -m unittest -v experiments.ectqa.qa.test_offline
~~~

### 复用已发布图

在上述新工作树预检成功后执行。拷贝的图保持原 ID，问答入口会验证绑定及所有存储文件摘要。

~~~powershell
$Build = Join-Path $Work 'results\ect__LightRAG-H\ect384_v2'
New-Item -ItemType Directory -Path "$Build\provenance" -Force | Out-Null
Copy-Item -LiteralPath "$Delivery\provenance\shared_graph" -Destination "$Build\provenance" -Recurse
Copy-Item -LiteralPath "$Delivery\ledger\build" -Destination "$Build\ledger" -Recurse
Copy-Item -LiteralPath "$Delivery\history\build\run.json","$Delivery\history\build\recovery_report.json","$Delivery\history\build\build_progress.json" -Destination $Build
Copy-Item -LiteralPath "$Delivery\code\retry_saved_gpt_receipt.py" -Destination "$Build\code"
~~~

**以下带 --live 的命令会调用付费接口。** 仅在另有授权时执行。同级 .env 单独提供 ANSWER_API_URL、ANSWER_API_KEY。使用新工作树会重新发起全量问答，无法保证在线生成内容逐字一致。

~~~powershell
python -B -X utf8 -m experiments.ectqa.qa --live
~~~

### 另行独立构图

在另一个已预检的空工作树执行，跳过复制共享图步骤。额外需要 GRAPH_BUILD_API_URL、GRAPH_BUILD_API_KEY。第一条完成后检查构图状态，仅在确有明确拒绝且获授权时执行后两条。异步错误、格式异常及无回执需逐笔核对。

~~~powershell
python -B -X utf8 -m experiments.ectqa.build build --live
python -B -X utf8 -m experiments.ectqa.build adjudicate --live
python -B -X utf8 -m experiments.ectqa.build build --live
~~~

构图入口只读已发布图。新构图的时间戳、摘要和图 ID 可能变化。原问答脚本绑定本包图 ID，新图应先另行验证并在新工作树重新绑定。code 根目录中的恢复脚本绑定历史请求，其中部分会写图或产生费用，仅供追溯。原补跑命令为 python -B -X utf8 -m experiments.ectqa.retry347 --live，只适用于原全量运行目录和清单哈希。普通验包无需调用任何模型。
