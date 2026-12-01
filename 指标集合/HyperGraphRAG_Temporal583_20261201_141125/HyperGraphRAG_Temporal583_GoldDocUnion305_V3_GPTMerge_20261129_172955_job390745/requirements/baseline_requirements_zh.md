# Temporal583 六个基线执行协议 V3

**所有六个基线在同一份 305 篇文章、381 个固定原文窗口上建立输入、图和索引，回答同一组官方 583 题。** 本轮唯一配置名为 `Temporal583-GoldDocUnion305-v3`。构图、索引和查询范围全部按 `scope_manifest.json` 固定。609 篇结果另存历史记录，主表仅接收通过本包范围验收的结果。

执行者负责各基线的构建、检索、问答、评分和产物回传。本协议所需的输入仅为固定版本的公开题库、语料、代码、权重和双方约定的服务配置。

## 1. 开跑前核对实际数据

1. 从 [MultiHop-RAG 官方仓库](https://github.com/yixuantt/MultiHop-RAG/tree/71ac0d0bd1f951d2d6b70311f7d2ae404e1ffa82) 取得固定提交的 `corpus.json` 和 `MultiHopRAG.json`。官方源文件 `corpus.json` 有 609 篇，仅用于生成本轮输入。
2. 用以下命令生成 305 篇全文、381 个固定原文窗口和 583 个只含题号及问题文本的查询。脚本核对两个源文件的 SHA256、官方行号、每篇正文和每个窗口的哈希。
   ```bash
   python scope_guard.py prepare --corpus /path/to/corpus.json --questions /path/to/MultiHopRAG.json --out ./inputs305
   ```
3. `corpus_305.jsonl` 的 305 篇是所有 583 题参考文章的全局并集。构图和索引以 `windows_381.jsonl` 为原文输入，一次建库供每题查询。`corpus_index` 是官方 `corpus.json` 的 0 基行号，`question_id` 是官方 `MultiHopRAG.json` 的 0 基行号。每个窗口是其文章正文内的半开字符区间。保留原标题、媒体、URL 和发布时间。
4. **框架加载时直接使用指定的 381 个原文窗口**。保留各方法原生实体、关系、社区、超边和 topic 的派生过程。通过加载适配关闭对共享原文重新分块的默认入口，包括 TH 和 HyperGraphRAG 的默认 splitter。窗口顺序、正文和来源映射以固定清单为准。构图进程只读正文窗口及公共元数据，在线查询读问题与索引，评分进程才读官方答案与逐题参考证据。
5. 从实际将被加载的构图或编码输入导出 `build_source_windows.jsonl`。每行含 `chunk_id`、`corpus_index`、`start`、`end`、`body`、`body_sha256`。从实际正文计算哈希。构图前核验一遍，正式 QA 前从落盘的原文索引或框架的原文到派生结构映射再次导出核验。验收使用实际消费清单。
   ```bash
   python scope_guard.py verify-index --actual /path/to/build_source_windows.jsonl
   ```
6. 回传 `PASS` 回执和实际配置。305 篇、381 窗口、583 题及各项哈希都一致才属于正式主表。GraphRAG-L/G 可共用同一份符合本协议的构建回执。609 篇构建产生的全局图、社区、topic 目录、索引和回答单独归档。本轮只接入已证明与 305 版输入及依赖完全兼容的局部缓存，逐项记录证据和原始成本。

### 优先复用已有产物

- 已有 305 版构建若能通过范围和依赖核验，直接使用其图和索引。预检仅需导出实际输入及原生来源映射。
- 对已有 609 版，先按正文窗口、逐项依赖和完整请求校验缓存。发现有效重合时，可复用独立窗口上的 Flash 原始抽取和 BGE 向量，把记录投影到正式 305 范围，再用本地代码汇总和重建必要索引。全文、窗口分界、元数据包装、模型、模板、参数或依赖任一不同，该项重新计算。旧 1,200/100 的标称设置不足以确认重合。
- TH 复用已核验的逐窗口三元组和主题抽取，再在 305 篇内整理主题目录、聚合关系并建索引。Vanilla 复用相同窗口向量后重建 305 子索引。GraphRAG-L/G 在相同有效输入时共用图与社区报告，范围改变后重新计算受影响实体摘要、社区和报告。LightRAG-H 与 HyperGraphRAG 可复用逐窗口抽取，基于 305 篇重新聚合相关描述、边或超边。全局产物仅在其真实依赖确证兼容时复用。
- 在线 Answer 缓存仅按完整实际请求和依赖一致复用。复用回执记录原范围、原任务、兼容校验、派生计算次数，以及这轮实际调用数，方便区分已有结果与新增运行成本。

## 2. 各组共享的模型、编码与容量

| 项目     | 固定要求                                                                                                                                                                                                            |
| ------ | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| 构建 LLM | `glm-5.3-flash`，`thinking={"type":"enabled"}`，`reasoning_effort=low`，物理 `max_tokens=65536`。Vanilla 无构图 LLM。各方法原生摘要长度目标保留。                                                                                       |
| 在线 LLM | `gpt-5.6-terra` 兼容通道标识，`reasoning_effort=low`。用于导航、关键词、GraphRAG Global map/reduce 和最终回答等全部在线 LLM 请求。`temperature` 与 `top_p` 都省略，`n=1`、`stream=false`。                                                           |
| 在线上限   | `max_completion_tokens` 按角色执行。主题 4,096，子主题、关键词及 global map 各 8,192，最终 Answer 或 global reduce 65,536。在线请求使用 `max_completion_tokens`。                                                                             |
| 编码器    | `BAAI/bge-m3` 固定提交 `5617a9f61b028005a4858fdac845db406aefb181`，dense、CLS、1,024 维、float32、L2 归一化后 cosine/FlatIP。最大长度 8,192 BGE tokens，查询及文档同权重、无前缀、`trust_remote_code=false`。批大小 16 为参考，可用较小批次并记录。保持权重、精度和截断规则一致。 |
| 证据与输入  | 最终实际交付证据 ≤65,536 代理 token，完整实际 Answer 请求 ≤81,920 代理 token。提示、容器、元数据、结构化说明和原文都纳入相应的计数。供应方真实上下文还必须容纳实际输入及输出。                                                                                                      |
| 并发及失败  | 共享请求并发 ≤8，自动重试 0，judge 关闭。无回执、截断、限流、空答和容量异常分别记账，分母保留。仅按预先约定的恢复规则处置，所有原始失败记录随交付保留。                                                                                                                               |

编码权重和池化配置 SHA256、运行时依赖、服务地址及请求字段见 `baseline_config.json`。认证凭据通过双方另行约定的安全渠道提供。回传实际请求和服务商回执时移除秘钥及认证头，保留模型标识、思考档位、输出字段、使用量和延迟。供应方实报 token 和本地估算分别汇总。

统一代理计数使用 `tiktoken==0.14.0` 的 `o200k_base`，计算 `len(enc.encode(json.dumps(x, ensure_ascii=False, sort_keys=True), disallowed_special=())) + 32`。证据 `x` 为实际注入的证据对象或原生上下文字符串，保留类型及序列化日志。完整请求 `x` 为实际 HTTP JSON body。65,536 是共同上限，实际输入长度依方法而异。压缩及截断记录原件 ID、阶段、原因、前后 token。 [BGE-M3 固定快照](https://huggingface.co/BAAI/bge-m3/tree/5617a9f61b028005a4858fdac845db406aefb181)

## 3. 六个基线的专用参数

| 方法                | 版本、构建与检索                                                                                                                                                                                                                                                |
| ----------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Vanilla RAG Dense | 对 381 个窗口建 BGE 稠密索引，按余弦取前 **8 个唯一窗口**。在线只用最终 Answer。答复用 TH 作者短答模板，内容替换为实际向量检索窗口。                                                                                                                                                                        |
| GraphRAG-L        | 官方 **v2.7.0**。标准 LLM 抽图、Leiden 社区报告与 G 共用一次构建。`max_gleanings=0`、claims 关闭、`max_cluster_size=10`、`use_lcc=true`、seed `0xDEADBEEF`。Local `top_k_entities=10`、`top_k_relationships=10`、`text_unit_prop=0.5`、`community_prop=0.15`，无会话历史。Local 总证据容量对齐共同上限。 |
| GraphRAG-G        | 与 L 复用同一图和社区报告。固定 `community_level=2`、关闭 dynamic selection，`shuffle_data=true`、`random_state=86`，禁用 general knowledge。保留社区报告 map→reduce，map 原生报告批约束 12,000，reduce 证据按共同上限。统计全部 map 调用及成本。层级不可用时在首发前说明并统一记录实际选择。                                         |
| LightRAG-H        | 官方提交 `453dce83d6d0354a06e46c8d4029a0895c4e054b`，`mode=hybrid`。`top_k=40`、`chunk_top_k=20`、实体限额 6,000、关系限额 8,000、余弦阈值 0.2，gleaning 0、reranker 关闭。Terra 提取高低层关键词。总量受共同证据和实际完整请求上限约束。                                                                      |
| HyperGraphRAG     | 官方提交 `d587cdf8c3fe2be7719557f845324cb3a321f5e2`，保留实体、超边、多元事实及来源回取，`mode=hybrid`、`top_k=60`、余弦阈值 0.2、gleaning 0、实体摘要目标 500。原文、全局、局部各 4,000 的原生类别配额保留。核对真实模型回调和多元事实索引。论文各路阈值与本快照真实可用参数分别记录。                                                               |
| TH-RAG            | 官方提交 `6543fc2a8f5aadecd3032352d7d31dcd5791ec73`。保留作者主题→子主题→边/来源句→chunk 扩展，实际调用 **K1=30、K2=5**，主题范围 5–10，每主题子主题范围 10–25，保留作者原生短答提示与上下文排版。保留原生边和句子，逐条关联 `window_id` 及文章。适配默认输出 clamp 到 65,536，维持短答指令。                                                     |

在每个框架里保存真正生效的模型回调、索引、K 值、提示文件哈希及容量适配。GraphRAG 的类别配额、LCC 导致的来源覆盖变化、HyperGraphRAG 的超边来源回取和 TH 的边/来源句缺失各自列出。各方法使用本表的原生检索分工和短答适配，额外改写、rerank 或外部知识使用需要另列实验。 [GraphRAG v2.7.0](https://github.com/microsoft/graphrag/tree/v2.7.0) · [LightRAG 官方仓库](https://github.com/HKUDS/LightRAG) · [HyperGraphRAG 官方仓库](https://github.com/LHRLAB/HyperGraphRAG) · [TH-RAG 论文](https://aclanthology.org/2026.acl-long.1740/)

## 4. 评分和交付物

详细接收规则见 `scoring_rules_zh.txt`。答案 EM、token P/R/F1 和 Contains-Gold 固定除以 583。原输出与提取结果独立保存，解析或运行失败留在分母。检索报告 Native 和 Delivered 两类排序、文档 P/R/nDCG/AllDoc@5/10/20、全部交付文档 P/R/F1、字面参考句召回和全部参考句齐全率。字面命中核对**实际送入、同源且连续的原文**。分别列 583 题全覆盖口径和日志可核验子集的分数，清楚标注有效分母。缺少独立语义标签的时间或完整证据链指标填 `NA`。

每个基线回传以下内容。

- 实际 `resolved_config`、代码提交与补丁、依赖锁及提示模板哈希，以及构图、索引和 QA 阶段的范围回执。
- 583 行逐题 JSONL，含原题号、内容、状态、最终答案、原请求／回执引用、原生候选、交付顺序、引用到文章的映射、代理 token、实报 usage 和延迟。
- 原始分数、复评指标、逐题评分、原生与交付证据日志。派生摘要与原文各自标注。缺失证据来源、缓存复用、截断及预算裁剪附计数和原因。
- 分阶段真实发送次数及峰值并发、P50/P95、构图耗时、模型 token、缓存与费用。未知费用和未知用量保留状态。

交接包包含本说明、`baseline_config.json`、`scope_manifest.json`、`scope_guard.py` 和 `scoring_rules_zh.txt`。只需这五个文件和上文指定的公开数据、软件、权重与双方约定的账户环境。请以本包替代此前的范围和分块说明。
