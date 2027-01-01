# TimeQA-Hard 基线复现实验交接

**新问答实验统一使用 `gpt-6.1-terra`（low）。** 本批 8 组方法的在线分解、导航、关键词提取、时间解析和最终回答均使用该模型。离线构图仍按原配置使用 `glm-5.3-flash`。历史结果单独保留，禁止跨模型拼接。

2026-12-29 · DyG-RAG 发布版 · timeqa-hard-dyg-20261229-v1

请在固定全库上各跑一次 [tasks.csv](tasks.csv) 中分配给你的方法。建议先交 DyG-RAG、Vanilla 和 NuggetIndex，再逐组交其他方法。全表共 8 组，每组 2,613 个问题位置，共 20,904 条题级记录。只有已认领、费用已获准的组才发请求。**本包不授予 API 额度。** STO-RAG、语义评审和盲提由主实验方负责。此包提供输入、配置与验收工具，方法代码按 [config.json](config.json) 所列上游提交及已验证的适配器准备。

## 1　先验包，再分阶段运行

在解压后的本目录使用 Python 3.10 或以上版本，验包仅需标准库。

```text
python -B verify.py
```

应看到 `timeqa3159 3159 3324 2613` 和 `INPUT OK 8 tasks`。校验失败先停，避免对错版数据计费。先离线检查生效配置、证据偏移和请求大小，再构图、封存索引、全库检索并回答。按阶段记账，完成一组即可回传。多方分工时按 task_id 去重，避免重复开跑。

| 唯一输入，位于 data/timeqa3159/ | 规模 | 使用规则 |
|---|---:|---|
| documents.jsonl | 3,159 篇 | 原始 context 和 title。document_id 为 timeqa: 加原 doc_id。以正文为定位基准，标题单独保留 |
| windows.jsonl | 3,324 窗 | 共用固定文本单元，沿用 3,000 词元上限、300 重叠配置。chunk_id 如 T0000.0。按原文 Unicode 字符下标取 [start,end)，禁止按字节或 UTF-16 偏移切片 |
| queries.jsonl | 2,613 题 | 仅 query_id 和 question。query_id 为 timeqa:dyg:query: 加 DyG 原始整数 ID。按文件顺序回传，保留编号跳号 |

**两对同文题必须各留两行。** 原 ID 934 / 935 和 3075 / 3076 题面分别相同。ID 范围为 0 至 3077，只有 2,611 种不同文本。禁止按题面去重、直接用行号替换原 ID、按编号猜测来源、跨题复用回答。可以缓存确定性的同文向量。不要自行下载另一个 test、Easy、合并版或再删题。原文和窗口分别含 1,602,061 和 1,651,561 个 o200k_base 词元，包含重叠的窗口量不能当作计费用量。

构图进程只读文档与窗口。所有题共用同一份本方法索引，在完整 3,159 篇中检索。不能预先限定题目所属原文，不能用参考答案、标准证据、旧输出、其他方法的图或 STO-RAG 事实、题型、跳数、外网知识来构图或作答。保持正文原样，包括断句、拼接和特殊字符。避免方法框架再次自动切块。若原生接口有硬长度限制，记录具体限制、子段与父窗口精确映射及受影响数量，作为实现差异提交。

**时间边界。** 本版无统一发布日期。来源时间缺失时保留未知，禁止填入今天、下载日、题面日期或正文首年。索引写入时间与事实时间分离。保留原始时间表达、粒度、开放边界、未消歧结果和原生时间解析轨迹。对没有时间模块的方法不额外添加时间推理。

## 2　哪些统一，哪些保留

以 config.json 的 common 与 methods 为准。每组同时回传上游版本、适配 diff 和实际生效值。参数冲突先核对，禁止用上游默认静默覆盖共同设置。

| 环节 | 共同约定 |
|---|---|
| 离线抽取、关系构建、社区报告等 | glm-5.3-flash，low，thinking.type=enabled，temperature=0，n=1，stream=false，max_tokens=65536，gleaning=0。保留原生摘要长度目标。Vanilla 无构图 LLM |
| 在线分解、导航、时间解析、回答 | gpt-6.1-terra 兼容通道，low，n=1，stream=false。用 max_completion_tokens，省略 temperature、top_p、thinking、max_tokens。独立规划或时间解析 32768，主题 4096，子主题、关键词或全局 map 8192，最终回答 65536 |
| 向量 | 用到稠密检索时使用 BAAI/bge-m3，revision 5617a9f61b028005a4858fdac845db406aefb181，CLS、1024 维、float32、L2、cosine、无前缀，最大 8192 BGE tokens，禁静默截断。通常 batch 16，可按显存调低并留痕。纯 BM25 不加向量 |
| 预算 | 实际送达证据 ≤65536，完整回答请求 ≤81920。使用 tiktoken 0.14.0 的 o200k_base。方法内更低的原生配额继续生效，保留裁剪前后对象和顺序 |
| 调用 | 每账户所有进程合计并发 ≤8。SDK 和应用自动重试均为 0，不自动切模型。关闭外网检索、额外重排和在线评委，保留 DyG 自带交叉编码器 |

代理词元按 `len(enc.encode(json.dumps(x, ensure_ascii=False, sort_keys=True), disallowed_special=())) + 32` 计，x 分别取实际证据对象和完整请求体，包含标题、表格和引用。另记供应商实际用量。共同配置对齐模型与资源上限，不强求不同方法返回等量文本。TimeQA 已有 STO 构图采用多窗打包，常用输出上限 32768，曾有试抽和截断补发差异。基线沿用前三集的 65536 构图上限，成本报告单列实际调用差异。

## 3　每个方法只保留自己的原生流程

保留各自的抽取提示、示例、实体类型、检索排序和回答模板。适配限于数据、接口、预算、标识和留痕。保留原生短答或多段回答，不统一追加短答指令，不额外套 STO-RAG 的来源复核。参数全集、模型快照和仓库 commit 见 config.json。

| 方法 | 锁定设置及验收重点 |
|---|---|
| DyG-RAG | dynamic，原生事件构图、时间解析、Time-CoT。top_k / et_top_k / topk1 为 20 / 20 / 500，walk_depth / nodes / n 为 2 / 5 / 3，max_links=6。用锁定 NER 和 CE，关闭 BM25 重排。文本预算 65536。独立时间解析按 32768，若沿用联合时间实体关键词接口按 8192，记录实际路径且勿重复解析。保留 short and concise answer 模板和完整回执 |
| Vanilla | 与前三集相同的 LightRAG 官方 naive_query。共享窗口正文直接入向量库，file_path=document_id，chunk_order_index=0，BGE batch 4。QueryParam(mode='naive', only_need_prompt=True) 取原模板再调用共同回答模型。top_k=40，实际 chunk_top_k=20，cosine=0.2，总预算 30000，Multiple Paragraphs。无图、无额外重排。全量向量排序只用于留痕 |
| NuggetIndex | 跨数据集适配版，0.3.2，原生 LLMExtractor、NuggetStore。active_contested，生命周期与时间过滤后 FTS5 OR、BM25 前 20 条事实，关闭稠密融合。具体规则见下 |
| TH-RAG | K1=30，K2=5，主题 5–10，每主题子主题 10–25，保留主题、子主题、句边到窗口的路径，作者 short-answer 入口 |
| GraphRAG-L | 2.7.0，standard 构图、Leiden 和社区报告、local 查询。实体和关系各 10，文本与社区占比 0.5 / 0.15，max_context_tokens=65536，claims 关，cluster 上限 10，LCC 开，seed=3735928559，Multiple Paragraphs |
| LightRAG-H | hybrid，top_k=40，chunk_top_k=20，实体 6000、关系 8000、总量 60000，cosine=0.2，rerank 关，Multiple Paragraphs |
| HyperGraphRAG | hybrid，top_k=60，文本、全局和局部各 4000，cosine=0.2，摘要目标 500，保留实体和超边回溯，Multiple Paragraphs |
| TG-RAG | hanjiale/Temporal-GraphRAG 上游原版，local、top_k=50、relations 种子、sub_graph 开、mix_relation 关，原文 / 局部 / 社区为 4000 / 6000 / 2000。保留官方实体类型、社区摘要及 Multiple Paragraphs。禁 groundtruth、增强、季节和增量分支。逐题核验 QueryParam。此任务不跑 compat4、compat12 或 T-GRAG |

**NuggetIndex 适配细节。** 按窗口顺序写入，source_id 使用 chunk_id。保留原子文本、支持片段、有效期、冲突标记和生命周期。重叠窗口不代表修订。唯一明确日用 UTC 日查询，唯一月、季度、年或明确起止区间用左闭右开日历窗与事实区间求交。多时点、相对事件、需推理的偏移或时间未知时仅作生命周期过滤，阻止默认 now 生效。记录过滤前后数量与排除理由。将实际命中的原子文本、时间、争议状态、支持片段和来源 ID 按序放入 JSON 数组，使用 config.json 中的 reader_system 和 reader_user。零命中传空数组，不补整文。

## 4　失败、续跑与低流量交付

- 有效拒答、证据不足和 UNKNOWN 原样保留。供应商拒绝构图请求、限流、无回执、解析失败分别入账。只在明确授权并核账后手动补发，明确拒绝的构图窗口可按授权用 Terra 原提示补一次，单列混合构图。禁止自动回退或重发成功请求。
- 每次尝试保留唯一 ID、原始请求哈希和关联前次 ID。恢复需核对数据、方法、提示、模型、参数、题号、上下文和请求哈希。不同方法独立索引，禁止跨版本拼接分数。不得回传密钥、Authorization、Cookie、环境密钥文件或访问令牌。
- 按 `<task_id>/<run_id>/` 交付。先传 run.json、压缩的 results.jsonl、用量小表和校验清单。大账本、图与来源按哈希去重分卷或单独归档，附恢复路径和 SHA-256。不要重复上传语料、权重、相同回执或虚拟环境。

| 文件 | 具体内容 |
|---|---|
| run.json | task_id、run_id、输入 manifest 哈希、代码提交和适配版本、配置实参、提示哈希、环境、随机种子、时间、索引 ID、运行差异、成功及异常计数 |
| results.jsonl | 每组按原序 2613 行，UTF-8，字段见 [return_example.json](return_example.json) 虚构样例。失败、拒答、零召回也各占一行 |
| ledger/ 与 usage.csv | 构图和在线阶段分开。逐次脱敏请求、响应、模型、HTTP 状态、耗时、输入输出词元、错误、缓存及补发关系。缺失用量记 null，缓存不重复计费，推理词元不重复相加 |
| provenance/、code/、checksums.sha256 | 图或可复建记录、各级索引到原文的真实依赖、排序、过滤、时间解析、截断、送答轨迹，代码差异、依赖锁、执行命令及文件哈希 |

### 逐题字段

1. task_id、query_id、question 原样返回。status 仅用 OK、ABSTAIN、FAILED、NO_RECEIPT。raw_response 为完整可见回复，answer 为原生最终字段，无独立字段时与 raw_response 相同。answer_items 仅留原生数组，否则 null。禁止按逗号拆项、删除说明或人工择答。有效拒答保留原话。失败时 answer 为空串，error 说明原因，无回复时 raw_response 为空。ledger_ref 指向脱敏记录。
2. ranked 为预算裁剪前的实际排序，delivered 为裁剪后送答顺序，各自从 1 连续编号，保留 unit_id、kind、score、sources。无排序或无送答分别填空数组并给 no_ranking_reason 或 no_delivery_reason。不得把提示顺序冒充相关性。
3. sources 每项含 document_id、chunk_id、原文 [start,end)、source_sha256。摘要或图对象可指向多个真实支持片段或父窗。无法定位时 sources=[] 并填 unmapped_reason。answer_context 保存实际证据，分段按消息序以换行连接并附映射。delivered 的 text 必须是上下文 [context_start,context_end) 切片。context_sha256 和各切片哈希均按原样 UTF-8 计算 SHA-256。
4. 主实验方统一计算语义 QA Accuracy、Token F1、Token Precision、Token Recall、词边界包含 Acc。保留原答、原生答案项和排序，便于另算 EM、旧包含式 Acc、DyG 口径与原答／盲提对照。TimeQA 在本包不提供文档金标，不按题号生成 Doc F1。协助者无需自行打分或调用评审模型。

### 回传前运行

```text
python -B verify.py timeqa__DyG-RAG path/to/results.jsonl
```

替换为 tasks.csv 对应的 task_id 与实际文件。脚本检查文件完整性、题序、重复和遗漏、来源、偏移、上下文与哈希。FAILED 或 NO_RECEIPT 会提示未收齐，请原样保留并说明。脚本无法证明模型、检索或证据归因正确，仍须交付原始账本。
