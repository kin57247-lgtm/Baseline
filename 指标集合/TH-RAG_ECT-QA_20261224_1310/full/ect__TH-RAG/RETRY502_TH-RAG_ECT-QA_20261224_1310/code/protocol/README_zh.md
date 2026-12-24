# 三数据集基线补实验交接

2026-12-21 · v1 · 请先运行 `python -B verify.py`。在 Python 3.10 以上环境用标准库即可验包。实验环境由各方法独立锁定。运行清单见 [tasks.csv](tasks.csv)，完整模型、接口、仓库提交及参数见 [config.json](config.json)。

## 一、交付范围

只执行清单中的 10 组，共 5,760 份题级结果。这个数是方法与问题的组合数，构图、导航、时间解析、回答可能分别调用模型。每组独立构图和检索，完整跑一遍。每组完成即可交付。无需自行调用评委、短答提取模型或重跑已有方法。

| 方法 | Temporal583 | ComplexTR329 | ECT-QA Local base | 待补题数 |
|---|---|---|---|---:|
| NuggetIndex | 补 583 | 补 329 | 补 656 | 1,568 |
| TG-RAG 原版 | 补 583 | 补 329 | 已有 | 912 |
| TH-RAG | 已有 | 已有，见下文 | 补 656 | 656 |
| GraphRAG-L | 已有 | 已有 | 补 656 | 656 |
| LightRAG-H | 已有 | 已有 | 补 656 | 656 |
| HyperGraphRAG | 已有 | 已有 | 补 656 | 656 |
| DyG-RAG | 已有 | 已有 | 补 656 | 656 |
| Vanilla、STO-RAG | 已有 | 已有 | 已有 | 0 |

**方法名请按表格记录。** 新增 NuggetIndex，取消旧清单中 Arvin0313 的 T-GRAG。保留 hanjiale 的 TG-RAG 原版。TG-RAG 的 compat12 只保留已有 ECT-QA 辅助结果，不列入本次运行队列。旧包中的任务矩阵已经失效。

历史 TH-RAG 的 ComplexTR 有三条网络失败，ID 后缀为 `147`、`155`、`234`，均为原始 query_id 的后缀。若手中已有相同请求的原回执、检索和上下文日志，请原样附回并提供对应请求哈希。无需另发请求，不能填入其他运行的结果。

## 二、输入与隔离

| 输入目录 | 文档 | 固定窗口 | 问题 | 时间信息 |
|---|---:|---:|---:|---|
| data/temporal305 | 305 | 381 | 583 | metadata.published_at 是新闻发布时间 |
| data/complextr112 | 112 | 160 | 329 | 无统一发布时间，保留未知 |
| data/ect384 | 384 | 697 | 656 | 股票代码、财务年季、URL 日期分别保留 |

每个目录只含 documents.jsonl、windows.jsonl 和 queries.jsonl。使用 UTF-8，所有 ID 作为字符串原样保留。窗口的 start、end 是原文 Unicode 字符下标，左闭右开。逐条满足 `document.text[start:end] == window.text`。ECT 使用 Local base 的 cleaned_content，ID 为 `ectqa:local:base:0` 至 `ectqa:local:base:655`。不并入 new、global 或原始网页。每题在该数据集全库检索，不能提前按题分发参考文档。

- 原文用于文档存储，固定窗口用于方法的文本单元入口，不重复切块。允许从窗口生成原生事件、关系、社区、超边或原子记录，必须保留到原窗口的关联。若库内部必须再分段，保留父窗口、精确偏移及原因，标为适配差异。ECT 的 697 窗口沿用共同输入，已有 TG-RAG ECT 历史运行使用自己的 1,462 个窗口，不能混成同一分块版本。
- 只读取交接包语料与问题。构图不读题，问答不读参考答案、证据标签、题型、跳数、历史输出或其他方法的图。禁止外网补事实。标题与 metadata 可用于记录来源和原生方法需要的时间处理，不能把发布日期直接赋给所有事件。
- 每个方法固定代码版本、依赖环境和改动补丁，保留原生提示、示例、输出风格、检索及排序逻辑。适配器只处理数据、模型接口、长度、标识和留痕。未知或拒答原样保留。无法恢复原生行为时记录阻塞原因及受影响的任务，其余组继续。

## 三、共同运行配置

以 config.json 的 common 为准。将**实际发出**的参数、模型标识和生效的检索配置写入每组的 run.json。不要只回传 YAML。

| 环节 | 固定配置 |
|---|---|
| 离线抽取、构图及离线摘要 | glm-5.3-flash，reasoning_effort=low，thinking.type=enabled，max_tokens=65536，n=1，非流式，gleaning=0 |
| 在线分解、导航、时间归一、关键词及最终回答 | gpt-5.6-terra，reasoning_effort=low，n=1，非流式，使用 max_completion_tokens。省略 temperature、top_p、thinking、max_tokens |
| 在线输出上限 | 规划或独立时间解析 32768，主题导航 4096，子主题与关键词 8192，最终回答 65536。保留各方法原生提示里的短答或摘要要求 |
| 稠密向量 | BAAI/bge-m3，锁定 config 中 revision，1024 维 dense-only，CLS，float32，L2 归一化，余弦相似度，最大 8192 BGE tokens，无查询前缀，禁止静默截断。参考 batch=16，可按显存下调并记录 |
| 证据与请求 | 实际证据对象上限 65536，完整回答请求体上限 81920。方法内部更小配额照旧。tiktoken 0.14.0，o200k_base |
| 传输 | 每账户合计最多 8 并发，SDK 和应用自动重试均为 0。不得自动切换模型或密钥。关闭 judge、网页检索及额外重排序，保留 DyG 自带 CE |

预算计数为 `len(enc.encode(json.dumps(x, ensure_ascii=False, sort_keys=True), disallowed_special=())) + 32`。证据中的标题、表格、引用与结构也计入。另存供应商实报用量。接口标识以配置为准，Terra 为兼容通道。密钥通过运行环境单独提供，任何回传文件都不得包含密钥、Authorization、Cookie 或 .env。

按既有费用授权执行。有效拒答或 UNKNOWN 不能重问。供应商明确拒绝构建请求时，按既有授权保留原回执、原提示，用 Terra 单独补一次并标混合构图。无回执、限流、传输错误分开记录，逐笔对账后按授权处理。每次尝试独立入账。中断后按完整请求哈希恢复，不能覆盖旧账本或重复成功请求。

## 四、方法设置

所有仓库地址和完整 commit 都在 config.json 的 methods 中。以下参数需要在运行时核对。既有设置来自前两套数据的复现配置。提交改动差异，并分开记录上游默认、共同对齐值与实际值。

| 方法 | 执行配置 |
|---|---|
| TH-RAG | Tiabet/TH-RAG，K1=30、K2=5，主题 5–10，每主题子主题 10–25，保留主题到子主题、句边和窗口的检索路径，使用作者 short-answer 入口 |
| GraphRAG-L | microsoft/graphrag 2.7.0，standard 构图、Leiden、社区报告、local 查询。实体和关系各 top 10，text_unit_prop=0.5，community_prop=0.15，max_context_tokens=65536，claims 关闭，max_cluster_size=10，use_lcc=true，seed=3735928559，Multiple Paragraphs |
| LightRAG-H | HKUDS/LightRAG，hybrid，top_k=40、chunk_top_k=20，实体 6000、关系 8000、总量 60000，cosine=0.2，rerank 关闭，Multiple Paragraphs |
| HyperGraphRAG | LHRLAB/HyperGraphRAG，hybrid，top_k=60，保留实体、超边和来源回取。文本、全局、局部各 4000，cosine=0.2，摘要目标 500，Multiple Paragraphs |
| DyG-RAG | RingBDStack/DyG-RAG，dynamic，top_k=20、et_top_k=20、topk1=500，深度 2、walk_nodes=5、walk_n=3、max_links=6，原生 CE 开启、BM25 重排关闭，保留固定 NER、CE 版本、时间权重和 Time-CoT，文本预算 65536，保存整段回答 |
| TG-RAG 原版 | hanjiale/Temporal-GraphRAG，local，top_k=50，relations 种子，sub_graph=true、mix_relation=false，原文 4000、局部 6000、社区 2000。保留官方实体类型、时间归一与社区摘要，关闭增强、季节及增量分支。显式传入实际 QueryParam，禁止 groundtruth 模式及 compat12 的修改 |
### NuggetIndex 的三数据集适配

参考 [SIGIR 2026 论文](https://doi.org/10.1145/3805712.3809687)、[论文实验仓库](https://github.com/searchsim-org/sigir26-nuggetindex)、[作者发布库](https://github.com/searchsim-org/nuggetindex/tree/275208435b8fa52af9528da9b386598f8e608dab) 和 [PyPI 0.3.2](https://pypi.org/project/nuggetindex/0.3.2/)。标为 **NuggetIndex（跨数据集适配）**。下述 k、时间路由和统一回答器是本次适配选择，论文没有给出这三套数据的现成成绩或完整配置。

1. 使用作者库 0.3.2 的 LLMExtractor 与 NuggetStore，构建模型按共同设置。以 chunk_id 作为唯一 source_id，保留 document_id、原文偏移和版本。按文件顺序写入，保存每条原子事实、证据定位、有效区间、时间依据、冲突及生命周期状态。重叠窗口不能被当作文档修订。复用作者的冲突管理、有效期判断和检索逻辑。
2. 使用 `active_contested` 视图，保留争议标记，排除 deprecated，先过滤再按原生 BM25 排名。取前 20 条原子记录，关闭可选稠密融合和额外重排。20 是事实条数。优先核实当前版本的真实接口、运行时配置和返回来源；同名字段不兼容时记录参数映射及 diff。
3. 来源日期分别取新闻 published_at、ECT 从原始 URL 路径解析的 url_date。后者仅作来源日期代理，在备注中注明。公司财年季度单独保留。ComplexTR 没有统一发布日期；有明确日期时用原文，缺失时保留开放未知边界，不填今天、下载日、版本号或题面日期。如果库强制时间戳，使用可审计的未知边界适配并留痕，防止默认写入时间参与比较。
4. 问题时间只读题面。唯一明确的日级时点直接按 UTC 日查询。唯一明确的月、季度、年或显式起止区间，使用对应日历窗与事实区间相交的适配，统一左闭右开。多个独立时点、相对事件、需要先推理的偏移以及没有可靠时点的问题保留未解析状态，只做生命周期过滤，交由回答器结合原始时间字段判断。不得用单个首年、窗口中点或当前时间替代。保留 query_time、原始时间词、粒度、过滤前后数量和每条排除依据。区间与未知分支是适配层，需测试不会触发库的默认 now。
5. 依次将实际命中的原子文本、时间、争议状态、原文支持片段和来源 ID 序列化为 JSON 数组。应用 config.json 中固定的 reader_system 和 reader_user，使用共同在线模型作答。避免回填整篇文档或接入 STO-RAG 的本体、子目标与时间传递。零命中时仍保留空数组与实际回复。无法可靠实现某分支时单列阻塞，不能无声降级为普通段落 RAG。

## 五、请交付哪些文件

每组单独使用 `<task_id>/<run_id>/`，用 UTF-8 编码。先交小文件和校验清单，大文件可分卷附 SHA-256。不要只交汇总表。

| 文件 | 内容 |
|---|---|
| run.json | task_id、run_id、数据与输入清单哈希、上游提交、适配代码版本、模型与提示哈希、实参、随机种子、环境、起止时间、成功/拒答/失败数和运行差异 |
| results.jsonl | 每个 query_id 一条，按原问题顺序，含实际原回答、原生答案字段、候选序列、截断后送达证据及原始来源。见 [return_example.json](return_example.json) 的虚构样例 |
| ledger/ | 构图和在线各阶段的脱敏请求体、原始回执、请求哈希与 ID、使用量、耗时、状态码和错误记录。一次尝试一条，保留中断、失败、补发和缓存依赖 |
| provenance/ | 构图产物或可复建的完整记录。保留实体、边、社区、事件、原子事实到窗口的映射，候选得分、排序、过滤、截断、时间对齐和逐步检索轨迹。派生摘要须保留实际依赖的来源 |
| code/、checksums.sha256 | 入口脚本、锁定依赖、补丁、原生提示及参数导出、重现命令、逐文件校验和。附构图与在线分阶段成本统计 |

### results.jsonl 字段

- `task_id, query_id, question` 原样回传。status 只取 OK、ABSTAIN、FAILED、NO_RECEIPT。raw_response 为完整可见回复，answer 为方法原生最终答案字段。无独立字段时两者相同。保留拒答原话、解释、否定、时间、单位、限定和所有列举项。answer_items 只存方法本来返回的答案数组，否则用 null。不要按逗号硬拆，不根据参考答案摘取片段。
- 失败或无回执仍有一行，answer 为空字符串，error 给出原因。无模型回复时 raw_response 也为空。ledger_ref 指向脱敏记录。usage 和 latency_ms 按实记载，缺失用 null。答案与检索是否成功分别记录。
- `ranked` 为检索最终排序后、上下文预算裁剪前的有序单元，保留全部可用名次、原始分数及多路归并依据。`delivered` 为最终进入回答请求的实际单元，按出现顺序保留。两者即使相同也分别保存。若无可验证排序，ranked 置空并附原因，不能把提示顺序充当相关性得分。
- `answer_context` 为实际发给回答器的证据文本，保留标题、表格、分隔符和截断后的内容。分散多段时按消息顺序以单个换行拼合并附消息位置映射。context_sha256 对该字符串的 UTF-8 字节计算。delivered 每条 text 等于该上下文的 [context_start, context_end) 切片。无证据时给 no_delivery_reason。
- 两种列表的 rank 均从 1 连续编号。保留 unit_id、kind、score 和 sources 数组。每个来源提供 document_id、chunk_id、原文 [start,end) 与 UTF-8 切片 source_sha256。图事实或摘要不可与原文逐字对应时，指向真实支持窗口或更精确片段，可有多个来源。无法恢复时 sources=[]，附 unmapped_reason。不能以整个索引、全部社区成员或猜测的同名文档代替来源。
- 所有正文哈希使用 SHA-256 十六进制小写，统一在原始字符串上计算，不清洗空格、大小写或换行。原本有引文列表、拒答标记、模型自报置信度、实体对齐或原生指标文件时一并交付，派生文件单独存档。

## 六、评分由汇总方统一完成

本包不含 Gold。协助者只需保留可复算材料。主表暂按下面三列汇总，既有原生指标和后续附录指标均可保留。评审和盲提取需要单独的模型调用，交接包未授权这两类调用。

| 指标 | 计算及保留依据 |
|---|---|
| QA Accuracy | 对问题、原回答及参考进行匿名语义评审，完整、正确、无实质矛盾记 1。包括 ECT 的 160 道不可回答题，明确合理拒答计对。请求失败不能视作拒答 |
| Token F1 | 统一盲提时只给问题与原回答，按原文顺序验证所选片段。按规范化词元多重集合计算 2×重合数/(预测长度+参考长度)。ComplexTR 的 70 道多答案题保留全部必答项。Temporal 单一是非题沿用统一判词规则 |
| Doc F1 | 每题从 delivered 的来源映射得到去重文档集合 R，与标注集合 D 比较，计算 2×交集大小/(两集合大小之和)。ComplexTR 衡量原始来源恢复。缺映射单独标记并报告覆盖率，真实空检索与未知来源不能混淆 |

逐题计算后宏平均乘 100。Temporal 三列各 583 题，ComplexTR 各 329 题。ECT 的语义判分为 656 题，两个 F1 均限 496 道可回答且有证据标注的题。缺回执保留在题单，正式答题分母不删题。证据不可核验时列明有效分母和缺失原因。原回答版与统一盲提版分别保存。

| 可派生指标 | 需要留存的材料 |
|---|---|
| EM、包含式 Acc、Token Precision/Recall/F1、ROUGE-L | 原回答、最终字段、提取片段及规范化版本。包含式 Acc 与语义正确率分列 |
| ComplexTR Set Accuracy、Answer-level P/R/F1 | 预测答案项边界和完整参考项。集合完全一致计 1；答案项 F1 按完整项交集计算。没有答案项时需另外统一解析，无法从汇总 Token F1 反推 |
| DyG 原生 Acc/Recall/F1 | 完整原回答、原始多答案列表和固定评测脚本。单答案按词元，多答案按完整项覆盖计算 Recall，额外错误项不直接扣分。对盲提短答的复评另列 |
| Doc P/R、AllDoc、Hit、MRR、Recall@k、nDCG@k | 保留候选排序和交付顺序两套记录，文档按首次出现去重，建议 k=1/5/10/20。深度不足标明实际深度。并列、多路和无排序结果注明处理方式 |
| ECT 拒答、错误、证据覆盖、分组与成本 | 拒答原文、引文和原始支持片段、证据偏移、完整账本。可按问题类型、跳数、可回答性、建图与在线阶段汇总。官方评委判分需另行执行 |

## 七、交付自检

在解压目录中运行

```text
python -B verify.py
python -B verify.py ect__DyG-RAG path/to/results.jsonl
```

第二条命令将任务名及文件路径替换为本组实际值。脚本校验包内文件、题目与来源的对应关系、结果完整性、窗口偏移、送达片段和哈希。它无法证明检索逻辑、模型调用和归因本身真实，仍需附原始请求及账本。回传前抽查多来源、零召回、拒答、边界时间和预算截断各类已有实例，不额外发问答请求。

