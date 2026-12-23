基线补实验交接（2026-12-07）

你负责本包两部分实验，不需要取得论文、自研图、自研方法代码或任何自研结果。
一、MultiHop-RAG temporal子集：补DyG-RAG、TG-RAG、T-GRAG三组，305篇完整文章、381固定窗口、583题。
二、ComplexTR：跑TH-RAG、GraphRAG-L、LightRAG-H、HyperGraphRAG、DyG-RAG、TG-RAG、T-GRAG七组，112篇完整原文、160固定窗口、329题。不跑Vanilla Dense或GraphRAG-G。
共10个“方法×数据集”位置；只复用完全兼容的同方法已有产物，不把其他方法的图当输入。

执行顺序：python verify_handoff.py → 阅读配置核查与整改.txt → 阅读methods_native_requirements_zh.txt和baseline_config.json → 对每个官方入口做不收费的接收/来源/配置预检 → 冻结真实生效配置和提示 → 构建、检索、回答 → 冻结预测 → 打开evaluation进行离线评分 → 交回全部记录。
T-GRAG公开代码存在已核实缺口，必须先解决其完整时序入口再付费构建；不得用其他方法或naive回退冒充。TG-RAG须核实YAML参数确实传到QueryParam。

所有阶段保留原方法的提示模板、示例和Time-CoT；不移植TH回答提示，不强制额外JSON或统一短答指令。统一的是数据、模型/思考档、分块、共同容量和离线评分。
BUILD为glm-5.3-flash/low；全部在线检索LLM和Answer为gpt-5.6-terra/low；BGE-M3固定版本见JSON。两模型入口不同，不能混用字段或用构建模型回答。
共用账号总并发上限8，非每个方法各8。调用额度与账号由委托方另行提供，本包无密钥，不授权任意消费或静默切换计费入口。

数据直接使用data下的JSONL。所有Gold、参考文档关系只在evaluation中，不能给构建/检索进程读取。
Temporal305是全部583题参考文档的全局并集，属受限语料设置，不是609篇全库；不得再逐题按参考文档缩库。
ComplexTR是DyG发布版112篇/329题，不是完整版或其他版本；所有题都检索相同112篇，不得读原始fact_context、Gold日期或逐题context来路由。
原始70道多答案题在DyG发布版中均只保留第一个Gold。历史主分照此标量答案保持，另用evaluation中的完整参考答案报告ANY/ALL/覆盖比例；不能把历史标量命中率说成完整多答案正确率。

目录说明：baseline_config.json=逐方法参数；methods_native_requirements_zh.txt=原生入口及适配要求；metrics_protocol_zh.txt=全部指标与解析规则；score_answers.py=统一答案指标及ComplexTR历史原生指标，后者需pandas；native_dyg_evaluate.py=固定官方计分源码；return_template.json=交回内容；provenance=范围和官方源码核查；manifest.json=本包校验和。
新配置若与旧实验不同，保留旧结果，标注新协议；不得覆盖旧分数或逐题择优拼答案。
