# HyperGraphRAG Temporal583 V3 全量问答及评分

提交命令：

    sbatch /data/user/hd53286/jx/HyperGraphRAG/scripts/run_hypergraphrag_temporal583_v3_qa.sbatch

固定图版本：output/HyperGraphRAG_Temporal583_GoldDocUnion305_V3_Graph/versions/HyperGraphRAG_Temporal583_GoldDocUnion305_V3_GPTMerge_20261129_172955_job390745。
不跟随current指针；每次提交产生一轮独立583题结果，不导入其他问答运行的缓存。
图由380个Flash窗口和chunk-00247的单个GPT例外组成，报告保留这一构成。

阶段：落盘索引重新导出381窗口并验收 → 原生hybrid关键词检索及回答 → 答案解析/代码/回执冻结
→ 禁网读取Gold并评分 → 最终完整报告及索引哈希后验核对。QA不构图。

关键词与Answer均采用api.env约定的gpt-5.6-terra、reasoning low；关键词max_completion_tokens8192，
Answer65536，n1、非流式，temperature/top_p省略。HTTP并发1、自动重试0、judge关闭。
429后下一请求至少等待60秒，401/403停止后续请求。失败位置保留在583分母，不自动重试。
GPU BGE固定dense/CLS/FP32/L2/cosine，batch4。原生hybrid、top_k60、cosine阈值0.2，
原文/全局/局部各4000配额，保留实体/超边来源回取，不加rerank。

输入只读datasets/temporal583/v3/questions_583.jsonl与固定图索引；在线和冻结阶段禁止Gold/原始带答案题库。
答案合同是final_answer/explanation分开的JSON。只对final_answer计主分，不从解释搜索标签。
解析规则复用TH的reassessment_rules_temporal583_v3.json，评分引用最新要求/scoring_rules_zh.txt。
答案五项指标固定583分母，失败贡献0；主字面事实指标逐字匹配，
空白规范化另列补充指标。文档检索@5/10/20、全交付集合指标、可核验子集和583题覆盖率均报告。
Native文档顺序、独立未标注语义/时间指标按NA并保留理由；历史构图费用和本轮在线费用分列。

输出目录：

    output/HyperGraphRAG_Temporal583_GoldDocUnion305_V3_QA_YYYYMMDD_HHMMSS_jobID/
      logs/HyperGraphRAG_Temporal583_GoldDocUnion305_V3_QA_时间_jobID.out / .err
      experiment_status.json
      experiment_plan.json
      resolved_config.json
      qa_source_windows.jsonl
      scope_qa_receipt.json
      questions/<官方原题号>.json
      runtime/llm/requests/
      generated/temporal583_answers_short.json
      evaluated/reassessment_temporal583_v3/
        predictions_frozen.jsonl
        scores_583.json
        per_question_scores.csv
        retrieval_delivery_metrics.json
        protocol_report.md
        protocol_report.json
        protocol_metrics.csv
      results/HyperGraphRAG_Temporal583_GoldDocUnion305_V3_QA_时间_jobID_*

日志、对外结果副本包含方法、数据集、时间及作业号。results下output_files.tsv保留来源路径与SHA256。
每题结束后写入检查点；中断后可用同一脚本加--resume 原运行绝对路径继续未处理位置。
已失败/未知位置不重新派发，已完成运行不重跑。代码/图/配置改变需另起运行目录。

    sbatch /data/user/hd53286/jx/HyperGraphRAG/scripts/run_hypergraphrag_temporal583_v3_qa.sbatch \
      --resume /原V3问答运行目录绝对路径

旧run_hypergraphrag_temporal583_full.sbatch仍对应609篇历史实验，V3使用本页专用入口。
