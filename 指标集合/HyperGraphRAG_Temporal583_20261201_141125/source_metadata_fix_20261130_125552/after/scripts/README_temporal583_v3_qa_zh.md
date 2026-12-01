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

2026-11-30起，V3入口把实际选中的原文行对应的公共元数据一起交给Answer：
published_at（保留原时区）、媒体source、标题title、URL、document_id、chunk_id/window_id、
corpus_index、原文坐标及原文SHA256。附加JSON记录用source_row对应原生Sources表行号，
只覆盖已经选中的原文，不增加检索文档。明确区分报道发布时间与事件时间。
实体/关系/原文表保留原有文本和排序，元数据不写回共享图，也不计作字面参考事实。
预检对381窗口公共字段逐项验证；冻结阶段重建元数据并核对实际HTTP请求。
元数据段计入65536证据代理token和81920完整请求代理token上限，超限按原规则保留状态。

输入只读datasets/temporal583/v3/questions_583.jsonl与固定图索引；在线和冻结阶段禁止Gold/原始带答案题库。
答案合同是final_answer/explanation分开的JSON。只对final_answer计主分，不从解释搜索标签。
解析规则复用TH的reassessment_rules_temporal583_v3.json，评分引用最新要求/scoring_rules_zh.txt。
答案五项指标固定583分母，失败贡献0；主字面事实指标逐字匹配，
空白规范化另列补充指标。文档检索@5/10/20、全交付集合指标、可核验子集和583题覆盖率均报告。
Native文档顺序、独立未标注语义/时间指标按NA并保留理由；历史构图费用和本轮在线费用分列。
评分后自动生成source_coverage_report.md/json及source_coverage_per_question.csv，
区分未命中/部分命中/全部命中参考报道，并逐题列缺失报道的标题、媒体、发布时间和URL。
Gold参考文档只在冻结并评分后参与诊断，不参与在线选择或补检索。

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
        source_coverage_report.md
        source_coverage_report.json
        source_coverage_per_question.csv
        source_coverage_manifest.json
      results/HyperGraphRAG_Temporal583_GoldDocUnion305_V3_QA_时间_jobID_*

日志、对外结果副本包含方法、数据集、时间及作业号。results下output_files.tsv保留来源路径与SHA256。
每题结束后写入检查点；中断后可用同一脚本加--resume 原运行绝对路径继续未处理位置。
已失败/未知位置不重新派发，已完成运行不重跑。代码/图/配置改变需另起运行目录。

    sbatch /data/user/hd53286/jx/HyperGraphRAG/scripts/run_hypergraphrag_temporal583_v3_qa.sbatch \
      --resume /原V3问答运行目录绝对路径

旧run_hypergraphrag_temporal583_full.sbatch仍对应609篇历史实验，V3使用本页专用入口。

2026-11-30元数据适配后的代码应新建运行，不续接390806或其他旧代码运行。
需确认新成绩时仍使用上面的sbatch命令重新跑583题；旧答案的弃答率不会因代码修改而改变。

仅对已有已评分运行生成独立覆盖诊断（不调用API、不改旧运行）：

    /data/user/hd53286/jx/envs/hypergraphrag-gpu/bin/python \
      /data/user/hd53286/jx/HyperGraphRAG/scripts/audit_hypergraphrag_temporal583_source_coverage.py \
      --run-dir /已有V3问答运行绝对路径 \
      --out-dir /单独的覆盖诊断输出目录
