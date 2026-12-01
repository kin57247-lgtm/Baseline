# TH-RAG Temporal583 全量试验指标报告

固定583题；问题与最终答案解析在Gold读取前冻结。数值是原生纯函数评分与可核验日志统计。

缺独立标签的语义证据链、TCA、句级Precision/F1及不可观察费用按协议记NA，原因随指标保存。

指标路径中 answer_scores 为答案指标，retrieval_and_literal_evidence 为检索与字面证据，
capacity_and_efficiency 为容量/请求/缓存/token/时延/费用，additional_protocol_accounting 为补充计数。

| 指标 | 值 | 分母 | 原因/备注 |
| --- | --- | --- | --- |
| protocol | /data/user/hd53286/jx/最新要求/scoring_rules_zh.txt | 583 |  |
| created_at | 2026-11-29T18:45:36.893864+08:00 | 583 |  |
| source_run | /data/user/hd53286/jx/TH-RAG/output/TH-RAG_Temporal583_GoldDocUnion305_v3_QA_20261129_172810_job390726 | 583 |  |
| denominator | 583 | 583 |  |
| native_raw_scores.dataset | temporal583 | 583 |  |
| native_raw_scores.total | 583 | 583 |  |
| native_raw_scores.main_denominator | 583 | 583 |  |
| native_raw_scores.compared | 583 | 583 |  |
| native_raw_scores.missing_or_failed | 0 | 583 |  |
| native_raw_scores.statuses.OK | 583 | 583 |  |
| native_raw_scores.exact_match | 0.03773584905660377 | 583 |  |
| native_raw_scores.f1_score | 0.12244752682284658 | 583 |  |
| native_raw_scores.precision | 0.08566297539324906 | 583 |  |
| native_raw_scores.recall | 0.6157804459691252 | 583 |  |
| native_raw_scores.accuracy | 0.8336192109777015 | 583 |  |
| answer_scores.denominator | 583 | 583 |  |
| answer_scores.primary_metric | exact_match | 583 |  |
| answer_scores.main.exact_match | 0.7032590051457976 | 583 |  |
| answer_scores.main.token_precision | 0.7051457975986278 | 583 |  |
| answer_scores.main.token_recall | 0.7084048027444254 | 583 |  |
| answer_scores.main.token_f1 | 0.7056673077256268 | 583 |  |
| answer_scores.main.contains_gold_accuracy | 0.7066895368782161 | 583 |  |
| answer_scores.raw_scoring_string_fixed_583.exact_match | 0.03773584905660377 | 583 |  |
| answer_scores.raw_scoring_string_fixed_583.token_precision | 0.08566297539324906 | 583 |  |
| answer_scores.raw_scoring_string_fixed_583.token_recall | 0.6157804459691252 | 583 |  |
| answer_scores.raw_scoring_string_fixed_583.token_f1 | 0.12244752682284658 | 583 |  |
| answer_scores.raw_scoring_string_fixed_583.contains_gold_accuracy | 0.8336192109777015 | 583 |  |
| answer_scores.reference_metric_functions.source | /data/user/hd53286/jx/TH-RAG/evaluate/judge_F1.py | 583 |  |
| answer_scores.reference_metric_functions.source_sha256 | 77f67c08a75a675a238c9edf1ff7ccab9b24aea83e1906d01e81aa0fa4ddba04 | 583 |  |
| answer_scores.reference_metric_functions.functions_ast_sha256 | 410419a86381831b27e174ea42e0a305b1fa20f33ff8ee2f62458a16835118f1 | 583 |  |
| answer_scores.reference_metric_functions.loading | Only normalize and compute_metrics AST nodes; no config, client or pipeline import | 583 |  |
| answer_scores.original_statuses.OK | 583 | 583 |  |
| answer_scores.statuses.OK | 504 | 583 |  |
| answer_scores.statuses.UNPARSED | 79 | 583 |  |
| answer_scores.counts.parsed | 504 | 583 |  |
| answer_scores.counts.recovered | 480 | 583 |  |
| answer_scores.counts.original_format_pass | 24 | 583 |  |
| answer_scores.counts.abstention | 14 | 583 |  |
| answer_scores.counts.all_parts_abstained | 14 | 583 |  |
| answer_scores.counts.answer_provider_error_or_unknown | 0 | 583 |  |
| answer_scores.counts.answer_timeouts | 0 | 583 |  |
| answer_scores.counts.original_completed_answers | 583 | 583 |  |
| answer_scores.counts.unparsed | 79 | 583 |  |
| answer_scores.counts.em_correct | 410 | 583 |  |
| answer_scores.counts.unavailable_or_unparsed | 79 | 583 |  |
| answer_scores.format_pass_rate | 0.8644939965694682 | 583 |  |
| answer_scores.original_format_pass_rate | 0.0411663807890223 | 583 |  |
| answer_scores.zero_call_format_recovery_rate | 0.823327615780446 | 583 |  |
| answer_scores.abstention_rate | 0.024013722126929673 | 583 |  |
| answer_scores.abstention_rate_among_parsed | 0.027777777777777776 | 583 |  |
| answer_scores.answer_call_failure_rate | 0.0 | 583 |  |
| answer_scores.parsed_subset_diagnostic.denominator | 504 | 504 |  |
| answer_scores.parsed_subset_diagnostic.exact_match | 0.8134920634920635 | 504 |  |
| answer_scores.parsed_subset_diagnostic.token_precision | 0.8156746031746033 | 504 |  |
| answer_scores.parsed_subset_diagnostic.token_recall | 0.8194444444444444 | 504 |  |
| answer_scores.parsed_subset_diagnostic.token_f1 | 0.8162778579445247 | 504 |  |
| answer_scores.parsed_subset_diagnostic.contains_gold_accuracy | 0.8174603174603174 | 504 |  |
| answer_scores.macro_class_f1_diagnostic.selection | Single-part boolean or explicit-label protocol, frozen before Gold | 560 |  |
| answer_scores.macro_class_f1_diagnostic.denominator | 560 | 560 |  |
| answer_scores.macro_class_f1_diagnostic.gold_outside_declared_options_question_ids | [1102, 1542, 1873, 2123, 2136] | 560 |  |
| answer_scores.macro_class_f1_diagnostic.confusion_matrix.agree.agree | 2 | 560 |  |
| answer_scores.macro_class_f1_diagnostic.confusion_matrix.agreement.agreement | 4 | 560 |  |
| answer_scores.macro_class_f1_diagnostic.confusion_matrix.agreement.UNPARSED | 3 | 560 |  |
| answer_scores.macro_class_f1_diagnostic.confusion_matrix.before.UNPARSED | 1 | 560 |  |
| answer_scores.macro_class_f1_diagnostic.confusion_matrix.before.before | 1 | 560 |  |
| answer_scores.macro_class_f1_diagnostic.confusion_matrix.change.UNPARSED | 1 | 560 |  |
| answer_scores.macro_class_f1_diagnostic.confusion_matrix.consistency.consistency | 1 | 560 |  |
| answer_scores.macro_class_f1_diagnostic.confusion_matrix.consistent.consistent | 24 | 560 |  |
| answer_scores.macro_class_f1_diagnostic.confusion_matrix.consistent.UNPARSED | 4 | 560 |  |
| answer_scores.macro_class_f1_diagnostic.confusion_matrix.inconsistent.consistent | 1 | 560 |  |
| answer_scores.macro_class_f1_diagnostic.confusion_matrix.larger.larger | 1 | 560 |  |
| answer_scores.macro_class_f1_diagnostic.confusion_matrix.no.no | 151 | 560 |  |
| answer_scores.macro_class_f1_diagnostic.confusion_matrix.no.yes | 55 | 560 |  |
| answer_scores.macro_class_f1_diagnostic.confusion_matrix.no.UNPARSED | 37 | 560 |  |
| answer_scores.macro_class_f1_diagnostic.confusion_matrix.no.insufficient evidence | 7 | 560 |  |
| answer_scores.macro_class_f1_diagnostic.confusion_matrix.smaller.smaller | 1 | 560 |  |
| answer_scores.macro_class_f1_diagnostic.confusion_matrix.unsuccessful.unsuccessful | 1 | 560 |  |
| answer_scores.macro_class_f1_diagnostic.confusion_matrix.yes.yes | 221 | 560 |  |
| answer_scores.macro_class_f1_diagnostic.confusion_matrix.yes.insufficient evidence | 6 | 560 |  |
| answer_scores.macro_class_f1_diagnostic.confusion_matrix.yes.UNPARSED | 20 | 560 |  |
| answer_scores.macro_class_f1_diagnostic.confusion_matrix.yes.no | 18 | 560 |  |
| answer_scores.macro_class_f1_diagnostic.per_class.agree.support | 2 | 560 |  |
| answer_scores.macro_class_f1_diagnostic.per_class.agree.TP | 2 | 560 |  |
| answer_scores.macro_class_f1_diagnostic.per_class.agree.FP | 0 | 560 |  |
| answer_scores.macro_class_f1_diagnostic.per_class.agree.FN | 0 | 560 |  |
| answer_scores.macro_class_f1_diagnostic.per_class.agree.precision | 1.0 | 560 |  |
| answer_scores.macro_class_f1_diagnostic.per_class.agree.recall | 1.0 | 560 |  |
| answer_scores.macro_class_f1_diagnostic.per_class.agree.f1 | 1.0 | 560 |  |
| answer_scores.macro_class_f1_diagnostic.per_class.agreement.support | 7 | 560 |  |
| answer_scores.macro_class_f1_diagnostic.per_class.agreement.TP | 4 | 560 |  |
| answer_scores.macro_class_f1_diagnostic.per_class.agreement.FP | 0 | 560 |  |
| answer_scores.macro_class_f1_diagnostic.per_class.agreement.FN | 3 | 560 |  |
| answer_scores.macro_class_f1_diagnostic.per_class.agreement.precision | 1.0 | 560 |  |
| answer_scores.macro_class_f1_diagnostic.per_class.agreement.recall | 0.5714285714285714 | 560 |  |
| answer_scores.macro_class_f1_diagnostic.per_class.agreement.f1 | 0.7272727272727273 | 560 |  |
| answer_scores.macro_class_f1_diagnostic.per_class.before.support | 2 | 560 |  |
| answer_scores.macro_class_f1_diagnostic.per_class.before.TP | 1 | 560 |  |
| answer_scores.macro_class_f1_diagnostic.per_class.before.FP | 0 | 560 |  |
| answer_scores.macro_class_f1_diagnostic.per_class.before.FN | 1 | 560 |  |
| answer_scores.macro_class_f1_diagnostic.per_class.before.precision | 1.0 | 560 |  |
| answer_scores.macro_class_f1_diagnostic.per_class.before.recall | 0.5 | 560 |  |
| answer_scores.macro_class_f1_diagnostic.per_class.before.f1 | 0.6666666666666666 | 560 |  |
| answer_scores.macro_class_f1_diagnostic.per_class.change.support | 1 | 560 |  |
| answer_scores.macro_class_f1_diagnostic.per_class.change.TP | 0 | 560 |  |
| answer_scores.macro_class_f1_diagnostic.per_class.change.FP | 0 | 560 |  |
| answer_scores.macro_class_f1_diagnostic.per_class.change.FN | 1 | 560 |  |
| answer_scores.macro_class_f1_diagnostic.per_class.change.precision | 0.0 | 560 |  |
| answer_scores.macro_class_f1_diagnostic.per_class.change.recall | 0.0 | 560 |  |
| answer_scores.macro_class_f1_diagnostic.per_class.change.f1 | 0.0 | 560 |  |
| answer_scores.macro_class_f1_diagnostic.per_class.consistency.support | 1 | 560 |  |
| answer_scores.macro_class_f1_diagnostic.per_class.consistency.TP | 1 | 560 |  |
| answer_scores.macro_class_f1_diagnostic.per_class.consistency.FP | 0 | 560 |  |
| answer_scores.macro_class_f1_diagnostic.per_class.consistency.FN | 0 | 560 |  |
| answer_scores.macro_class_f1_diagnostic.per_class.consistency.precision | 1.0 | 560 |  |
| answer_scores.macro_class_f1_diagnostic.per_class.consistency.recall | 1.0 | 560 |  |
| answer_scores.macro_class_f1_diagnostic.per_class.consistency.f1 | 1.0 | 560 |  |
| answer_scores.macro_class_f1_diagnostic.per_class.consistent.support | 28 | 560 |  |
| answer_scores.macro_class_f1_diagnostic.per_class.consistent.TP | 24 | 560 |  |
| answer_scores.macro_class_f1_diagnostic.per_class.consistent.FP | 1 | 560 |  |
| answer_scores.macro_class_f1_diagnostic.per_class.consistent.FN | 4 | 560 |  |
| answer_scores.macro_class_f1_diagnostic.per_class.consistent.precision | 0.96 | 560 |  |
| answer_scores.macro_class_f1_diagnostic.per_class.consistent.recall | 0.8571428571428571 | 560 |  |
| answer_scores.macro_class_f1_diagnostic.per_class.consistent.f1 | 0.9056603773584904 | 560 |  |
| answer_scores.macro_class_f1_diagnostic.per_class.inconsistent.support | 1 | 560 |  |
| answer_scores.macro_class_f1_diagnostic.per_class.inconsistent.TP | 0 | 560 |  |
| answer_scores.macro_class_f1_diagnostic.per_class.inconsistent.FP | 0 | 560 |  |
| answer_scores.macro_class_f1_diagnostic.per_class.inconsistent.FN | 1 | 560 |  |
| answer_scores.macro_class_f1_diagnostic.per_class.inconsistent.precision | 0.0 | 560 |  |
| answer_scores.macro_class_f1_diagnostic.per_class.inconsistent.recall | 0.0 | 560 |  |
| answer_scores.macro_class_f1_diagnostic.per_class.inconsistent.f1 | 0.0 | 560 |  |
| answer_scores.macro_class_f1_diagnostic.per_class.larger.support | 1 | 560 |  |
| answer_scores.macro_class_f1_diagnostic.per_class.larger.TP | 1 | 560 |  |
| answer_scores.macro_class_f1_diagnostic.per_class.larger.FP | 0 | 560 |  |
| answer_scores.macro_class_f1_diagnostic.per_class.larger.FN | 0 | 560 |  |
| answer_scores.macro_class_f1_diagnostic.per_class.larger.precision | 1.0 | 560 |  |
| answer_scores.macro_class_f1_diagnostic.per_class.larger.recall | 1.0 | 560 |  |
| answer_scores.macro_class_f1_diagnostic.per_class.larger.f1 | 1.0 | 560 |  |
| answer_scores.macro_class_f1_diagnostic.per_class.no.support | 250 | 560 |  |
| answer_scores.macro_class_f1_diagnostic.per_class.no.TP | 151 | 560 |  |
| answer_scores.macro_class_f1_diagnostic.per_class.no.FP | 18 | 560 |  |
| answer_scores.macro_class_f1_diagnostic.per_class.no.FN | 99 | 560 |  |
| answer_scores.macro_class_f1_diagnostic.per_class.no.precision | 0.893491124260355 | 560 |  |
| answer_scores.macro_class_f1_diagnostic.per_class.no.recall | 0.604 | 560 |  |
| answer_scores.macro_class_f1_diagnostic.per_class.no.f1 | 0.7207637231503581 | 560 |  |
| answer_scores.macro_class_f1_diagnostic.per_class.smaller.support | 1 | 560 |  |
| answer_scores.macro_class_f1_diagnostic.per_class.smaller.TP | 1 | 560 |  |
| answer_scores.macro_class_f1_diagnostic.per_class.smaller.FP | 0 | 560 |  |
| answer_scores.macro_class_f1_diagnostic.per_class.smaller.FN | 0 | 560 |  |
| answer_scores.macro_class_f1_diagnostic.per_class.smaller.precision | 1.0 | 560 |  |
| answer_scores.macro_class_f1_diagnostic.per_class.smaller.recall | 1.0 | 560 |  |
| answer_scores.macro_class_f1_diagnostic.per_class.smaller.f1 | 1.0 | 560 |  |
| answer_scores.macro_class_f1_diagnostic.per_class.unsuccessful.support | 1 | 560 |  |
| answer_scores.macro_class_f1_diagnostic.per_class.unsuccessful.TP | 1 | 560 |  |
| answer_scores.macro_class_f1_diagnostic.per_class.unsuccessful.FP | 0 | 560 |  |
| answer_scores.macro_class_f1_diagnostic.per_class.unsuccessful.FN | 0 | 560 |  |
| answer_scores.macro_class_f1_diagnostic.per_class.unsuccessful.precision | 1.0 | 560 |  |
| answer_scores.macro_class_f1_diagnostic.per_class.unsuccessful.recall | 1.0 | 560 |  |
| answer_scores.macro_class_f1_diagnostic.per_class.unsuccessful.f1 | 1.0 | 560 |  |
| answer_scores.macro_class_f1_diagnostic.per_class.yes.support | 265 | 560 |  |
| answer_scores.macro_class_f1_diagnostic.per_class.yes.TP | 221 | 560 |  |
| answer_scores.macro_class_f1_diagnostic.per_class.yes.FP | 55 | 560 |  |
| answer_scores.macro_class_f1_diagnostic.per_class.yes.FN | 44 | 560 |  |
| answer_scores.macro_class_f1_diagnostic.per_class.yes.precision | 0.8007246376811594 | 560 |  |
| answer_scores.macro_class_f1_diagnostic.per_class.yes.recall | 0.8339622641509434 | 560 |  |
| answer_scores.macro_class_f1_diagnostic.per_class.yes.f1 | 0.8170055452865064 | 560 |  |
| answer_scores.macro_class_f1_diagnostic.macro_class_f1 | 0.7364474199778958 | 560 |  |
| answer_scores.macro_class_f1_diagnostic.unparsed_prediction_column | UNPARSED | 560 |  |
| answer_scores.macro_class_f1_diagnostic.not_token_f1 | True | 560 |  |
| answer_scores.raw_fixed_583_comparison_to_archived.exact_match.recalculated | 0.03773584905660377 | 583 |  |
| answer_scores.raw_fixed_583_comparison_to_archived.exact_match.archived | 0.03773584905660377 | 583 |  |
| answer_scores.raw_fixed_583_comparison_to_archived.exact_match.matches | True | 583 |  |
| answer_scores.raw_fixed_583_comparison_to_archived.token_precision.recalculated | 0.08566297539324906 | 583 |  |
| answer_scores.raw_fixed_583_comparison_to_archived.token_precision.archived | 0.08566297539324906 | 583 |  |
| answer_scores.raw_fixed_583_comparison_to_archived.token_precision.matches | True | 583 |  |
| answer_scores.raw_fixed_583_comparison_to_archived.token_recall.recalculated | 0.6157804459691252 | 583 |  |
| answer_scores.raw_fixed_583_comparison_to_archived.token_recall.archived | 0.6157804459691252 | 583 |  |
| answer_scores.raw_fixed_583_comparison_to_archived.token_recall.matches | True | 583 |  |
| answer_scores.raw_fixed_583_comparison_to_archived.token_f1.recalculated | 0.12244752682284658 | 583 |  |
| answer_scores.raw_fixed_583_comparison_to_archived.token_f1.archived | 0.12244752682284658 | 583 |  |
| answer_scores.raw_fixed_583_comparison_to_archived.token_f1.matches | True | 583 |  |
| answer_scores.raw_fixed_583_comparison_to_archived.contains_gold_accuracy.recalculated | 0.8336192109777015 | 583 |  |
| answer_scores.raw_fixed_583_comparison_to_archived.contains_gold_accuracy.archived | 0.8336192109777015 | 583 |  |
| answer_scores.raw_fixed_583_comparison_to_archived.contains_gold_accuracy.matches | True | 583 |  |
| answer_scores.protocol_id | thrag_temporal583_golddocunion305_v3 | 583 |  |
| answer_scores.freeze_manifest_sha256 | 6b96f7ebcdc9f906551016f01d699d86aaae5bc21dd878fe1ae8c503dfaa0e87 | 583 |  |
| answer_scores.raw_scores_file | results_raw.json | 583 |  |
| answer_scores.real_model_api_calls | 0 | 583 |  |
| retrieval_and_literal_evidence.questions | 583 | 583 |  |
| retrieval_and_literal_evidence.K | [5, 10, 20] | 583 |  |
| retrieval_and_literal_evidence.ranking_unit | Unique official original documents, first occurrence order | 583 |  |
| retrieval_and_literal_evidence.Native_definition | Projection of returned K1 source-sentence/edge rank through original source mappings. Pre-filter FAISS candidates and K2 expanded chunks are not interleaved into this ranking. | 583 |  |
| retrieval_and_literal_evidence.Delivered_definition | Original sources of the verified, actually injected ordered evidence; chunks and source sentences in message order. No unrendered graph-neighbor associations. | 583 |  |
| retrieval_and_literal_evidence.MRR_scope | Full available document order, not separately truncated at K; optional diagnostic | 583 |  |
| retrieval_and_literal_evidence.metrics.Native_P@5.value | 0.3492281303602068 | 583 |  |
| retrieval_and_literal_evidence.metrics.Native_P@5.valid_denominator | 583 | 583 |  |
| retrieval_and_literal_evidence.metrics.Native_P@5.NA_questions | 0 | 583 |  |
| retrieval_and_literal_evidence.metrics.Native_R@5.value | 0.7367066895368791 | 583 |  |
| retrieval_and_literal_evidence.metrics.Native_R@5.valid_denominator | 583 | 583 |  |
| retrieval_and_literal_evidence.metrics.Native_R@5.NA_questions | 0 | 583 |  |
| retrieval_and_literal_evidence.metrics.Native_nDCG@5.value | 0.6652132257285731 | 583 |  |
| retrieval_and_literal_evidence.metrics.Native_nDCG@5.valid_denominator | 583 | 583 |  |
| retrieval_and_literal_evidence.metrics.Native_nDCG@5.NA_questions | 0 | 583 |  |
| retrieval_and_literal_evidence.metrics.Native_AllDoc@5.value | 0.4734133790737564 | 583 |  |
| retrieval_and_literal_evidence.metrics.Native_AllDoc@5.valid_denominator | 583 | 583 |  |
| retrieval_and_literal_evidence.metrics.Native_AllDoc@5.NA_questions | 0 | 583 |  |
| retrieval_and_literal_evidence.metrics.Native_P@10.value | 0.2164665523156093 | 583 |  |
| retrieval_and_literal_evidence.metrics.Native_P@10.valid_denominator | 583 | 583 |  |
| retrieval_and_literal_evidence.metrics.Native_P@10.NA_questions | 0 | 583 |  |
| retrieval_and_literal_evidence.metrics.Native_R@10.value | 0.9019439679817048 | 583 |  |
| retrieval_and_literal_evidence.metrics.Native_R@10.valid_denominator | 583 | 583 |  |
| retrieval_and_literal_evidence.metrics.Native_R@10.NA_questions | 0 | 583 |  |
| retrieval_and_literal_evidence.metrics.Native_nDCG@10.value | 0.7373358596847185 | 583 |  |
| retrieval_and_literal_evidence.metrics.Native_nDCG@10.valid_denominator | 583 | 583 |  |
| retrieval_and_literal_evidence.metrics.Native_nDCG@10.NA_questions | 0 | 583 |  |
| retrieval_and_literal_evidence.metrics.Native_AllDoc@10.value | 0.7787307032590052 | 583 |  |
| retrieval_and_literal_evidence.metrics.Native_AllDoc@10.valid_denominator | 583 | 583 |  |
| retrieval_and_literal_evidence.metrics.Native_AllDoc@10.NA_questions | 0 | 583 |  |
| retrieval_and_literal_evidence.metrics.Native_P@20.value | 0.11269296740994866 | 583 |  |
| retrieval_and_literal_evidence.metrics.Native_P@20.valid_denominator | 583 | 583 |  |
| retrieval_and_literal_evidence.metrics.Native_P@20.NA_questions | 0 | 583 |  |
| retrieval_and_literal_evidence.metrics.Native_R@20.value | 0.937106918238994 | 583 |  |
| retrieval_and_literal_evidence.metrics.Native_R@20.valid_denominator | 583 | 583 |  |
| retrieval_and_literal_evidence.metrics.Native_R@20.NA_questions | 0 | 583 |  |
| retrieval_and_literal_evidence.metrics.Native_nDCG@20.value | 0.7498292158541713 | 583 |  |
| retrieval_and_literal_evidence.metrics.Native_nDCG@20.valid_denominator | 583 | 583 |  |
| retrieval_and_literal_evidence.metrics.Native_nDCG@20.NA_questions | 0 | 583 |  |
| retrieval_and_literal_evidence.metrics.Native_AllDoc@20.value | 0.8524871355060034 | 583 |  |
| retrieval_and_literal_evidence.metrics.Native_AllDoc@20.valid_denominator | 583 | 583 |  |
| retrieval_and_literal_evidence.metrics.Native_AllDoc@20.NA_questions | 0 | 583 |  |
| retrieval_and_literal_evidence.metrics.Delivered_P@5.value | 0.348885077186965 | 583 |  |
| retrieval_and_literal_evidence.metrics.Delivered_P@5.valid_denominator | 583 | 583 |  |
| retrieval_and_literal_evidence.metrics.Delivered_P@5.NA_questions | 0 | 583 |  |
| retrieval_and_literal_evidence.metrics.Delivered_R@5.value | 0.7361349342481427 | 583 |  |
| retrieval_and_literal_evidence.metrics.Delivered_R@5.valid_denominator | 583 | 583 |  |
| retrieval_and_literal_evidence.metrics.Delivered_R@5.NA_questions | 0 | 583 |  |
| retrieval_and_literal_evidence.metrics.Delivered_nDCG@5.value | 0.6649018332885434 | 583 |  |
| retrieval_and_literal_evidence.metrics.Delivered_nDCG@5.valid_denominator | 583 | 583 |  |
| retrieval_and_literal_evidence.metrics.Delivered_nDCG@5.NA_questions | 0 | 583 |  |
| retrieval_and_literal_evidence.metrics.Delivered_AllDoc@5.value | 0.4716981132075472 | 583 |  |
| retrieval_and_literal_evidence.metrics.Delivered_AllDoc@5.valid_denominator | 583 | 583 |  |
| retrieval_and_literal_evidence.metrics.Delivered_AllDoc@5.NA_questions | 0 | 583 |  |
| retrieval_and_literal_evidence.metrics.Delivered_P@10.value | 0.2164665523156093 | 583 |  |
| retrieval_and_literal_evidence.metrics.Delivered_P@10.valid_denominator | 583 | 583 |  |
| retrieval_and_literal_evidence.metrics.Delivered_P@10.NA_questions | 0 | 583 |  |
| retrieval_and_literal_evidence.metrics.Delivered_R@10.value | 0.9019439679817048 | 583 |  |
| retrieval_and_literal_evidence.metrics.Delivered_R@10.valid_denominator | 583 | 583 |  |
| retrieval_and_literal_evidence.metrics.Delivered_R@10.NA_questions | 0 | 583 |  |
| retrieval_and_literal_evidence.metrics.Delivered_nDCG@10.value | 0.7372743678090952 | 583 |  |
| retrieval_and_literal_evidence.metrics.Delivered_nDCG@10.valid_denominator | 583 | 583 |  |
| retrieval_and_literal_evidence.metrics.Delivered_nDCG@10.NA_questions | 0 | 583 |  |
| retrieval_and_literal_evidence.metrics.Delivered_AllDoc@10.value | 0.7787307032590052 | 583 |  |
| retrieval_and_literal_evidence.metrics.Delivered_AllDoc@10.valid_denominator | 583 | 583 |  |
| retrieval_and_literal_evidence.metrics.Delivered_AllDoc@10.NA_questions | 0 | 583 |  |
| retrieval_and_literal_evidence.metrics.Delivered_P@20.value | 0.11269296740994866 | 583 |  |
| retrieval_and_literal_evidence.metrics.Delivered_P@20.valid_denominator | 583 | 583 |  |
| retrieval_and_literal_evidence.metrics.Delivered_P@20.NA_questions | 0 | 583 |  |
| retrieval_and_literal_evidence.metrics.Delivered_R@20.value | 0.937106918238994 | 583 |  |
| retrieval_and_literal_evidence.metrics.Delivered_R@20.valid_denominator | 583 | 583 |  |
| retrieval_and_literal_evidence.metrics.Delivered_R@20.NA_questions | 0 | 583 |  |
| retrieval_and_literal_evidence.metrics.Delivered_nDCG@20.value | 0.7497677239785479 | 583 |  |
| retrieval_and_literal_evidence.metrics.Delivered_nDCG@20.valid_denominator | 583 | 583 |  |
| retrieval_and_literal_evidence.metrics.Delivered_nDCG@20.NA_questions | 0 | 583 |  |
| retrieval_and_literal_evidence.metrics.Delivered_AllDoc@20.value | 0.8524871355060034 | 583 |  |
| retrieval_and_literal_evidence.metrics.Delivered_AllDoc@20.valid_denominator | 583 | 583 |  |
| retrieval_and_literal_evidence.metrics.Delivered_AllDoc@20.NA_questions | 0 | 583 |  |
| retrieval_and_literal_evidence.metrics.Native_MRR.value | 0.7533646313663462 | 583 |  |
| retrieval_and_literal_evidence.metrics.Native_MRR.valid_denominator | 583 | 583 |  |
| retrieval_and_literal_evidence.metrics.Native_MRR.NA_questions | 0 | 583 |  |
| retrieval_and_literal_evidence.metrics.Delivered_MRR.value | 0.7533646313663462 | 583 |  |
| retrieval_and_literal_evidence.metrics.Delivered_MRR.valid_denominator | 583 | 583 |  |
| retrieval_and_literal_evidence.metrics.Delivered_MRR.NA_questions | 0 | 583 |  |
| retrieval_and_literal_evidence.metrics.Delivered_document_P.value | 0.21859452169585974 | 583 |  |
| retrieval_and_literal_evidence.metrics.Delivered_document_P.valid_denominator | 583 | 583 |  |
| retrieval_and_literal_evidence.metrics.Delivered_document_P.NA_questions | 0 | 583 |  |
| retrieval_and_literal_evidence.metrics.Delivered_document_R.value | 0.9379645511720986 | 583 |  |
| retrieval_and_literal_evidence.metrics.Delivered_document_R.valid_denominator | 583 | 583 |  |
| retrieval_and_literal_evidence.metrics.Delivered_document_R.NA_questions | 0 | 583 |  |
| retrieval_and_literal_evidence.metrics.Delivered_document_F1.value | 0.34434760995578256 | 583 |  |
| retrieval_and_literal_evidence.metrics.Delivered_document_F1.valid_denominator | 583 | 583 |  |
| retrieval_and_literal_evidence.metrics.Delivered_document_F1.NA_questions | 0 | 583 |  |
| retrieval_and_literal_evidence.metrics.AllDoc_delivered.value | 0.8542024013722127 | 583 |  |
| retrieval_and_literal_evidence.metrics.AllDoc_delivered.valid_denominator | 583 | 583 |  |
| retrieval_and_literal_evidence.metrics.AllDoc_delivered.NA_questions | 0 | 583 |  |
| retrieval_and_literal_evidence.metrics.literal_fact_recall.value | 0.7412807318467703 | 583 |  |
| retrieval_and_literal_evidence.metrics.literal_fact_recall.valid_denominator | 583 | 583 |  |
| retrieval_and_literal_evidence.metrics.literal_fact_recall.NA_questions | 0 | 583 |  |
| retrieval_and_literal_evidence.metrics.AllLiteralFact_delivered.value | 0.4751286449399657 | 583 |  |
| retrieval_and_literal_evidence.metrics.AllLiteralFact_delivered.valid_denominator | 583 | 583 |  |
| retrieval_and_literal_evidence.metrics.AllLiteralFact_delivered.NA_questions | 0 | 583 |  |
| retrieval_and_literal_evidence.metrics.literal_fact_recall_whitespace_normalized.value | 0.7412807318467703 | 583 |  |
| retrieval_and_literal_evidence.metrics.literal_fact_recall_whitespace_normalized.valid_denominator | 583 | 583 |  |
| retrieval_and_literal_evidence.metrics.literal_fact_recall_whitespace_normalized.NA_questions | 0 | 583 |  |
| retrieval_and_literal_evidence.metrics.AllLiteralFact_delivered_whitespace_normalized.value | 0.4751286449399657 | 583 |  |
| retrieval_and_literal_evidence.metrics.AllLiteralFact_delivered_whitespace_normalized.valid_denominator | 583 | 583 |  |
| retrieval_and_literal_evidence.metrics.AllLiteralFact_delivered_whitespace_normalized.NA_questions | 0 | 583 |  |
| retrieval_and_literal_evidence.fixed_583_cohort_coverage.Native_P@5.valid_questions | 583 | 583 |  |
| retrieval_and_literal_evidence.fixed_583_cohort_coverage.Native_P@5.fraction_of_fixed_583 | 1.0 | 583 |  |
| retrieval_and_literal_evidence.fixed_583_cohort_coverage.Native_P@5.unverifiable_questions | 0 | 583 |  |
| retrieval_and_literal_evidence.fixed_583_cohort_coverage.Native_R@5.valid_questions | 583 | 583 |  |
| retrieval_and_literal_evidence.fixed_583_cohort_coverage.Native_R@5.fraction_of_fixed_583 | 1.0 | 583 |  |
| retrieval_and_literal_evidence.fixed_583_cohort_coverage.Native_R@5.unverifiable_questions | 0 | 583 |  |
| retrieval_and_literal_evidence.fixed_583_cohort_coverage.Native_nDCG@5.valid_questions | 583 | 583 |  |
| retrieval_and_literal_evidence.fixed_583_cohort_coverage.Native_nDCG@5.fraction_of_fixed_583 | 1.0 | 583 |  |
| retrieval_and_literal_evidence.fixed_583_cohort_coverage.Native_nDCG@5.unverifiable_questions | 0 | 583 |  |
| retrieval_and_literal_evidence.fixed_583_cohort_coverage.Native_AllDoc@5.valid_questions | 583 | 583 |  |
| retrieval_and_literal_evidence.fixed_583_cohort_coverage.Native_AllDoc@5.fraction_of_fixed_583 | 1.0 | 583 |  |
| retrieval_and_literal_evidence.fixed_583_cohort_coverage.Native_AllDoc@5.unverifiable_questions | 0 | 583 |  |
| retrieval_and_literal_evidence.fixed_583_cohort_coverage.Native_P@10.valid_questions | 583 | 583 |  |
| retrieval_and_literal_evidence.fixed_583_cohort_coverage.Native_P@10.fraction_of_fixed_583 | 1.0 | 583 |  |
| retrieval_and_literal_evidence.fixed_583_cohort_coverage.Native_P@10.unverifiable_questions | 0 | 583 |  |
| retrieval_and_literal_evidence.fixed_583_cohort_coverage.Native_R@10.valid_questions | 583 | 583 |  |
| retrieval_and_literal_evidence.fixed_583_cohort_coverage.Native_R@10.fraction_of_fixed_583 | 1.0 | 583 |  |
| retrieval_and_literal_evidence.fixed_583_cohort_coverage.Native_R@10.unverifiable_questions | 0 | 583 |  |
| retrieval_and_literal_evidence.fixed_583_cohort_coverage.Native_nDCG@10.valid_questions | 583 | 583 |  |
| retrieval_and_literal_evidence.fixed_583_cohort_coverage.Native_nDCG@10.fraction_of_fixed_583 | 1.0 | 583 |  |
| retrieval_and_literal_evidence.fixed_583_cohort_coverage.Native_nDCG@10.unverifiable_questions | 0 | 583 |  |
| retrieval_and_literal_evidence.fixed_583_cohort_coverage.Native_AllDoc@10.valid_questions | 583 | 583 |  |
| retrieval_and_literal_evidence.fixed_583_cohort_coverage.Native_AllDoc@10.fraction_of_fixed_583 | 1.0 | 583 |  |
| retrieval_and_literal_evidence.fixed_583_cohort_coverage.Native_AllDoc@10.unverifiable_questions | 0 | 583 |  |
| retrieval_and_literal_evidence.fixed_583_cohort_coverage.Native_P@20.valid_questions | 583 | 583 |  |
| retrieval_and_literal_evidence.fixed_583_cohort_coverage.Native_P@20.fraction_of_fixed_583 | 1.0 | 583 |  |
| retrieval_and_literal_evidence.fixed_583_cohort_coverage.Native_P@20.unverifiable_questions | 0 | 583 |  |
| retrieval_and_literal_evidence.fixed_583_cohort_coverage.Native_R@20.valid_questions | 583 | 583 |  |
| retrieval_and_literal_evidence.fixed_583_cohort_coverage.Native_R@20.fraction_of_fixed_583 | 1.0 | 583 |  |
| retrieval_and_literal_evidence.fixed_583_cohort_coverage.Native_R@20.unverifiable_questions | 0 | 583 |  |
| retrieval_and_literal_evidence.fixed_583_cohort_coverage.Native_nDCG@20.valid_questions | 583 | 583 |  |
| retrieval_and_literal_evidence.fixed_583_cohort_coverage.Native_nDCG@20.fraction_of_fixed_583 | 1.0 | 583 |  |
| retrieval_and_literal_evidence.fixed_583_cohort_coverage.Native_nDCG@20.unverifiable_questions | 0 | 583 |  |
| retrieval_and_literal_evidence.fixed_583_cohort_coverage.Native_AllDoc@20.valid_questions | 583 | 583 |  |
| retrieval_and_literal_evidence.fixed_583_cohort_coverage.Native_AllDoc@20.fraction_of_fixed_583 | 1.0 | 583 |  |
| retrieval_and_literal_evidence.fixed_583_cohort_coverage.Native_AllDoc@20.unverifiable_questions | 0 | 583 |  |
| retrieval_and_literal_evidence.fixed_583_cohort_coverage.Delivered_P@5.valid_questions | 583 | 583 |  |
| retrieval_and_literal_evidence.fixed_583_cohort_coverage.Delivered_P@5.fraction_of_fixed_583 | 1.0 | 583 |  |
| retrieval_and_literal_evidence.fixed_583_cohort_coverage.Delivered_P@5.unverifiable_questions | 0 | 583 |  |
| retrieval_and_literal_evidence.fixed_583_cohort_coverage.Delivered_R@5.valid_questions | 583 | 583 |  |
| retrieval_and_literal_evidence.fixed_583_cohort_coverage.Delivered_R@5.fraction_of_fixed_583 | 1.0 | 583 |  |
| retrieval_and_literal_evidence.fixed_583_cohort_coverage.Delivered_R@5.unverifiable_questions | 0 | 583 |  |
| retrieval_and_literal_evidence.fixed_583_cohort_coverage.Delivered_nDCG@5.valid_questions | 583 | 583 |  |
| retrieval_and_literal_evidence.fixed_583_cohort_coverage.Delivered_nDCG@5.fraction_of_fixed_583 | 1.0 | 583 |  |
| retrieval_and_literal_evidence.fixed_583_cohort_coverage.Delivered_nDCG@5.unverifiable_questions | 0 | 583 |  |
| retrieval_and_literal_evidence.fixed_583_cohort_coverage.Delivered_AllDoc@5.valid_questions | 583 | 583 |  |
| retrieval_and_literal_evidence.fixed_583_cohort_coverage.Delivered_AllDoc@5.fraction_of_fixed_583 | 1.0 | 583 |  |
| retrieval_and_literal_evidence.fixed_583_cohort_coverage.Delivered_AllDoc@5.unverifiable_questions | 0 | 583 |  |
| retrieval_and_literal_evidence.fixed_583_cohort_coverage.Delivered_P@10.valid_questions | 583 | 583 |  |
| retrieval_and_literal_evidence.fixed_583_cohort_coverage.Delivered_P@10.fraction_of_fixed_583 | 1.0 | 583 |  |
| retrieval_and_literal_evidence.fixed_583_cohort_coverage.Delivered_P@10.unverifiable_questions | 0 | 583 |  |
| retrieval_and_literal_evidence.fixed_583_cohort_coverage.Delivered_R@10.valid_questions | 583 | 583 |  |
| retrieval_and_literal_evidence.fixed_583_cohort_coverage.Delivered_R@10.fraction_of_fixed_583 | 1.0 | 583 |  |
| retrieval_and_literal_evidence.fixed_583_cohort_coverage.Delivered_R@10.unverifiable_questions | 0 | 583 |  |
| retrieval_and_literal_evidence.fixed_583_cohort_coverage.Delivered_nDCG@10.valid_questions | 583 | 583 |  |
| retrieval_and_literal_evidence.fixed_583_cohort_coverage.Delivered_nDCG@10.fraction_of_fixed_583 | 1.0 | 583 |  |
| retrieval_and_literal_evidence.fixed_583_cohort_coverage.Delivered_nDCG@10.unverifiable_questions | 0 | 583 |  |
| retrieval_and_literal_evidence.fixed_583_cohort_coverage.Delivered_AllDoc@10.valid_questions | 583 | 583 |  |
| retrieval_and_literal_evidence.fixed_583_cohort_coverage.Delivered_AllDoc@10.fraction_of_fixed_583 | 1.0 | 583 |  |
| retrieval_and_literal_evidence.fixed_583_cohort_coverage.Delivered_AllDoc@10.unverifiable_questions | 0 | 583 |  |
| retrieval_and_literal_evidence.fixed_583_cohort_coverage.Delivered_P@20.valid_questions | 583 | 583 |  |
| retrieval_and_literal_evidence.fixed_583_cohort_coverage.Delivered_P@20.fraction_of_fixed_583 | 1.0 | 583 |  |
| retrieval_and_literal_evidence.fixed_583_cohort_coverage.Delivered_P@20.unverifiable_questions | 0 | 583 |  |
| retrieval_and_literal_evidence.fixed_583_cohort_coverage.Delivered_R@20.valid_questions | 583 | 583 |  |
| retrieval_and_literal_evidence.fixed_583_cohort_coverage.Delivered_R@20.fraction_of_fixed_583 | 1.0 | 583 |  |
| retrieval_and_literal_evidence.fixed_583_cohort_coverage.Delivered_R@20.unverifiable_questions | 0 | 583 |  |
| retrieval_and_literal_evidence.fixed_583_cohort_coverage.Delivered_nDCG@20.valid_questions | 583 | 583 |  |
| retrieval_and_literal_evidence.fixed_583_cohort_coverage.Delivered_nDCG@20.fraction_of_fixed_583 | 1.0 | 583 |  |
| retrieval_and_literal_evidence.fixed_583_cohort_coverage.Delivered_nDCG@20.unverifiable_questions | 0 | 583 |  |
| retrieval_and_literal_evidence.fixed_583_cohort_coverage.Delivered_AllDoc@20.valid_questions | 583 | 583 |  |
| retrieval_and_literal_evidence.fixed_583_cohort_coverage.Delivered_AllDoc@20.fraction_of_fixed_583 | 1.0 | 583 |  |
| retrieval_and_literal_evidence.fixed_583_cohort_coverage.Delivered_AllDoc@20.unverifiable_questions | 0 | 583 |  |
| retrieval_and_literal_evidence.fixed_583_cohort_coverage.Native_MRR.valid_questions | 583 | 583 |  |
| retrieval_and_literal_evidence.fixed_583_cohort_coverage.Native_MRR.fraction_of_fixed_583 | 1.0 | 583 |  |
| retrieval_and_literal_evidence.fixed_583_cohort_coverage.Native_MRR.unverifiable_questions | 0 | 583 |  |
| retrieval_and_literal_evidence.fixed_583_cohort_coverage.Delivered_MRR.valid_questions | 583 | 583 |  |
| retrieval_and_literal_evidence.fixed_583_cohort_coverage.Delivered_MRR.fraction_of_fixed_583 | 1.0 | 583 |  |
| retrieval_and_literal_evidence.fixed_583_cohort_coverage.Delivered_MRR.unverifiable_questions | 0 | 583 |  |
| retrieval_and_literal_evidence.fixed_583_cohort_coverage.Delivered_document_P.valid_questions | 583 | 583 |  |
| retrieval_and_literal_evidence.fixed_583_cohort_coverage.Delivered_document_P.fraction_of_fixed_583 | 1.0 | 583 |  |
| retrieval_and_literal_evidence.fixed_583_cohort_coverage.Delivered_document_P.unverifiable_questions | 0 | 583 |  |
| retrieval_and_literal_evidence.fixed_583_cohort_coverage.Delivered_document_R.valid_questions | 583 | 583 |  |
| retrieval_and_literal_evidence.fixed_583_cohort_coverage.Delivered_document_R.fraction_of_fixed_583 | 1.0 | 583 |  |
| retrieval_and_literal_evidence.fixed_583_cohort_coverage.Delivered_document_R.unverifiable_questions | 0 | 583 |  |
| retrieval_and_literal_evidence.fixed_583_cohort_coverage.Delivered_document_F1.valid_questions | 583 | 583 |  |
| retrieval_and_literal_evidence.fixed_583_cohort_coverage.Delivered_document_F1.fraction_of_fixed_583 | 1.0 | 583 |  |
| retrieval_and_literal_evidence.fixed_583_cohort_coverage.Delivered_document_F1.unverifiable_questions | 0 | 583 |  |
| retrieval_and_literal_evidence.fixed_583_cohort_coverage.AllDoc_delivered.valid_questions | 583 | 583 |  |
| retrieval_and_literal_evidence.fixed_583_cohort_coverage.AllDoc_delivered.fraction_of_fixed_583 | 1.0 | 583 |  |
| retrieval_and_literal_evidence.fixed_583_cohort_coverage.AllDoc_delivered.unverifiable_questions | 0 | 583 |  |
| retrieval_and_literal_evidence.fixed_583_cohort_coverage.literal_fact_recall.valid_questions | 583 | 583 |  |
| retrieval_and_literal_evidence.fixed_583_cohort_coverage.literal_fact_recall.fraction_of_fixed_583 | 1.0 | 583 |  |
| retrieval_and_literal_evidence.fixed_583_cohort_coverage.literal_fact_recall.unverifiable_questions | 0 | 583 |  |
| retrieval_and_literal_evidence.fixed_583_cohort_coverage.AllLiteralFact_delivered.valid_questions | 583 | 583 |  |
| retrieval_and_literal_evidence.fixed_583_cohort_coverage.AllLiteralFact_delivered.fraction_of_fixed_583 | 1.0 | 583 |  |
| retrieval_and_literal_evidence.fixed_583_cohort_coverage.AllLiteralFact_delivered.unverifiable_questions | 0 | 583 |  |
| retrieval_and_literal_evidence.fixed_583_cohort_coverage.literal_fact_recall_whitespace_normalized.valid_questions | 583 | 583 |  |
| retrieval_and_literal_evidence.fixed_583_cohort_coverage.literal_fact_recall_whitespace_normalized.fraction_of_fixed_583 | 1.0 | 583 |  |
| retrieval_and_literal_evidence.fixed_583_cohort_coverage.literal_fact_recall_whitespace_normalized.unverifiable_questions | 0 | 583 |  |
| retrieval_and_literal_evidence.fixed_583_cohort_coverage.AllLiteralFact_delivered_whitespace_normalized.valid_questions | 583 | 583 |  |
| retrieval_and_literal_evidence.fixed_583_cohort_coverage.AllLiteralFact_delivered_whitespace_normalized.fraction_of_fixed_583 | 1.0 | 583 |  |
| retrieval_and_literal_evidence.fixed_583_cohort_coverage.AllLiteralFact_delivered_whitespace_normalized.unverifiable_questions | 0 | 583 |  |
| retrieval_and_literal_evidence.conditional_metrics.sentence_precision.value | NA | 583 | No independent non-reference-sentence relevance labels |
| retrieval_and_literal_evidence.conditional_metrics.sentence_precision.reason | No independent non-reference-sentence relevance labels | 583 | No independent non-reference-sentence relevance labels |
| retrieval_and_literal_evidence.conditional_metrics.sentence_f1.value | NA | 583 | Sentence precision is not labeled |
| retrieval_and_literal_evidence.conditional_metrics.sentence_f1.reason | Sentence precision is not labeled | 583 | Sentence precision is not labeled |
| retrieval_and_literal_evidence.conditional_metrics.semantic_all_evidence_chain_accuracy.value | NA | 583 | No independent necessary-proposition, connection and scope labels |
| retrieval_and_literal_evidence.conditional_metrics.semantic_all_evidence_chain_accuracy.reason | No independent necessary-proposition, connection and scope labels | 583 | No independent necessary-proposition, connection and scope labels |
| retrieval_and_literal_evidence.conditional_metrics.temporal_consistency_constraint_accuracy.value | NA | 583 | No independent temporal role, boundary, scope and decision labels |
| retrieval_and_literal_evidence.conditional_metrics.temporal_consistency_constraint_accuracy.reason | No independent temporal role, boundary, scope and decision labels | 583 | No independent temporal role, boundary, scope and decision labels |
| retrieval_and_literal_evidence.conditional_metrics.All_evidence_Coverage_at_K.value | NA | 583 | Only official reference documents/facts are labeled; see explicitly named AllDoc@K and literal coverage instead |
| retrieval_and_literal_evidence.conditional_metrics.All_evidence_Coverage_at_K.reason | Only official reference documents/facts are labeled; see explicitly named AllDoc@K and literal coverage instead | 583 | Only official reference documents/facts are labeled; see explicitly named AllDoc@K and literal coverage instead |
| retrieval_and_literal_evidence.literal_matching | Primary: exact raw fact substring in actually delivered exact same-source spans; merge only overlapping/adjacent spans within the same URL. Supplement: whitespace-normalized matches, reported separately. Never bridge gaps or documents; exclude derived summaries. | 583 |  |
| capacity_and_efficiency.current_run_online.retrieval_intermediate_llm.logical_request_positions | 5730 | 583 |  |
| capacity_and_efficiency.current_run_online.retrieval_intermediate_llm.verifiable_logical_request_positions | 5730 | 583 |  |
| capacity_and_efficiency.current_run_online.retrieval_intermediate_llm.successful_cache_reuse_positions | 0 | 583 |  |
| capacity_and_efficiency.current_run_online.retrieval_intermediate_llm.cache_hit_rate | 0.0 | 583 |  |
| capacity_and_efficiency.current_run_online.retrieval_intermediate_llm.cache_NA_positions | 0 | 583 |  |
| capacity_and_efficiency.current_run_online.retrieval_intermediate_llm.unique_observed_sent_request_records | 5730 | 583 |  |
| capacity_and_efficiency.current_run_online.retrieval_intermediate_llm.actual_sends | 5730 | 583 |  |
| capacity_and_efficiency.current_run_online.retrieval_intermediate_llm.received_records | 5730 | 583 |  |
| capacity_and_efficiency.current_run_online.retrieval_intermediate_llm.successful_records | 5730 | 583 |  |
| capacity_and_efficiency.current_run_online.retrieval_intermediate_llm.failed_records | 0 | 583 |  |
| capacity_and_efficiency.current_run_online.retrieval_intermediate_llm.unknown_records | 0 | 583 |  |
| capacity_and_efficiency.current_run_online.retrieval_intermediate_llm.extra_attempts_without_individual_receipts | 0 | 583 |  |
| capacity_and_efficiency.current_run_online.retrieval_intermediate_llm.usage_unknown_records | 0 | 583 |  |
| capacity_and_efficiency.current_run_online.retrieval_intermediate_llm.request_failure_rate | 0.0 | 583 |  |
| capacity_and_efficiency.current_run_online.retrieval_intermediate_llm.request_failure_rate_denominator | Observed actual sends; unknown outcomes included; extra attempts without separate receipts remain explicitly unknown | 583 |  |
| capacity_and_efficiency.current_run_online.retrieval_intermediate_llm.provider_tokens.prompt_tokens.observed_sum | 25660104 | 583 |  |
| capacity_and_efficiency.current_run_online.retrieval_intermediate_llm.provider_tokens.prompt_tokens.observed_records | 5730 | 583 |  |
| capacity_and_efficiency.current_run_online.retrieval_intermediate_llm.provider_tokens.prompt_tokens.unobserved_records | 0 | 583 |  |
| capacity_and_efficiency.current_run_online.retrieval_intermediate_llm.provider_tokens.completion_tokens.observed_sum | 273469 | 583 |  |
| capacity_and_efficiency.current_run_online.retrieval_intermediate_llm.provider_tokens.completion_tokens.observed_records | 5730 | 583 |  |
| capacity_and_efficiency.current_run_online.retrieval_intermediate_llm.provider_tokens.completion_tokens.unobserved_records | 0 | 583 |  |
| capacity_and_efficiency.current_run_online.retrieval_intermediate_llm.provider_tokens.reasoning_tokens.observed_sum | 25095 | 583 |  |
| capacity_and_efficiency.current_run_online.retrieval_intermediate_llm.provider_tokens.reasoning_tokens.observed_records | 652 | 583 |  |
| capacity_and_efficiency.current_run_online.retrieval_intermediate_llm.provider_tokens.reasoning_tokens.unobserved_records | 5078 | 583 |  |
| capacity_and_efficiency.current_run_online.retrieval_intermediate_llm.token_total_policy | reasoning is reported separately as a completion subitem; never added to completion a second time | 583 |  |
| capacity_and_efficiency.current_run_online.retrieval_intermediate_llm.request_latency.P50 | 3.973601737525314 | 5730 |  |
| capacity_and_efficiency.current_run_online.retrieval_intermediate_llm.request_latency.P95 | 10.843962519540224 | 5730 |  |
| capacity_and_efficiency.current_run_online.retrieval_intermediate_llm.request_latency.denominator | 5730 | 5730 |  |
| capacity_and_efficiency.current_run_online.retrieval_intermediate_llm.request_latency.units | seconds | 5730 |  |
| capacity_and_efficiency.current_run_online.retrieval_intermediate_llm.request_latency.method | linear interpolation at (n-1)*q | 5730 |  |
| capacity_and_efficiency.current_run_online.retrieval_intermediate_llm.latency_scope | Stored HTTP elapsed seconds for unique sent requests; excludes cache reuse and semaphore queue time; includes network | 583 |  |
| capacity_and_efficiency.current_run_online.retrieval_intermediate_llm.cost.value | NA | 583 | No unverified price lookup or invented cost |
| capacity_and_efficiency.current_run_online.retrieval_intermediate_llm.cost.observed_sum | NA | 583 | No unverified price lookup or invented cost |
| capacity_and_efficiency.current_run_online.retrieval_intermediate_llm.cost.unknown_records | 5730 | 583 | No unverified price lookup or invented cost |
| capacity_and_efficiency.current_run_online.retrieval_intermediate_llm.cost.reason | No unverified price lookup or invented cost | 583 | No unverified price lookup or invented cost |
| capacity_and_efficiency.current_run_online.answer.logical_request_positions | 583 | 583 |  |
| capacity_and_efficiency.current_run_online.answer.verifiable_logical_request_positions | 583 | 583 |  |
| capacity_and_efficiency.current_run_online.answer.successful_cache_reuse_positions | 0 | 583 |  |
| capacity_and_efficiency.current_run_online.answer.cache_hit_rate | 0.0 | 583 |  |
| capacity_and_efficiency.current_run_online.answer.cache_NA_positions | 0 | 583 |  |
| capacity_and_efficiency.current_run_online.answer.unique_observed_sent_request_records | 583 | 583 |  |
| capacity_and_efficiency.current_run_online.answer.actual_sends | 583 | 583 |  |
| capacity_and_efficiency.current_run_online.answer.received_records | 583 | 583 |  |
| capacity_and_efficiency.current_run_online.answer.successful_records | 583 | 583 |  |
| capacity_and_efficiency.current_run_online.answer.failed_records | 0 | 583 |  |
| capacity_and_efficiency.current_run_online.answer.unknown_records | 0 | 583 |  |
| capacity_and_efficiency.current_run_online.answer.extra_attempts_without_individual_receipts | 0 | 583 |  |
| capacity_and_efficiency.current_run_online.answer.usage_unknown_records | 0 | 583 |  |
| capacity_and_efficiency.current_run_online.answer.request_failure_rate | 0.0 | 583 |  |
| capacity_and_efficiency.current_run_online.answer.request_failure_rate_denominator | Observed actual sends; unknown outcomes included; extra attempts without separate receipts remain explicitly unknown | 583 |  |
| capacity_and_efficiency.current_run_online.answer.provider_tokens.prompt_tokens.observed_sum | 8294826 | 583 |  |
| capacity_and_efficiency.current_run_online.answer.provider_tokens.prompt_tokens.observed_records | 583 | 583 |  |
| capacity_and_efficiency.current_run_online.answer.provider_tokens.prompt_tokens.unobserved_records | 0 | 583 |  |
| capacity_and_efficiency.current_run_online.answer.provider_tokens.completion_tokens.observed_sum | 48023 | 583 |  |
| capacity_and_efficiency.current_run_online.answer.provider_tokens.completion_tokens.observed_records | 583 | 583 |  |
| capacity_and_efficiency.current_run_online.answer.provider_tokens.completion_tokens.unobserved_records | 0 | 583 |  |
| capacity_and_efficiency.current_run_online.answer.provider_tokens.reasoning_tokens.observed_sum | 33306 | 583 |  |
| capacity_and_efficiency.current_run_online.answer.provider_tokens.reasoning_tokens.observed_records | 489 | 583 |  |
| capacity_and_efficiency.current_run_online.answer.provider_tokens.reasoning_tokens.unobserved_records | 94 | 583 |  |
| capacity_and_efficiency.current_run_online.answer.token_total_policy | reasoning is reported separately as a completion subitem; never added to completion a second time | 583 |  |
| capacity_and_efficiency.current_run_online.answer.request_latency.P50 | 5.667530131991953 | 583 |  |
| capacity_and_efficiency.current_run_online.answer.request_latency.P95 | 13.394114066823382 | 583 |  |
| capacity_and_efficiency.current_run_online.answer.request_latency.denominator | 583 | 583 |  |
| capacity_and_efficiency.current_run_online.answer.request_latency.units | seconds | 583 |  |
| capacity_and_efficiency.current_run_online.answer.request_latency.method | linear interpolation at (n-1)*q | 583 |  |
| capacity_and_efficiency.current_run_online.answer.latency_scope | Stored HTTP elapsed seconds for unique sent requests; excludes cache reuse and semaphore queue time; includes network | 583 |  |
| capacity_and_efficiency.current_run_online.answer.cost.value | NA | 583 | No unverified price lookup or invented cost |
| capacity_and_efficiency.current_run_online.answer.cost.observed_sum | NA | 583 | No unverified price lookup or invented cost |
| capacity_and_efficiency.current_run_online.answer.cost.unknown_records | 583 | 583 | No unverified price lookup or invented cost |
| capacity_and_efficiency.current_run_online.answer.cost.reason | No unverified price lookup or invented cost | 583 | No unverified price lookup or invented cost |
| capacity_and_efficiency.shared_build_observed_history.logical_request_positions | 2254 | 583 |  |
| capacity_and_efficiency.shared_build_observed_history.verifiable_logical_request_positions | 2254 | 583 |  |
| capacity_and_efficiency.shared_build_observed_history.successful_cache_reuse_positions | 0 | 583 |  |
| capacity_and_efficiency.shared_build_observed_history.cache_hit_rate | 0.0 | 583 |  |
| capacity_and_efficiency.shared_build_observed_history.cache_NA_positions | 0 | 583 |  |
| capacity_and_efficiency.shared_build_observed_history.unique_observed_sent_request_records | 2254 | 583 |  |
| capacity_and_efficiency.shared_build_observed_history.actual_sends | 2254 | 583 |  |
| capacity_and_efficiency.shared_build_observed_history.received_records | 2254 | 583 |  |
| capacity_and_efficiency.shared_build_observed_history.successful_records | 1810 | 583 |  |
| capacity_and_efficiency.shared_build_observed_history.failed_records | 444 | 583 |  |
| capacity_and_efficiency.shared_build_observed_history.unknown_records | 0 | 583 |  |
| capacity_and_efficiency.shared_build_observed_history.extra_attempts_without_individual_receipts | 0 | 583 |  |
| capacity_and_efficiency.shared_build_observed_history.usage_unknown_records | 360 | 583 |  |
| capacity_and_efficiency.shared_build_observed_history.request_failure_rate | 0.19698314108251996 | 583 |  |
| capacity_and_efficiency.shared_build_observed_history.request_failure_rate_denominator | Observed actual sends; unknown outcomes included; extra attempts without separate receipts remain explicitly unknown | 583 |  |
| capacity_and_efficiency.shared_build_observed_history.provider_tokens.prompt_tokens.observed_sum | 3014099 | 583 |  |
| capacity_and_efficiency.shared_build_observed_history.provider_tokens.prompt_tokens.observed_records | 1894 | 583 |  |
| capacity_and_efficiency.shared_build_observed_history.provider_tokens.prompt_tokens.unobserved_records | 360 | 583 |  |
| capacity_and_efficiency.shared_build_observed_history.provider_tokens.completion_tokens.observed_sum | 4459752 | 583 |  |
| capacity_and_efficiency.shared_build_observed_history.provider_tokens.completion_tokens.observed_records | 1894 | 583 |  |
| capacity_and_efficiency.shared_build_observed_history.provider_tokens.completion_tokens.unobserved_records | 360 | 583 |  |
| capacity_and_efficiency.shared_build_observed_history.provider_tokens.reasoning_tokens.observed_sum | 688736 | 583 |  |
| capacity_and_efficiency.shared_build_observed_history.provider_tokens.reasoning_tokens.observed_records | 1894 | 583 |  |
| capacity_and_efficiency.shared_build_observed_history.provider_tokens.reasoning_tokens.unobserved_records | 360 | 583 |  |
| capacity_and_efficiency.shared_build_observed_history.token_total_policy | reasoning is reported separately as a completion subitem; never added to completion a second time | 583 |  |
| capacity_and_efficiency.shared_build_observed_history.request_latency.P50 | 19.89303622499574 | 2254 |  |
| capacity_and_efficiency.shared_build_observed_history.request_latency.P95 | 39.154838926251976 | 2254 |  |
| capacity_and_efficiency.shared_build_observed_history.request_latency.denominator | 2254 | 2254 |  |
| capacity_and_efficiency.shared_build_observed_history.request_latency.units | seconds | 2254 |  |
| capacity_and_efficiency.shared_build_observed_history.request_latency.method | linear interpolation at (n-1)*q | 2254 |  |
| capacity_and_efficiency.shared_build_observed_history.latency_scope | Stored HTTP elapsed seconds for unique sent requests; excludes cache reuse and semaphore queue time; includes network | 583 |  |
| capacity_and_efficiency.shared_build_observed_history.cost.value | NA | 583 | No unverified price lookup or invented cost |
| capacity_and_efficiency.shared_build_observed_history.cost.observed_sum | NA | 583 | No unverified price lookup or invented cost |
| capacity_and_efficiency.shared_build_observed_history.cost.unknown_records | 2254 | 583 | No unverified price lookup or invented cost |
| capacity_and_efficiency.shared_build_observed_history.cost.reason | No unverified price lookup or invented cost | 583 | No unverified price lookup or invented cost |
| capacity_and_efficiency.shared_build_observed_history.scope | Union of available current/source/shared build records, deduplicated by request_hash; historical shared cost, not newly billed by reassessment | 583 |  |
| capacity_and_efficiency.shared_build_observed_history.source_directories | ["/data/user/hd53286/jx/TH-RAG/output/TH-RAG_Temporal583_GoldDocUnion305_v3_QA_20261129_172810_job390726", "/data/user/hd53286/jx/TH-RAG/output/TH-RAG_Temporal583_GoldDocUnion305_v3_shared_graph_source_mapped", "/data/user/hd53286/jx/TH-RAG/output/TH-RAG_Temporal583_GoldDocUnion305_v3_shared_graph_r3", "/data/user/hd53286/jx/TH-RAG/output/TH-RAG_Temporal583_GoldDocUnion305_v3_shared_graph_r2", "/data/user/hd53286/jx/TH-RAG/output/TH-RAG_Temporal583_GoldDocUnion305_v3_shared_graph", "/data/user/hd53286/jx/TH-RAG/output/TH-RAG_Temporal583_20261121_125616_job382194"] | 583 |  |
| capacity_and_efficiency.shared_build_observed_history.completeness | OBSERVED_LOGS_ONLY; no inferred cost for missing/unrecorded attempts | 583 |  |
| capacity_and_efficiency.shared_build_observed_history.missing_logs | [] | 583 |  |
| capacity_and_efficiency.build_reuse.current_run_reuses_shared_graph | True | 583 |  |
| capacity_and_efficiency.build_reuse.source_manifest | /data/user/hd53286/jx/TH-RAG/output/TH-RAG_Temporal583_GoldDocUnion305_v3_QA_20261129_172810_job390726/shared_graph_source.json | 583 |  |
| capacity_and_efficiency.build_reuse.graph_status | COMPLETE | 583 |  |
| capacity_and_efficiency.build_reuse.successful_chunks | 381 | 583 |  |
| capacity_and_efficiency.build_reuse.scope | Shared graph build costs counted once in historical scope; never added per question | 583 |  |
| capacity_and_efficiency.new_requests_caused_by_reassessment | 0 | 583 |  |
| capacity_and_efficiency.question_retrieval_latency.P50 | 33.96092851192225 | 583 |  |
| capacity_and_efficiency.question_retrieval_latency.P95 | 67.77292856010607 | 583 |  |
| capacity_and_efficiency.question_retrieval_latency.denominator | 583 | 583 |  |
| capacity_and_efficiency.question_retrieval_latency.units | seconds | 583 |  |
| capacity_and_efficiency.question_retrieval_latency.method | linear interpolation at (n-1)*q | 583 |  |
| capacity_and_efficiency.question_total_latency.P50 | 49.49456687702332 | 583 |  |
| capacity_and_efficiency.question_total_latency.P95 | 90.67956004625884 | 583 |  |
| capacity_and_efficiency.question_total_latency.denominator | 583 | 583 |  |
| capacity_and_efficiency.question_total_latency.units | seconds | 583 |  |
| capacity_and_efficiency.question_total_latency.method | linear interpolation at (n-1)*q | 583 |  |
| capacity_and_efficiency.question_latency_scope | Original per-question elapsed time; includes local processing, network and waiting where recorded; failed rows retained when measured | 583 |  |
| capacity_and_efficiency.wall_times | [{"log": "/data/user/hd53286/jx/TH-RAG/output/TH-RAG_Temporal583_GoldDocUnion305_v3_QA_20261129_172810_job390726/run.out", "stages": [{"stage": "answer_generation_short", "wall_seconds": 4198}, {"stage": "evaluation_f1", "wall_seconds": 8}], "job_wall_seconds": 4272, "includes_waiting": true, "status": "OBSERVED"}, {"status": "NA", "reason": "run.out missing"}, {"status": "NA", "reason": "run.out missing"}, {"status": "NA", "reason": "run.out missing"}, {"status": "NA", "reason": "run.out missing"}, {"log": "/data/user/hd53286/jx/TH-RAG/output/TH-RAG_Temporal583_20261121_125616_job382194/run.out", "stages": [], "job_wall_seconds": 4788, "includes_waiting": true, "status": "OBSERVED"}] | 583 |  |
| capacity_and_efficiency.runtime_concurrency.peak_concurrent_requests | 8 | 583 |  |
| capacity_and_efficiency.runtime_concurrency.requests_in_flight | 0 | 583 |  |
| capacity_and_efficiency.runtime_concurrency.configured_limit | 8 | 583 |  |
| capacity_and_efficiency.capacity.questions_with_accounting | 583 | 583 |  |
| capacity_and_efficiency.capacity.questions_without_accounting | 0 | 583 |  |
| capacity_and_efficiency.capacity.affected_questions | 0 | 583 |  |
| capacity_and_efficiency.capacity.affected_question_rate | 0.0 | 583 |  |
| capacity_and_efficiency.capacity.logged_candidate_units_at_capacity_stage | 20269 | 583 |  |
| capacity_and_efficiency.capacity.dropped_units | 0 | 583 |  |
| capacity_and_efficiency.capacity.dropped_unit_rate | 0.0 | 583 |  |
| capacity_and_efficiency.capacity.observed_dropped_proxy_tokens | 0 | 583 |  |
| capacity_and_efficiency.capacity.drops_without_token_accounting | 0 | 583 |  |
| capacity_and_efficiency.capacity.stage_reason_counts | [] | 583 |  |
| capacity_and_efficiency.capacity.tokenizer | tiktoken 0.14.0 / o200k_base; JSON serialization proxy +32, from original logs | 583 |  |
| capacity_and_efficiency.capacity.proxy_is_not_provider_usage | True | 583 |  |
| capacity_and_efficiency.capacity.request_proxy_is_full_JSON_body_not_just_input_messages | True | 583 |  |
| capacity_and_efficiency.capacity.active_top_K_and_document_dedup_are_not_capacity_drops | True | 583 |  |
| capacity_and_efficiency.capacity.original_text_reread_trigger_rate.value | NA | 583 | Native chunk expansion is not an independently logged optional reread trigger |
| capacity_and_efficiency.capacity.original_text_reread_trigger_rate.reason | Native chunk expansion is not an independently logged optional reread trigger | 583 | Native chunk expansion is not an independently logged optional reread trigger |
| additional_protocol_accounting.denominator | 583 | 583 |  |
| additional_protocol_accounting.mutually_exclusive_pipeline_statuses.BUDGET_EXCEEDED.count | 0 | 583 |  |
| additional_protocol_accounting.mutually_exclusive_pipeline_statuses.BUDGET_EXCEEDED.rate | 0.0 | 583 |  |
| additional_protocol_accounting.mutually_exclusive_pipeline_statuses.CAPACITY_ERROR.count | 0 | 583 |  |
| additional_protocol_accounting.mutually_exclusive_pipeline_statuses.CAPACITY_ERROR.rate | 0.0 | 583 |  |
| additional_protocol_accounting.mutually_exclusive_pipeline_statuses.DISPATCH_UNKNOWN.count | 0 | 583 |  |
| additional_protocol_accounting.mutually_exclusive_pipeline_statuses.DISPATCH_UNKNOWN.rate | 0.0 | 583 |  |
| additional_protocol_accounting.mutually_exclusive_pipeline_statuses.EMPTY.count | 0 | 583 |  |
| additional_protocol_accounting.mutually_exclusive_pipeline_statuses.EMPTY.rate | 0.0 | 583 |  |
| additional_protocol_accounting.mutually_exclusive_pipeline_statuses.MISSING.count | 0 | 583 |  |
| additional_protocol_accounting.mutually_exclusive_pipeline_statuses.MISSING.rate | 0.0 | 583 |  |
| additional_protocol_accounting.mutually_exclusive_pipeline_statuses.MISSING_RECORD.count | 0 | 583 |  |
| additional_protocol_accounting.mutually_exclusive_pipeline_statuses.MISSING_RECORD.rate | 0.0 | 583 |  |
| additional_protocol_accounting.mutually_exclusive_pipeline_statuses.OK.count | 504 | 583 |  |
| additional_protocol_accounting.mutually_exclusive_pipeline_statuses.OK.rate | 0.8644939965694682 | 583 |  |
| additional_protocol_accounting.mutually_exclusive_pipeline_statuses.PROVIDER_ERROR.count | 0 | 583 |  |
| additional_protocol_accounting.mutually_exclusive_pipeline_statuses.PROVIDER_ERROR.rate | 0.0 | 583 |  |
| additional_protocol_accounting.mutually_exclusive_pipeline_statuses.TRUNCATED.count | 0 | 583 |  |
| additional_protocol_accounting.mutually_exclusive_pipeline_statuses.TRUNCATED.rate | 0.0 | 583 |  |
| additional_protocol_accounting.mutually_exclusive_pipeline_statuses.UNPARSED.count | 79 | 583 |  |
| additional_protocol_accounting.mutually_exclusive_pipeline_statuses.UNPARSED.rate | 0.13550600343053174 | 583 |  |
| additional_protocol_accounting.timeout_final_answer_questions | 0 | 583 |  |
| additional_protocol_accounting.timeout_policy | Timeout is a subtype of final Answer error/unknown, not an additional mutually exclusive status | 583 |  |
| additional_protocol_accounting.pipeline_unknown_before_answer_questions | 0 | 583 |  |
| additional_protocol_accounting.full_auxiliary_output_contract_pass_rate.value | NA | 583 | Native TH short-answer protocol declares no auxiliary output contract |
| additional_protocol_accounting.full_auxiliary_output_contract_pass_rate.reason | Native TH short-answer protocol declares no auxiliary output contract | 583 | Native TH short-answer protocol declares no auxiliary output contract |
| additional_protocol_accounting.delivered_unique_document_count.observed_questions | 583 | 583 |  |
| additional_protocol_accounting.delivered_unique_document_count.unit | documents | 583 |  |
| additional_protocol_accounting.delivered_unique_document_count.mean | 11.680960548885077 | 583 |  |
| additional_protocol_accounting.delivered_unique_document_count.min | 2 | 583 |  |
| additional_protocol_accounting.delivered_unique_document_count.max | 24 | 583 |  |
| additional_protocol_accounting.delivered_unique_document_count.P50 | 11.0 | 583 |  |
| additional_protocol_accounting.delivered_unique_document_count.P95 | 18.0 | 583 |  |
| additional_protocol_accounting.delivered_unique_document_count.quantile_method | linear interpolation at (n-1)*q | 583 |  |
| additional_protocol_accounting.native_unique_document_count.observed_questions | 583 | 583 |  |
| additional_protocol_accounting.native_unique_document_count.unit | documents | 583 |  |
| additional_protocol_accounting.native_unique_document_count.mean | 11.680960548885077 | 583 |  |
| additional_protocol_accounting.native_unique_document_count.min | 2 | 583 |  |
| additional_protocol_accounting.native_unique_document_count.max | 24 | 583 |  |
| additional_protocol_accounting.native_unique_document_count.P50 | 11.0 | 583 |  |
| additional_protocol_accounting.native_unique_document_count.P95 | 18.0 | 583 |  |
| additional_protocol_accounting.native_unique_document_count.quantile_method | linear interpolation at (n-1)*q | 583 |  |
| additional_protocol_accounting.capacity_measurements.returned_K1_edges.observed_questions | 583 | 583 |  |
| additional_protocol_accounting.capacity_measurements.returned_K1_edges.unit | edges | 583 |  |
| additional_protocol_accounting.capacity_measurements.returned_K1_edges.mean | 29.785591766723844 | 583 |  |
| additional_protocol_accounting.capacity_measurements.returned_K1_edges.min | 14 | 583 |  |
| additional_protocol_accounting.capacity_measurements.returned_K1_edges.max | 30 | 583 |  |
| additional_protocol_accounting.capacity_measurements.returned_K1_edges.P50 | 30.0 | 583 |  |
| additional_protocol_accounting.capacity_measurements.returned_K1_edges.P95 | 30.0 | 583 |  |
| additional_protocol_accounting.capacity_measurements.returned_K1_edges.quantile_method | linear interpolation at (n-1)*q | 583 |  |
| additional_protocol_accounting.capacity_measurements.pre_filter_faiss_candidates_across_logged_searches.observed_questions | 583 | 583 |  |
| additional_protocol_accounting.capacity_measurements.pre_filter_faiss_candidates_across_logged_searches.unit | FAISS candidate entries | 583 |  |
| additional_protocol_accounting.capacity_measurements.pre_filter_faiss_candidates_across_logged_searches.mean | 150.0 | 583 |  |
| additional_protocol_accounting.capacity_measurements.pre_filter_faiss_candidates_across_logged_searches.min | 150 | 583 |  |
| additional_protocol_accounting.capacity_measurements.pre_filter_faiss_candidates_across_logged_searches.max | 150 | 583 |  |
| additional_protocol_accounting.capacity_measurements.pre_filter_faiss_candidates_across_logged_searches.P50 | 150.0 | 583 |  |
| additional_protocol_accounting.capacity_measurements.pre_filter_faiss_candidates_across_logged_searches.P95 | 150.0 | 583 |  |
| additional_protocol_accounting.capacity_measurements.pre_filter_faiss_candidates_across_logged_searches.quantile_method | linear interpolation at (n-1)*q | 583 |  |
| additional_protocol_accounting.capacity_measurements.delivered_raw_fragment_count.observed_questions | 583 | 583 |  |
| additional_protocol_accounting.capacity_measurements.delivered_raw_fragment_count.unit | fragments | 583 |  |
| additional_protocol_accounting.capacity_measurements.delivered_raw_fragment_count.mean | 34.76672384219554 | 583 |  |
| additional_protocol_accounting.capacity_measurements.delivered_raw_fragment_count.min | 19 | 583 |  |
| additional_protocol_accounting.capacity_measurements.delivered_raw_fragment_count.max | 35 | 583 |  |
| additional_protocol_accounting.capacity_measurements.delivered_raw_fragment_count.P50 | 35.0 | 583 |  |
| additional_protocol_accounting.capacity_measurements.delivered_raw_fragment_count.P95 | 35.0 | 583 |  |
| additional_protocol_accounting.capacity_measurements.delivered_raw_fragment_count.quantile_method | linear interpolation at (n-1)*q | 583 |  |
| additional_protocol_accounting.capacity_measurements.evidence_proxy_tokens.observed_questions | 583 | 583 |  |
| additional_protocol_accounting.capacity_measurements.evidence_proxy_tokens.unit | o200k_base proxy tokens | 583 |  |
| additional_protocol_accounting.capacity_measurements.evidence_proxy_tokens.mean | 11159.152658662093 | 583 |  |
| additional_protocol_accounting.capacity_measurements.evidence_proxy_tokens.min | 7677 | 583 |  |
| additional_protocol_accounting.capacity_measurements.evidence_proxy_tokens.max | 15642 | 583 |  |
| additional_protocol_accounting.capacity_measurements.evidence_proxy_tokens.P50 | 11052.0 | 583 |  |
| additional_protocol_accounting.capacity_measurements.evidence_proxy_tokens.P95 | 14306.199999999999 | 583 |  |
| additional_protocol_accounting.capacity_measurements.evidence_proxy_tokens.quantile_method | linear interpolation at (n-1)*q | 583 |  |
| additional_protocol_accounting.capacity_measurements.request_body_proxy_tokens.observed_questions | 583 | 583 |  |
| additional_protocol_accounting.capacity_measurements.request_body_proxy_tokens.unit | o200k_base JSON proxy tokens | 583 |  |
| additional_protocol_accounting.capacity_measurements.request_body_proxy_tokens.mean | 11391.404802744426 | 583 |  |
| additional_protocol_accounting.capacity_measurements.request_body_proxy_tokens.min | 7899 | 583 |  |
| additional_protocol_accounting.capacity_measurements.request_body_proxy_tokens.max | 15841 | 583 |  |
| additional_protocol_accounting.capacity_measurements.request_body_proxy_tokens.P50 | 11278.0 | 583 |  |
| additional_protocol_accounting.capacity_measurements.request_body_proxy_tokens.P95 | 14537.699999999999 | 583 |  |
| additional_protocol_accounting.capacity_measurements.request_body_proxy_tokens.quantile_method | linear interpolation at (n-1)*q | 583 |  |
| additional_protocol_accounting.answer_provider_input_tokens_per_observed_logical_position.observed_questions | 583 | 583 |  |
| additional_protocol_accounting.answer_provider_input_tokens_per_observed_logical_position.unit | provider tokens | 583 |  |
| additional_protocol_accounting.answer_provider_input_tokens_per_observed_logical_position.mean | 14227.83190394511 | 583 |  |
| additional_protocol_accounting.answer_provider_input_tokens_per_observed_logical_position.min | 7680 | 583 |  |
| additional_protocol_accounting.answer_provider_input_tokens_per_observed_logical_position.max | 33741 | 583 |  |
| additional_protocol_accounting.answer_provider_input_tokens_per_observed_logical_position.P50 | 12455.0 | 583 |  |
| additional_protocol_accounting.answer_provider_input_tokens_per_observed_logical_position.P95 | 29269.6 | 583 |  |
| additional_protocol_accounting.answer_provider_input_tokens_per_observed_logical_position.quantile_method | linear interpolation at (n-1)*q | 583 |  |
| additional_protocol_accounting.source_document_deduplication | First occurrence per exact URL/original corpus index; no capacity-drop charge | 583 |  |
| additional_protocol_accounting.broad_graph_neighbor_association_coverage.value | NA | 583 | No separately audited ranking of unrendered graph-neighbor document associations |
| additional_protocol_accounting.broad_graph_neighbor_association_coverage.reason | No separately audited ranking of unrendered graph-neighbor document associations | 583 | No separately audited ranking of unrendered graph-neighbor document associations |
| additional_protocol_accounting.new_build_model_sends | 0 | 583 |  |
| additional_protocol_accounting.evaluation_model_api_calls | 0 | 583 |  |
| scope.semantic_chain_TCA_sentence_precision_f1 | NA without independent labels; see each metric reason | 583 |  |
| scope.fees | Provider-observed only; missing price/cost receipts remain NA | 583 |  |
| scope.build_cost | Historical shared build counted separately from newly sent online requests | 583 |  |
| scope.failed_answers | Retained in 583 denominator; retrieval metrics use stated valid denominators | 583 |  |
| scope.full_run_walltime | protocol_timings.json and run.out; final Slurm walltime is available after job exit | 583 |  |
| phase_wall_times_observed_before_report.stages | [{"stage": "import_v3_graph", "wall_seconds": 0.4265090189874172, "includes_waiting": true}, {"stage": "answer_generation_short", "wall_seconds": 4198.053369379952, "includes_waiting": true}, {"stage": "answer_generation_contract", "wall_seconds": 8.233586443006061, "includes_waiting": true}, {"stage": "freeze_without_gold", "wall_seconds": 16.785679274005815, "includes_waiting": true}, {"stage": "native_evaluation_f1", "wall_seconds": 8.382879185955971, "includes_waiting": true}] | 583 |  |
| phase_wall_times_observed_before_report.driver_elapsed_seconds | 4231.93980818009 | 583 |  |
| experiment_plan.profile | Temporal583-GoldDocUnion305-v3 | 583 |  |
| experiment_plan.manifest_sha256 | 12d95cb2bbc2701893432d4ba7d4c8db88c46e000abb0a286a479fdb7f859b34 | 583 |  |
| experiment_plan.scope_manifest_sha256 | a6fd1194389d2f1481052f6f5593af4e94c7c0d51e779139523d143d58e631db | 583 |  |
| experiment_plan.prepared_input_receipt.profile | Temporal583-GoldDocUnion305-v3 | 583 |  |
| experiment_plan.prepared_input_receipt.documents | 305 | 583 |  |
| experiment_plan.prepared_input_receipt.windows | 381 | 583 |  |
| experiment_plan.prepared_input_receipt.questions | 583 | 583 |  |
| experiment_plan.prepared_input_receipt.sha256.corpus_305.jsonl | d19686eda5c9b1946132040ce6328ecef6ac0cfd6c8370cda51bb002a73780d4 | 583 |  |
| experiment_plan.prepared_input_receipt.sha256.windows_381.jsonl | 85b278209cfcb1136e78050b7294c2fed783a93bf38f6d6dcb838cc1beadede1 | 583 |  |
| experiment_plan.prepared_input_receipt.sha256.questions_583.jsonl | 1eb58e0e05621e65b8216fa3a164448cc422d134f88fbe90e2b163935cf9eaa2 | 583 |  |
| experiment_plan.prepared_input_receipt.scope_manifest_sha256 | a6fd1194389d2f1481052f6f5593af4e94c7c0d51e779139523d143d58e631db | 583 |  |
| experiment_plan.documents | 305 | 583 |  |
| experiment_plan.windows | 381 | 583 |  |
| experiment_plan.questions | 583 | 583 |  |
| experiment_plan.question_ids_sha256 | 1eb58e0e05621e65b8216fa3a164448cc422d134f88fbe90e2b163935cf9eaa2 | 583 |  |
| experiment_plan.successful_chunks | 381 | 583 |  |
| experiment_plan.shared_graph_status | COMPLETE | 583 |  |
| experiment_plan.build_scope_receipt.profile | Temporal583-GoldDocUnion305-v3 | 583 |  |
| experiment_plan.build_scope_receipt.status | PASS | 583 |  |
| experiment_plan.build_scope_receipt.windows | 381 | 583 |  |
| experiment_plan.build_scope_receipt.documents | 305 | 583 |  |
| experiment_plan.build_scope_receipt.export_sha256 | e902b1f811e44fb04b1409cd2a7ae8871ba75c3781c3a150db583990a43f027c | 583 |  |
| experiment_plan.index_scope_receipt.profile | Temporal583-GoldDocUnion305-v3 | 583 |  |
| experiment_plan.index_scope_receipt.status | PASS | 583 |  |
| experiment_plan.index_scope_receipt.windows | 381 | 583 |  |
| experiment_plan.index_scope_receipt.documents | 305 | 583 |  |
| experiment_plan.index_scope_receipt.export_sha256 | e902b1f811e44fb04b1409cd2a7ae8871ba75c3781c3a150db583990a43f027c | 583 |  |
| experiment_plan.graph_and_index_rebuilt_for_qa | False | 583 |  |
| experiment_plan.answer_cache_from_prior_runs_imported | False | 583 |  |
| experiment_plan.build_model_mix.glm-5.3-flash | 721 | 583 |  |
| experiment_plan.build_model_mix.gpt-5.6-terra | 1 | 583 |  |
| experiment_plan.build_model_mix.reused_historical_flash_windows | 31 | 583 |  |
| experiment_plan.scoring_rules_sha256 | 7d96f64aa1822e2c083f4d5ab6e7054ea029d40f18ccba46590811c4b43a2dab | 583 |  |
| experiment_plan.scoring_reference_sha256 | d6d781f2a451eeb0d7d3a5418b6fbe78aa6b047804281b47e7230295016bc788 | 583 |  |
| experiment_plan.online_capacity_check | PASS_LOCAL_CONFIGURATION_ONLY | 583 |  |
| experiment_plan.run_id | TH-RAG_Temporal583_GoldDocUnion305_v3_QA_20261129_172810_job390726 | 583 |  |
| experiment_plan.slurm_job_id | 390726 | 583 |  |
| experiment_plan.started_at | 2026-11-29T17:28:37.969471+08:00 | 583 |  |
| experiment_plan.phase_order | ["import_v3_graph", "answer_generation_short", "answer_generation_contract", "freeze_without_gold", "native_evaluation_f1", "v3_protocol_score", "report"] | 583 |  |
| experiment_plan.answer_model | gpt-5.6-terra | 583 |  |
| experiment_plan.answer_model_role | ONLINE | 583 |  |
| experiment_plan.question_input | /data/user/hd53286/jx/datasets/temporal583/v3/questions_583.jsonl | 583 |  |
| experiment_plan.document_input | /data/user/hd53286/jx/datasets/temporal583/v3/corpus_305.jsonl | 583 |  |
| experiment_plan.protocol_score_api_calls | 0 | 583 |  |

逐题数据：per_question_scores.csv、predictions_frozen.jsonl、retrieval_delivery_metrics.json。
解析争议及修复：review_cases.csv。原生分数：results_raw.json。
评分代码与协议：scoring_code/。完整阶段时长：运行目录 protocol_timings.json。
本报告与全部评估产物的哈希见 protocol_report_manifest.json。
