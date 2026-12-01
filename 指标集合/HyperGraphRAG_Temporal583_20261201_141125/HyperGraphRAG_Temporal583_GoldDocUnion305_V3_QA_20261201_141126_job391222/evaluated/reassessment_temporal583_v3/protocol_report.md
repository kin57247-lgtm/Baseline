# HyperGraphRAG Temporal583 协议评估报告

固定答案分母：583。离线评分模型调用：0。

图版本：/data/user/hd53286/jx/HyperGraphRAG/output/HyperGraphRAG_Temporal583_GoldDocUnion305_V3_Graph/versions/HyperGraphRAG_Temporal583_GoldDocUnion305_V3_GPTMerge_20261129_172955_job390745

Native文档排名及缺独立标注的语义/时间约束指标按协议记NA；NA不作为0分。

比率使用0–1；时延和墙钟耗时使用秒。逐题记录保存在JSON/CSV，本文展示全部汇总字段。

## 答案主指标

| 指标 | 值 | 分母 | 原因/说明 |
|---|---|---|---|
| exact_match | 0.543739 | 583 |  |
| token_precision | 0.547341 | 583 |  |
| token_recall | 0.552316 | 583 |  |
| token_f1 | 0.548742 | 583 |  |
| contains_gold_accuracy | 0.552316 | 583 |  |

## 答案状态、原字符串对照及诊断

| 指标 | 值 | 分母 | 原因/说明 |
|---|---|---|---|
| denominator | 583 | 583 |  |
| primary_metric | exact_match | 583 |  |
| raw_scoring_string_fixed_583.exact_match | 0.000000 | 583 |  |
| raw_scoring_string_fixed_583.token_precision | 0.001981 | 583 |  |
| raw_scoring_string_fixed_583.token_recall | 0.075758 | 583 |  |
| raw_scoring_string_fixed_583.token_f1 | 0.003829 | 583 |  |
| raw_scoring_string_fixed_583.contains_gold_accuracy | 0.763293 | 583 |  |
| reference_metric_functions.source | /data/user/hd53286/jx/TH-RAG/evaluate/judge_F1.py | 583 |  |
| reference_metric_functions.source_sha256 | 77f67c08a75a675a238c9edf1ff7ccab9b24aea83e1906d01e81aa0fa4ddba04 | 583 |  |
| reference_metric_functions.functions_ast_sha256 | 410419a86381831b27e174ea42e0a305b1fa20f33ff8ee2f62458a16835118f1 | 583 |  |
| reference_metric_functions.loading | Only normalize and compute_metrics AST nodes; no config, client or pipeline import | 583 |  |
| original_statuses.OK | 583 | 583 |  |
| statuses.OK | 583 | 583 |  |
| counts.parsed | 583 | 583 |  |
| counts.recovered | 0 | 583 |  |
| counts.original_format_pass | 583 | 583 |  |
| counts.abstention | 205 | 583 |  |
| counts.all_parts_abstained | 202 | 583 |  |
| counts.answer_provider_error_or_unknown | 0 | 583 |  |
| counts.answer_timeouts | 0 | 583 |  |
| counts.original_completed_answers | 583 | 583 |  |
| counts.unparsed | 0 | 583 |  |
| counts.em_correct | 317 | 583 |  |
| counts.unavailable_or_unparsed | 0 | 583 |  |
| format_pass_rate | 1.000000 | 583 |  |
| original_format_pass_rate | 1.000000 | 583 |  |
| zero_call_format_recovery_rate | 0.000000 | 583 |  |
| abstention_rate | 0.351630 | 583 |  |
| abstention_rate_among_parsed | 0.351630 | 583 |  |
| answer_call_failure_rate | 0.000000 | 583 |  |
| parsed_subset_diagnostic.denominator | 583 | 583 |  |
| parsed_subset_diagnostic.exact_match | 0.543739 | 583 |  |
| parsed_subset_diagnostic.token_precision | 0.547341 | 583 |  |
| parsed_subset_diagnostic.token_recall | 0.552316 | 583 |  |
| parsed_subset_diagnostic.token_f1 | 0.548742 | 583 |  |
| parsed_subset_diagnostic.contains_gold_accuracy | 0.552316 | 583 |  |
| macro_class_f1_diagnostic.selection | Single-part boolean or explicit-label protocol, frozen before Gold | 560 |  |
| macro_class_f1_diagnostic.denominator | 560 | 560 |  |
| macro_class_f1_diagnostic.gold_outside_declared_options_question_ids[0] | 1102 | 560 |  |
| macro_class_f1_diagnostic.gold_outside_declared_options_question_ids[1] | 1542 | 560 |  |
| macro_class_f1_diagnostic.gold_outside_declared_options_question_ids[2] | 1873 | 560 |  |
| macro_class_f1_diagnostic.gold_outside_declared_options_question_ids[3] | 2123 | 560 |  |
| macro_class_f1_diagnostic.gold_outside_declared_options_question_ids[4] | 2136 | 560 |  |
| macro_class_f1_diagnostic.confusion_matrix.agree.agree | 2 | 560 |  |
| macro_class_f1_diagnostic.confusion_matrix.agreement.agreement | 7 | 560 |  |
| macro_class_f1_diagnostic.confusion_matrix.before.insufficient evidence | 2 | 560 |  |
| macro_class_f1_diagnostic.confusion_matrix.change.change | 1 | 560 |  |
| macro_class_f1_diagnostic.confusion_matrix.consistency.consistency | 1 | 560 |  |
| macro_class_f1_diagnostic.confusion_matrix.consistent.consistent | 22 | 560 |  |
| macro_class_f1_diagnostic.confusion_matrix.consistent.insufficient evidence | 6 | 560 |  |
| macro_class_f1_diagnostic.confusion_matrix.inconsistent.consistent | 1 | 560 |  |
| macro_class_f1_diagnostic.confusion_matrix.larger.larger | 1 | 560 |  |
| macro_class_f1_diagnostic.confusion_matrix.no.insufficient evidence | 93 | 560 |  |
| macro_class_f1_diagnostic.confusion_matrix.no.yes | 42 | 560 |  |
| macro_class_f1_diagnostic.confusion_matrix.no.no | 115 | 560 |  |
| macro_class_f1_diagnostic.confusion_matrix.smaller.smaller | 1 | 560 |  |
| macro_class_f1_diagnostic.confusion_matrix.unsuccessful.unsuccessful | 1 | 560 |  |
| macro_class_f1_diagnostic.confusion_matrix.yes.yes | 161 | 560 |  |
| macro_class_f1_diagnostic.confusion_matrix.yes.insufficient evidence | 96 | 560 |  |
| macro_class_f1_diagnostic.confusion_matrix.yes.no | 8 | 560 |  |
| macro_class_f1_diagnostic.per_class.agree.support | 2 | 560 |  |
| macro_class_f1_diagnostic.per_class.agree.TP | 2 | 560 |  |
| macro_class_f1_diagnostic.per_class.agree.FP | 0 | 560 |  |
| macro_class_f1_diagnostic.per_class.agree.FN | 0 | 560 |  |
| macro_class_f1_diagnostic.per_class.agree.precision | 1.000000 | 560 |  |
| macro_class_f1_diagnostic.per_class.agree.recall | 1.000000 | 560 |  |
| macro_class_f1_diagnostic.per_class.agree.f1 | 1.000000 | 560 |  |
| macro_class_f1_diagnostic.per_class.agreement.support | 7 | 560 |  |
| macro_class_f1_diagnostic.per_class.agreement.TP | 7 | 560 |  |
| macro_class_f1_diagnostic.per_class.agreement.FP | 0 | 560 |  |
| macro_class_f1_diagnostic.per_class.agreement.FN | 0 | 560 |  |
| macro_class_f1_diagnostic.per_class.agreement.precision | 1.000000 | 560 |  |
| macro_class_f1_diagnostic.per_class.agreement.recall | 1.000000 | 560 |  |
| macro_class_f1_diagnostic.per_class.agreement.f1 | 1.000000 | 560 |  |
| macro_class_f1_diagnostic.per_class.before.support | 2 | 560 |  |
| macro_class_f1_diagnostic.per_class.before.TP | 0 | 560 |  |
| macro_class_f1_diagnostic.per_class.before.FP | 0 | 560 |  |
| macro_class_f1_diagnostic.per_class.before.FN | 2 | 560 |  |
| macro_class_f1_diagnostic.per_class.before.precision | 0.000000 | 560 |  |
| macro_class_f1_diagnostic.per_class.before.recall | 0.000000 | 560 |  |
| macro_class_f1_diagnostic.per_class.before.f1 | 0.000000 | 560 |  |
| macro_class_f1_diagnostic.per_class.change.support | 1 | 560 |  |
| macro_class_f1_diagnostic.per_class.change.TP | 1 | 560 |  |
| macro_class_f1_diagnostic.per_class.change.FP | 0 | 560 |  |
| macro_class_f1_diagnostic.per_class.change.FN | 0 | 560 |  |
| macro_class_f1_diagnostic.per_class.change.precision | 1.000000 | 560 |  |
| macro_class_f1_diagnostic.per_class.change.recall | 1.000000 | 560 |  |
| macro_class_f1_diagnostic.per_class.change.f1 | 1.000000 | 560 |  |
| macro_class_f1_diagnostic.per_class.consistency.support | 1 | 560 |  |
| macro_class_f1_diagnostic.per_class.consistency.TP | 1 | 560 |  |
| macro_class_f1_diagnostic.per_class.consistency.FP | 0 | 560 |  |
| macro_class_f1_diagnostic.per_class.consistency.FN | 0 | 560 |  |
| macro_class_f1_diagnostic.per_class.consistency.precision | 1.000000 | 560 |  |
| macro_class_f1_diagnostic.per_class.consistency.recall | 1.000000 | 560 |  |
| macro_class_f1_diagnostic.per_class.consistency.f1 | 1.000000 | 560 |  |
| macro_class_f1_diagnostic.per_class.consistent.support | 28 | 560 |  |
| macro_class_f1_diagnostic.per_class.consistent.TP | 22 | 560 |  |
| macro_class_f1_diagnostic.per_class.consistent.FP | 1 | 560 |  |
| macro_class_f1_diagnostic.per_class.consistent.FN | 6 | 560 |  |
| macro_class_f1_diagnostic.per_class.consistent.precision | 0.956522 | 560 |  |
| macro_class_f1_diagnostic.per_class.consistent.recall | 0.785714 | 560 |  |
| macro_class_f1_diagnostic.per_class.consistent.f1 | 0.862745 | 560 |  |
| macro_class_f1_diagnostic.per_class.inconsistent.support | 1 | 560 |  |
| macro_class_f1_diagnostic.per_class.inconsistent.TP | 0 | 560 |  |
| macro_class_f1_diagnostic.per_class.inconsistent.FP | 0 | 560 |  |
| macro_class_f1_diagnostic.per_class.inconsistent.FN | 1 | 560 |  |
| macro_class_f1_diagnostic.per_class.inconsistent.precision | 0.000000 | 560 |  |
| macro_class_f1_diagnostic.per_class.inconsistent.recall | 0.000000 | 560 |  |
| macro_class_f1_diagnostic.per_class.inconsistent.f1 | 0.000000 | 560 |  |
| macro_class_f1_diagnostic.per_class.larger.support | 1 | 560 |  |
| macro_class_f1_diagnostic.per_class.larger.TP | 1 | 560 |  |
| macro_class_f1_diagnostic.per_class.larger.FP | 0 | 560 |  |
| macro_class_f1_diagnostic.per_class.larger.FN | 0 | 560 |  |
| macro_class_f1_diagnostic.per_class.larger.precision | 1.000000 | 560 |  |
| macro_class_f1_diagnostic.per_class.larger.recall | 1.000000 | 560 |  |
| macro_class_f1_diagnostic.per_class.larger.f1 | 1.000000 | 560 |  |
| macro_class_f1_diagnostic.per_class.no.support | 250 | 560 |  |
| macro_class_f1_diagnostic.per_class.no.TP | 115 | 560 |  |
| macro_class_f1_diagnostic.per_class.no.FP | 8 | 560 |  |
| macro_class_f1_diagnostic.per_class.no.FN | 135 | 560 |  |
| macro_class_f1_diagnostic.per_class.no.precision | 0.934959 | 560 |  |
| macro_class_f1_diagnostic.per_class.no.recall | 0.460000 | 560 |  |
| macro_class_f1_diagnostic.per_class.no.f1 | 0.616622 | 560 |  |
| macro_class_f1_diagnostic.per_class.smaller.support | 1 | 560 |  |
| macro_class_f1_diagnostic.per_class.smaller.TP | 1 | 560 |  |
| macro_class_f1_diagnostic.per_class.smaller.FP | 0 | 560 |  |
| macro_class_f1_diagnostic.per_class.smaller.FN | 0 | 560 |  |
| macro_class_f1_diagnostic.per_class.smaller.precision | 1.000000 | 560 |  |
| macro_class_f1_diagnostic.per_class.smaller.recall | 1.000000 | 560 |  |
| macro_class_f1_diagnostic.per_class.smaller.f1 | 1.000000 | 560 |  |
| macro_class_f1_diagnostic.per_class.unsuccessful.support | 1 | 560 |  |
| macro_class_f1_diagnostic.per_class.unsuccessful.TP | 1 | 560 |  |
| macro_class_f1_diagnostic.per_class.unsuccessful.FP | 0 | 560 |  |
| macro_class_f1_diagnostic.per_class.unsuccessful.FN | 0 | 560 |  |
| macro_class_f1_diagnostic.per_class.unsuccessful.precision | 1.000000 | 560 |  |
| macro_class_f1_diagnostic.per_class.unsuccessful.recall | 1.000000 | 560 |  |
| macro_class_f1_diagnostic.per_class.unsuccessful.f1 | 1.000000 | 560 |  |
| macro_class_f1_diagnostic.per_class.yes.support | 265 | 560 |  |
| macro_class_f1_diagnostic.per_class.yes.TP | 161 | 560 |  |
| macro_class_f1_diagnostic.per_class.yes.FP | 42 | 560 |  |
| macro_class_f1_diagnostic.per_class.yes.FN | 104 | 560 |  |
| macro_class_f1_diagnostic.per_class.yes.precision | 0.793103 | 560 |  |
| macro_class_f1_diagnostic.per_class.yes.recall | 0.607547 | 560 |  |
| macro_class_f1_diagnostic.per_class.yes.f1 | 0.688034 | 560 |  |
| macro_class_f1_diagnostic.macro_class_f1 | 0.763950 | 560 |  |
| macro_class_f1_diagnostic.unparsed_prediction_column | UNPARSED | 560 |  |
| macro_class_f1_diagnostic.not_token_f1 | True | 560 |  |
| raw_fixed_583_comparison_to_archived.exact_match.recalculated | 0.000000 | 583 |  |
| raw_fixed_583_comparison_to_archived.exact_match.archived | NA | 583 |  |
| raw_fixed_583_comparison_to_archived.exact_match.matches | NA | 583 |  |
| raw_fixed_583_comparison_to_archived.token_precision.recalculated | 0.001981 | 583 |  |
| raw_fixed_583_comparison_to_archived.token_precision.archived | NA | 583 |  |
| raw_fixed_583_comparison_to_archived.token_precision.matches | NA | 583 |  |
| raw_fixed_583_comparison_to_archived.token_recall.recalculated | 0.075758 | 583 |  |
| raw_fixed_583_comparison_to_archived.token_recall.archived | NA | 583 |  |
| raw_fixed_583_comparison_to_archived.token_recall.matches | NA | 583 |  |
| raw_fixed_583_comparison_to_archived.token_f1.recalculated | 0.003829 | 583 |  |
| raw_fixed_583_comparison_to_archived.token_f1.archived | NA | 583 |  |
| raw_fixed_583_comparison_to_archived.token_f1.matches | NA | 583 |  |
| raw_fixed_583_comparison_to_archived.contains_gold_accuracy.recalculated | 0.763293 | 583 |  |
| raw_fixed_583_comparison_to_archived.contains_gold_accuracy.archived | NA | 583 |  |
| raw_fixed_583_comparison_to_archived.contains_gold_accuracy.matches | NA | 583 |  |
| protocol_id | thrag_temporal583_golddocunion305_v3 | 583 |  |
| freeze_manifest_sha256 | 28ff3b646f8a0029ad2d2e560dd4f31bc7fb4ea29bfd2843760c5883570e52d2 | 583 |  |
| raw_scores_file | results_raw.json | 583 |  |
| real_model_api_calls | 0 | 583 |  |

## 文档检索与字面证据覆盖

| 指标 | 值 | 分母 | 原因/说明 |
|---|---|---|---|
| questions | 583 |  |  |
| K[0] | 5 |  |  |
| K[1] | 10 |  |  |
| K[2] | 20 |  |  |
| ranking_unit | Unique official original documents, first occurrence order |  |  |
| Native_definition | NA: native entity/hyperedge rankings are logged, but broad graph lineage is not invented as a ranked document list |  |  |
| Delivered_definition | Unique documents in actual native source-table content order, verified by lossless source-cell decode/render and Answer request match |  |  |
| MRR_scope | Full available document order, not separately truncated at K; optional diagnostic |  |  |
| metrics.Native_P@5.value | NA | 0 |  |
| metrics.Native_P@5.valid_denominator | 0 | 0 |  |
| metrics.Native_P@5.NA_questions | 583 | 0 |  |
| metrics.Native_R@5.value | NA | 0 |  |
| metrics.Native_R@5.valid_denominator | 0 | 0 |  |
| metrics.Native_R@5.NA_questions | 583 | 0 |  |
| metrics.Native_nDCG@5.value | NA | 0 |  |
| metrics.Native_nDCG@5.valid_denominator | 0 | 0 |  |
| metrics.Native_nDCG@5.NA_questions | 583 | 0 |  |
| metrics.Native_AllDoc@5.value | NA | 0 |  |
| metrics.Native_AllDoc@5.valid_denominator | 0 | 0 |  |
| metrics.Native_AllDoc@5.NA_questions | 583 | 0 |  |
| metrics.Native_P@10.value | NA | 0 |  |
| metrics.Native_P@10.valid_denominator | 0 | 0 |  |
| metrics.Native_P@10.NA_questions | 583 | 0 |  |
| metrics.Native_R@10.value | NA | 0 |  |
| metrics.Native_R@10.valid_denominator | 0 | 0 |  |
| metrics.Native_R@10.NA_questions | 583 | 0 |  |
| metrics.Native_nDCG@10.value | NA | 0 |  |
| metrics.Native_nDCG@10.valid_denominator | 0 | 0 |  |
| metrics.Native_nDCG@10.NA_questions | 583 | 0 |  |
| metrics.Native_AllDoc@10.value | NA | 0 |  |
| metrics.Native_AllDoc@10.valid_denominator | 0 | 0 |  |
| metrics.Native_AllDoc@10.NA_questions | 583 | 0 |  |
| metrics.Native_P@20.value | NA | 0 |  |
| metrics.Native_P@20.valid_denominator | 0 | 0 |  |
| metrics.Native_P@20.NA_questions | 583 | 0 |  |
| metrics.Native_R@20.value | NA | 0 |  |
| metrics.Native_R@20.valid_denominator | 0 | 0 |  |
| metrics.Native_R@20.NA_questions | 583 | 0 |  |
| metrics.Native_nDCG@20.value | NA | 0 |  |
| metrics.Native_nDCG@20.valid_denominator | 0 | 0 |  |
| metrics.Native_nDCG@20.NA_questions | 583 | 0 |  |
| metrics.Native_AllDoc@20.value | NA | 0 |  |
| metrics.Native_AllDoc@20.valid_denominator | 0 | 0 |  |
| metrics.Native_AllDoc@20.NA_questions | 583 | 0 |  |
| metrics.Delivered_P@5.value | 0.228816 | 583 |  |
| metrics.Delivered_P@5.valid_denominator | 583 | 583 |  |
| metrics.Delivered_P@5.NA_questions | 0 | 583 |  |
| metrics.Delivered_R@5.value | 0.493139 | 583 |  |
| metrics.Delivered_R@5.valid_denominator | 583 | 583 |  |
| metrics.Delivered_R@5.NA_questions | 0 | 583 |  |
| metrics.Delivered_nDCG@5.value | 0.496705 | 583 |  |
| metrics.Delivered_nDCG@5.valid_denominator | 583 | 583 |  |
| metrics.Delivered_nDCG@5.NA_questions | 0 | 583 |  |
| metrics.Delivered_AllDoc@5.value | 0.209262 | 583 |  |
| metrics.Delivered_AllDoc@5.valid_denominator | 583 | 583 |  |
| metrics.Delivered_AllDoc@5.NA_questions | 0 | 583 |  |
| metrics.Delivered_P@10.value | 0.114408 | 583 |  |
| metrics.Delivered_P@10.valid_denominator | 583 | 583 |  |
| metrics.Delivered_P@10.NA_questions | 0 | 583 |  |
| metrics.Delivered_R@10.value | 0.493139 | 583 |  |
| metrics.Delivered_R@10.valid_denominator | 583 | 583 |  |
| metrics.Delivered_R@10.NA_questions | 0 | 583 |  |
| metrics.Delivered_nDCG@10.value | 0.496705 | 583 |  |
| metrics.Delivered_nDCG@10.valid_denominator | 583 | 583 |  |
| metrics.Delivered_nDCG@10.NA_questions | 0 | 583 |  |
| metrics.Delivered_AllDoc@10.value | 0.209262 | 583 |  |
| metrics.Delivered_AllDoc@10.valid_denominator | 583 | 583 |  |
| metrics.Delivered_AllDoc@10.NA_questions | 0 | 583 |  |
| metrics.Delivered_P@20.value | 0.057204 | 583 |  |
| metrics.Delivered_P@20.valid_denominator | 583 | 583 |  |
| metrics.Delivered_P@20.NA_questions | 0 | 583 |  |
| metrics.Delivered_R@20.value | 0.493139 | 583 |  |
| metrics.Delivered_R@20.valid_denominator | 583 | 583 |  |
| metrics.Delivered_R@20.NA_questions | 0 | 583 |  |
| metrics.Delivered_nDCG@20.value | 0.496705 | 583 |  |
| metrics.Delivered_nDCG@20.valid_denominator | 583 | 583 |  |
| metrics.Delivered_nDCG@20.NA_questions | 0 | 583 |  |
| metrics.Delivered_AllDoc@20.value | 0.209262 | 583 |  |
| metrics.Delivered_AllDoc@20.valid_denominator | 583 | 583 |  |
| metrics.Delivered_AllDoc@20.NA_questions | 0 | 583 |  |
| metrics.Native_MRR.value | NA | 0 |  |
| metrics.Native_MRR.valid_denominator | 0 | 0 |  |
| metrics.Native_MRR.NA_questions | 583 | 0 |  |
| metrics.Delivered_MRR.value | 0.661578 | 583 |  |
| metrics.Delivered_MRR.valid_denominator | 583 | 583 |  |
| metrics.Delivered_MRR.NA_questions | 0 | 583 |  |
| metrics.Delivered_document_P.value | 0.461893 | 583 |  |
| metrics.Delivered_document_P.valid_denominator | 583 | 583 |  |
| metrics.Delivered_document_P.NA_questions | 0 | 583 |  |
| metrics.Delivered_document_R.value | 0.493139 | 583 |  |
| metrics.Delivered_document_R.valid_denominator | 583 | 583 |  |
| metrics.Delivered_document_R.NA_questions | 0 | 583 |  |
| metrics.Delivered_document_F1.value | 0.457878 | 583 |  |
| metrics.Delivered_document_F1.valid_denominator | 583 | 583 |  |
| metrics.Delivered_document_F1.NA_questions | 0 | 583 |  |
| metrics.AllDoc_delivered.value | 0.209262 | 583 |  |
| metrics.AllDoc_delivered.valid_denominator | 583 | 583 |  |
| metrics.AllDoc_delivered.NA_questions | 0 | 583 |  |
| metrics.literal_fact_recall.value | 0.479131 | 583 |  |
| metrics.literal_fact_recall.valid_denominator | 583 | 583 |  |
| metrics.literal_fact_recall.NA_questions | 0 | 583 |  |
| metrics.AllLiteralFact_delivered.value | 0.202401 | 583 |  |
| metrics.AllLiteralFact_delivered.valid_denominator | 583 | 583 |  |
| metrics.AllLiteralFact_delivered.NA_questions | 0 | 583 |  |
| metrics.literal_fact_recall_whitespace_normalized.value | 0.479131 | 583 |  |
| metrics.literal_fact_recall_whitespace_normalized.valid_denominator | 583 | 583 |  |
| metrics.literal_fact_recall_whitespace_normalized.NA_questions | 0 | 583 |  |
| metrics.AllLiteralFact_delivered_whitespace_normalized.value | 0.202401 | 583 |  |
| metrics.AllLiteralFact_delivered_whitespace_normalized.valid_denominator | 583 | 583 |  |
| metrics.AllLiteralFact_delivered_whitespace_normalized.NA_questions | 0 | 583 |  |
| fixed_583_cohort_coverage.Native_P@5.valid_questions | 0 |  |  |
| fixed_583_cohort_coverage.Native_P@5.fraction_of_fixed_583 | 0.000000 |  |  |
| fixed_583_cohort_coverage.Native_P@5.unverifiable_questions | 583 |  |  |
| fixed_583_cohort_coverage.Native_R@5.valid_questions | 0 |  |  |
| fixed_583_cohort_coverage.Native_R@5.fraction_of_fixed_583 | 0.000000 |  |  |
| fixed_583_cohort_coverage.Native_R@5.unverifiable_questions | 583 |  |  |
| fixed_583_cohort_coverage.Native_nDCG@5.valid_questions | 0 |  |  |
| fixed_583_cohort_coverage.Native_nDCG@5.fraction_of_fixed_583 | 0.000000 |  |  |
| fixed_583_cohort_coverage.Native_nDCG@5.unverifiable_questions | 583 |  |  |
| fixed_583_cohort_coverage.Native_AllDoc@5.valid_questions | 0 |  |  |
| fixed_583_cohort_coverage.Native_AllDoc@5.fraction_of_fixed_583 | 0.000000 |  |  |
| fixed_583_cohort_coverage.Native_AllDoc@5.unverifiable_questions | 583 |  |  |
| fixed_583_cohort_coverage.Native_P@10.valid_questions | 0 |  |  |
| fixed_583_cohort_coverage.Native_P@10.fraction_of_fixed_583 | 0.000000 |  |  |
| fixed_583_cohort_coverage.Native_P@10.unverifiable_questions | 583 |  |  |
| fixed_583_cohort_coverage.Native_R@10.valid_questions | 0 |  |  |
| fixed_583_cohort_coverage.Native_R@10.fraction_of_fixed_583 | 0.000000 |  |  |
| fixed_583_cohort_coverage.Native_R@10.unverifiable_questions | 583 |  |  |
| fixed_583_cohort_coverage.Native_nDCG@10.valid_questions | 0 |  |  |
| fixed_583_cohort_coverage.Native_nDCG@10.fraction_of_fixed_583 | 0.000000 |  |  |
| fixed_583_cohort_coverage.Native_nDCG@10.unverifiable_questions | 583 |  |  |
| fixed_583_cohort_coverage.Native_AllDoc@10.valid_questions | 0 |  |  |
| fixed_583_cohort_coverage.Native_AllDoc@10.fraction_of_fixed_583 | 0.000000 |  |  |
| fixed_583_cohort_coverage.Native_AllDoc@10.unverifiable_questions | 583 |  |  |
| fixed_583_cohort_coverage.Native_P@20.valid_questions | 0 |  |  |
| fixed_583_cohort_coverage.Native_P@20.fraction_of_fixed_583 | 0.000000 |  |  |
| fixed_583_cohort_coverage.Native_P@20.unverifiable_questions | 583 |  |  |
| fixed_583_cohort_coverage.Native_R@20.valid_questions | 0 |  |  |
| fixed_583_cohort_coverage.Native_R@20.fraction_of_fixed_583 | 0.000000 |  |  |
| fixed_583_cohort_coverage.Native_R@20.unverifiable_questions | 583 |  |  |
| fixed_583_cohort_coverage.Native_nDCG@20.valid_questions | 0 |  |  |
| fixed_583_cohort_coverage.Native_nDCG@20.fraction_of_fixed_583 | 0.000000 |  |  |
| fixed_583_cohort_coverage.Native_nDCG@20.unverifiable_questions | 583 |  |  |
| fixed_583_cohort_coverage.Native_AllDoc@20.valid_questions | 0 |  |  |
| fixed_583_cohort_coverage.Native_AllDoc@20.fraction_of_fixed_583 | 0.000000 |  |  |
| fixed_583_cohort_coverage.Native_AllDoc@20.unverifiable_questions | 583 |  |  |
| fixed_583_cohort_coverage.Delivered_P@5.valid_questions | 583 |  |  |
| fixed_583_cohort_coverage.Delivered_P@5.fraction_of_fixed_583 | 1.000000 |  |  |
| fixed_583_cohort_coverage.Delivered_P@5.unverifiable_questions | 0 |  |  |
| fixed_583_cohort_coverage.Delivered_R@5.valid_questions | 583 |  |  |
| fixed_583_cohort_coverage.Delivered_R@5.fraction_of_fixed_583 | 1.000000 |  |  |
| fixed_583_cohort_coverage.Delivered_R@5.unverifiable_questions | 0 |  |  |
| fixed_583_cohort_coverage.Delivered_nDCG@5.valid_questions | 583 |  |  |
| fixed_583_cohort_coverage.Delivered_nDCG@5.fraction_of_fixed_583 | 1.000000 |  |  |
| fixed_583_cohort_coverage.Delivered_nDCG@5.unverifiable_questions | 0 |  |  |
| fixed_583_cohort_coverage.Delivered_AllDoc@5.valid_questions | 583 |  |  |
| fixed_583_cohort_coverage.Delivered_AllDoc@5.fraction_of_fixed_583 | 1.000000 |  |  |
| fixed_583_cohort_coverage.Delivered_AllDoc@5.unverifiable_questions | 0 |  |  |
| fixed_583_cohort_coverage.Delivered_P@10.valid_questions | 583 |  |  |
| fixed_583_cohort_coverage.Delivered_P@10.fraction_of_fixed_583 | 1.000000 |  |  |
| fixed_583_cohort_coverage.Delivered_P@10.unverifiable_questions | 0 |  |  |
| fixed_583_cohort_coverage.Delivered_R@10.valid_questions | 583 |  |  |
| fixed_583_cohort_coverage.Delivered_R@10.fraction_of_fixed_583 | 1.000000 |  |  |
| fixed_583_cohort_coverage.Delivered_R@10.unverifiable_questions | 0 |  |  |
| fixed_583_cohort_coverage.Delivered_nDCG@10.valid_questions | 583 |  |  |
| fixed_583_cohort_coverage.Delivered_nDCG@10.fraction_of_fixed_583 | 1.000000 |  |  |
| fixed_583_cohort_coverage.Delivered_nDCG@10.unverifiable_questions | 0 |  |  |
| fixed_583_cohort_coverage.Delivered_AllDoc@10.valid_questions | 583 |  |  |
| fixed_583_cohort_coverage.Delivered_AllDoc@10.fraction_of_fixed_583 | 1.000000 |  |  |
| fixed_583_cohort_coverage.Delivered_AllDoc@10.unverifiable_questions | 0 |  |  |
| fixed_583_cohort_coverage.Delivered_P@20.valid_questions | 583 |  |  |
| fixed_583_cohort_coverage.Delivered_P@20.fraction_of_fixed_583 | 1.000000 |  |  |
| fixed_583_cohort_coverage.Delivered_P@20.unverifiable_questions | 0 |  |  |
| fixed_583_cohort_coverage.Delivered_R@20.valid_questions | 583 |  |  |
| fixed_583_cohort_coverage.Delivered_R@20.fraction_of_fixed_583 | 1.000000 |  |  |
| fixed_583_cohort_coverage.Delivered_R@20.unverifiable_questions | 0 |  |  |
| fixed_583_cohort_coverage.Delivered_nDCG@20.valid_questions | 583 |  |  |
| fixed_583_cohort_coverage.Delivered_nDCG@20.fraction_of_fixed_583 | 1.000000 |  |  |
| fixed_583_cohort_coverage.Delivered_nDCG@20.unverifiable_questions | 0 |  |  |
| fixed_583_cohort_coverage.Delivered_AllDoc@20.valid_questions | 583 |  |  |
| fixed_583_cohort_coverage.Delivered_AllDoc@20.fraction_of_fixed_583 | 1.000000 |  |  |
| fixed_583_cohort_coverage.Delivered_AllDoc@20.unverifiable_questions | 0 |  |  |
| fixed_583_cohort_coverage.Native_MRR.valid_questions | 0 |  |  |
| fixed_583_cohort_coverage.Native_MRR.fraction_of_fixed_583 | 0.000000 |  |  |
| fixed_583_cohort_coverage.Native_MRR.unverifiable_questions | 583 |  |  |
| fixed_583_cohort_coverage.Delivered_MRR.valid_questions | 583 |  |  |
| fixed_583_cohort_coverage.Delivered_MRR.fraction_of_fixed_583 | 1.000000 |  |  |
| fixed_583_cohort_coverage.Delivered_MRR.unverifiable_questions | 0 |  |  |
| fixed_583_cohort_coverage.Delivered_document_P.valid_questions | 583 |  |  |
| fixed_583_cohort_coverage.Delivered_document_P.fraction_of_fixed_583 | 1.000000 |  |  |
| fixed_583_cohort_coverage.Delivered_document_P.unverifiable_questions | 0 |  |  |
| fixed_583_cohort_coverage.Delivered_document_R.valid_questions | 583 |  |  |
| fixed_583_cohort_coverage.Delivered_document_R.fraction_of_fixed_583 | 1.000000 |  |  |
| fixed_583_cohort_coverage.Delivered_document_R.unverifiable_questions | 0 |  |  |
| fixed_583_cohort_coverage.Delivered_document_F1.valid_questions | 583 |  |  |
| fixed_583_cohort_coverage.Delivered_document_F1.fraction_of_fixed_583 | 1.000000 |  |  |
| fixed_583_cohort_coverage.Delivered_document_F1.unverifiable_questions | 0 |  |  |
| fixed_583_cohort_coverage.AllDoc_delivered.valid_questions | 583 |  |  |
| fixed_583_cohort_coverage.AllDoc_delivered.fraction_of_fixed_583 | 1.000000 |  |  |
| fixed_583_cohort_coverage.AllDoc_delivered.unverifiable_questions | 0 |  |  |
| fixed_583_cohort_coverage.literal_fact_recall.valid_questions | 583 |  |  |
| fixed_583_cohort_coverage.literal_fact_recall.fraction_of_fixed_583 | 1.000000 |  |  |
| fixed_583_cohort_coverage.literal_fact_recall.unverifiable_questions | 0 |  |  |
| fixed_583_cohort_coverage.AllLiteralFact_delivered.valid_questions | 583 |  |  |
| fixed_583_cohort_coverage.AllLiteralFact_delivered.fraction_of_fixed_583 | 1.000000 |  |  |
| fixed_583_cohort_coverage.AllLiteralFact_delivered.unverifiable_questions | 0 |  |  |
| fixed_583_cohort_coverage.literal_fact_recall_whitespace_normalized.valid_questions | 583 |  |  |
| fixed_583_cohort_coverage.literal_fact_recall_whitespace_normalized.fraction_of_fixed_583 | 1.000000 |  |  |
| fixed_583_cohort_coverage.literal_fact_recall_whitespace_normalized.unverifiable_questions | 0 |  |  |
| fixed_583_cohort_coverage.AllLiteralFact_delivered_whitespace_normalized.valid_questions | 583 |  |  |
| fixed_583_cohort_coverage.AllLiteralFact_delivered_whitespace_normalized.fraction_of_fixed_583 | 1.000000 |  |  |
| fixed_583_cohort_coverage.AllLiteralFact_delivered_whitespace_normalized.unverifiable_questions | 0 |  |  |
| NA_reasons.Native.returned_edge_order_missing | 583 |  |  |
| conditional_metrics.sentence_precision.value | NA |  | No independent non-reference-sentence relevance labels |
| conditional_metrics.sentence_precision.reason | No independent non-reference-sentence relevance labels |  | No independent non-reference-sentence relevance labels |
| conditional_metrics.sentence_f1.value | NA |  | Sentence precision is not labeled |
| conditional_metrics.sentence_f1.reason | Sentence precision is not labeled |  | Sentence precision is not labeled |
| conditional_metrics.semantic_all_evidence_chain_accuracy.value | NA |  | No independent necessary-proposition, connection and scope labels |
| conditional_metrics.semantic_all_evidence_chain_accuracy.reason | No independent necessary-proposition, connection and scope labels |  | No independent necessary-proposition, connection and scope labels |
| conditional_metrics.temporal_consistency_constraint_accuracy.value | NA |  | No independent temporal role, boundary, scope and decision labels |
| conditional_metrics.temporal_consistency_constraint_accuracy.reason | No independent temporal role, boundary, scope and decision labels |  | No independent temporal role, boundary, scope and decision labels |
| conditional_metrics.All_evidence_Coverage_at_K.value | NA |  | Only official reference documents/facts are labeled; see explicitly named AllDoc@K and literal coverage instead |
| conditional_metrics.All_evidence_Coverage_at_K.reason | Only official reference documents/facts are labeled; see explicitly named AllDoc@K and literal coverage instead |  | Only official reference documents/facts are labeled; see explicitly named AllDoc@K and literal coverage instead |
| literal_matching | Primary: exact raw fact substring in actually delivered exact same-source spans; merge only overlapping/adjacent spans within the same URL. Supplement: whitespace-normalized matches, reported separately. Never bridge gaps or documents; exclude derived summaries. |  |  |
| source_table_serialization | Native hybrid combiner emits CSV-like unquoted cells; original rendering is preserved, not repaired or replaced |  |  |

## 容量、请求、用量、时延与共享构图费用

| 指标 | 值 | 分母 | 原因/说明 |
|---|---|---|---|
| current_run_online.retrieval_intermediate_llm.logical_request_positions | 583 |  |  |
| current_run_online.retrieval_intermediate_llm.verifiable_logical_request_positions | 583 |  |  |
| current_run_online.retrieval_intermediate_llm.successful_cache_reuse_positions | 0 |  |  |
| current_run_online.retrieval_intermediate_llm.cache_hit_rate | 0.000000 | 583 |  |
| current_run_online.retrieval_intermediate_llm.cache_NA_positions | 0 |  |  |
| current_run_online.retrieval_intermediate_llm.unique_observed_sent_request_records | 583 |  |  |
| current_run_online.retrieval_intermediate_llm.actual_sends | 583 |  |  |
| current_run_online.retrieval_intermediate_llm.received_records | 583 |  |  |
| current_run_online.retrieval_intermediate_llm.successful_records | 583 |  |  |
| current_run_online.retrieval_intermediate_llm.failed_records | 0 |  |  |
| current_run_online.retrieval_intermediate_llm.unknown_records | 0 |  |  |
| current_run_online.retrieval_intermediate_llm.extra_attempts_without_individual_receipts | 0 |  |  |
| current_run_online.retrieval_intermediate_llm.usage_unknown_records | 0 |  |  |
| current_run_online.retrieval_intermediate_llm.request_failure_rate | 0.000000 | 583 |  |
| current_run_online.retrieval_intermediate_llm.request_failure_rate_denominator | Observed actual sends; unknown outcomes included; extra attempts without separate receipts remain explicitly unknown |  |  |
| current_run_online.retrieval_intermediate_llm.provider_tokens.prompt_tokens.observed_sum | 8837526 | 583 |  |
| current_run_online.retrieval_intermediate_llm.provider_tokens.prompt_tokens.observed_records | 583 |  |  |
| current_run_online.retrieval_intermediate_llm.provider_tokens.prompt_tokens.unobserved_records | 0 |  |  |
| current_run_online.retrieval_intermediate_llm.provider_tokens.completion_tokens.observed_sum | 356130 | 583 |  |
| current_run_online.retrieval_intermediate_llm.provider_tokens.completion_tokens.observed_records | 583 |  |  |
| current_run_online.retrieval_intermediate_llm.provider_tokens.completion_tokens.unobserved_records | 0 |  |  |
| current_run_online.retrieval_intermediate_llm.provider_tokens.reasoning_tokens.observed_sum | 33700 | 360 |  |
| current_run_online.retrieval_intermediate_llm.provider_tokens.reasoning_tokens.observed_records | 360 |  |  |
| current_run_online.retrieval_intermediate_llm.provider_tokens.reasoning_tokens.unobserved_records | 223 |  |  |
| current_run_online.retrieval_intermediate_llm.token_total_policy | reasoning is reported separately as a completion subitem; never added to completion a second time |  |  |
| current_run_online.retrieval_intermediate_llm.request_latency.P50 | 9.658710 | 583 |  |
| current_run_online.retrieval_intermediate_llm.request_latency.P95 | 35.574523 | 583 |  |
| current_run_online.retrieval_intermediate_llm.request_latency.denominator | 583 | 583 |  |
| current_run_online.retrieval_intermediate_llm.request_latency.units | seconds | 583 |  |
| current_run_online.retrieval_intermediate_llm.request_latency.method | linear interpolation at (n-1)*q | 583 |  |
| current_run_online.retrieval_intermediate_llm.latency_scope | Stored HTTP elapsed seconds for unique sent requests; excludes cache reuse and semaphore queue time; includes network |  |  |
| current_run_online.retrieval_intermediate_llm.cost.value | NA |  | No unverified price lookup or invented cost |
| current_run_online.retrieval_intermediate_llm.cost.observed_sum | NA |  | No unverified price lookup or invented cost |
| current_run_online.retrieval_intermediate_llm.cost.unknown_records | 583 |  | No unverified price lookup or invented cost |
| current_run_online.retrieval_intermediate_llm.cost.reason | No unverified price lookup or invented cost |  | No unverified price lookup or invented cost |
| current_run_online.retrieval_intermediate_llm.physical_scope | All native receipts in this run, including sends before an interrupted position was resumed |  |  |
| current_run_online.answer.logical_request_positions | 583 |  |  |
| current_run_online.answer.verifiable_logical_request_positions | 583 |  |  |
| current_run_online.answer.successful_cache_reuse_positions | 0 |  |  |
| current_run_online.answer.cache_hit_rate | 0.000000 | 583 |  |
| current_run_online.answer.cache_NA_positions | 0 |  |  |
| current_run_online.answer.unique_observed_sent_request_records | 583 |  |  |
| current_run_online.answer.actual_sends | 583 |  |  |
| current_run_online.answer.received_records | 583 |  |  |
| current_run_online.answer.successful_records | 583 |  |  |
| current_run_online.answer.failed_records | 0 |  |  |
| current_run_online.answer.unknown_records | 0 |  |  |
| current_run_online.answer.extra_attempts_without_individual_receipts | 0 |  |  |
| current_run_online.answer.usage_unknown_records | 0 |  |  |
| current_run_online.answer.request_failure_rate | 0.000000 | 583 |  |
| current_run_online.answer.request_failure_rate_denominator | Observed actual sends; unknown outcomes included; extra attempts without separate receipts remain explicitly unknown |  |  |
| current_run_online.answer.provider_tokens.prompt_tokens.observed_sum | 18377430 | 583 |  |
| current_run_online.answer.provider_tokens.prompt_tokens.observed_records | 583 |  |  |
| current_run_online.answer.provider_tokens.prompt_tokens.unobserved_records | 0 |  |  |
| current_run_online.answer.provider_tokens.completion_tokens.observed_sum | 49916 | 583 |  |
| current_run_online.answer.provider_tokens.completion_tokens.observed_records | 583 |  |  |
| current_run_online.answer.provider_tokens.completion_tokens.unobserved_records | 0 |  |  |
| current_run_online.answer.provider_tokens.reasoning_tokens.observed_sum | 2582 | 29 |  |
| current_run_online.answer.provider_tokens.reasoning_tokens.observed_records | 29 |  |  |
| current_run_online.answer.provider_tokens.reasoning_tokens.unobserved_records | 554 |  |  |
| current_run_online.answer.token_total_policy | reasoning is reported separately as a completion subitem; never added to completion a second time |  |  |
| current_run_online.answer.request_latency.P50 | 4.324990 | 583 |  |
| current_run_online.answer.request_latency.P95 | 25.424445 | 583 |  |
| current_run_online.answer.request_latency.denominator | 583 | 583 |  |
| current_run_online.answer.request_latency.units | seconds | 583 |  |
| current_run_online.answer.request_latency.method | linear interpolation at (n-1)*q | 583 |  |
| current_run_online.answer.latency_scope | Stored HTTP elapsed seconds for unique sent requests; excludes cache reuse and semaphore queue time; includes network |  |  |
| current_run_online.answer.cost.value | NA |  | No unverified price lookup or invented cost |
| current_run_online.answer.cost.observed_sum | NA |  | No unverified price lookup or invented cost |
| current_run_online.answer.cost.unknown_records | 583 |  | No unverified price lookup or invented cost |
| current_run_online.answer.cost.reason | No unverified price lookup or invented cost |  | No unverified price lookup or invented cost |
| current_run_online.answer.physical_scope | All native receipts in this run, including sends before an interrupted position was resumed |  |  |
| shared_build_observed_history.logical_request_positions | 403 |  |  |
| shared_build_observed_history.verifiable_logical_request_positions | 403 |  |  |
| shared_build_observed_history.successful_cache_reuse_positions | 0 |  |  |
| shared_build_observed_history.cache_hit_rate | 0.000000 | 403 |  |
| shared_build_observed_history.cache_NA_positions | 0 |  |  |
| shared_build_observed_history.unique_observed_sent_request_records | 403 |  |  |
| shared_build_observed_history.actual_sends | 403 |  |  |
| shared_build_observed_history.received_records | 403 |  |  |
| shared_build_observed_history.successful_records | 400 |  |  |
| shared_build_observed_history.failed_records | 3 |  |  |
| shared_build_observed_history.unknown_records | 0 |  |  |
| shared_build_observed_history.extra_attempts_without_individual_receipts | 0 |  |  |
| shared_build_observed_history.usage_unknown_records | 3 |  |  |
| shared_build_observed_history.request_failure_rate | 0.007444 | 403 |  |
| shared_build_observed_history.request_failure_rate_denominator | Observed actual sends; unknown outcomes included; extra attempts without separate receipts remain explicitly unknown |  |  |
| shared_build_observed_history.provider_tokens.prompt_tokens.observed_sum | 2188189 | 400 |  |
| shared_build_observed_history.provider_tokens.prompt_tokens.observed_records | 400 |  |  |
| shared_build_observed_history.provider_tokens.prompt_tokens.unobserved_records | 3 |  |  |
| shared_build_observed_history.provider_tokens.completion_tokens.observed_sum | 1184766 | 400 |  |
| shared_build_observed_history.provider_tokens.completion_tokens.observed_records | 400 |  |  |
| shared_build_observed_history.provider_tokens.completion_tokens.unobserved_records | 3 |  |  |
| shared_build_observed_history.provider_tokens.reasoning_tokens.observed_sum | 103206 | 400 |  |
| shared_build_observed_history.provider_tokens.reasoning_tokens.observed_records | 400 |  |  |
| shared_build_observed_history.provider_tokens.reasoning_tokens.unobserved_records | 3 |  |  |
| shared_build_observed_history.token_total_policy | reasoning is reported separately as a completion subitem; never added to completion a second time |  |  |
| shared_build_observed_history.request_latency.P50 | 19.453803 | 403 |  |
| shared_build_observed_history.request_latency.P95 | 32.596514 | 403 |  |
| shared_build_observed_history.request_latency.denominator | 403 | 403 |  |
| shared_build_observed_history.request_latency.units | seconds | 403 |  |
| shared_build_observed_history.request_latency.method | linear interpolation at (n-1)*q | 403 |  |
| shared_build_observed_history.latency_scope | Stored HTTP elapsed seconds for unique sent requests; excludes cache reuse and semaphore queue time; includes network |  |  |
| shared_build_observed_history.cost.value | NA |  | No unverified price lookup or invented cost |
| shared_build_observed_history.cost.observed_sum | NA |  | No unverified price lookup or invented cost |
| shared_build_observed_history.cost.unknown_records | 403 |  | No unverified price lookup or invented cost |
| shared_build_observed_history.cost.reason | No unverified price lookup or invented cost |  | No unverified price lookup or invented cost |
| shared_build_observed_history.scope | Archived physical BUILD receipts in this shared graph bundle, counted once as shared history; not billed by this answer run |  |  |
| shared_build_observed_history.completeness | OBSERVED_LOGS_ONLY: excludes unarchived trial jobs and independent synthetic smoke calls |  |  |
| build_reuse.current_run_reuses_shared_graph | True |  |  |
| build_reuse.source_manifest | /data/user/hd53286/jx/HyperGraphRAG/output/HyperGraphRAG_Temporal583_GoldDocUnion305_V3_QA_20261201_141126_job391222/shared_graph_source.json |  |  |
| build_reuse.graph_status | COMPLETE |  |  |
| build_reuse.successful_chunks | 381 |  |  |
| build_reuse.scope | Shared graph build costs counted once in historical scope; never added per question |  |  |
| new_requests_caused_by_reassessment | 0 |  |  |
| question_retrieval_latency.P50 | 9.820353 | 583 |  |
| question_retrieval_latency.P95 | 35.738547 | 583 |  |
| question_retrieval_latency.denominator | 583 | 583 |  |
| question_retrieval_latency.units | seconds | 583 |  |
| question_retrieval_latency.method | linear interpolation at (n-1)*q | 583 |  |
| question_total_latency.P50 | 14.864309 | 583 |  |
| question_total_latency.P95 | 56.112692 | 583 |  |
| question_total_latency.denominator | 583 | 583 |  |
| question_total_latency.units | seconds | 583 |  |
| question_total_latency.method | linear interpolation at (n-1)*q | 583 |  |
| question_latency_scope | Original per-question elapsed time; includes local processing, network and waiting where recorded; failed rows retained when measured |  |  |
| runtime_concurrency | NA |  |  |
| capacity.method | HyperGraphRAG / NanoVectorDB entity and hyperedge retrieval |  |  |
| capacity.questions | 583 |  |  |
| capacity.questions_with_accounting | 583 |  |  |
| capacity.questions_without_accounting | 0 |  |  |
| capacity.active_query_parameters.mode | hybrid |  |  |
| capacity.active_query_parameters.only_need_context | False |  |  |
| capacity.active_query_parameters.only_need_prompt | False |  |  |
| capacity.active_query_parameters.response_type | One JSON object with final_answer and explanation |  |  |
| capacity.active_query_parameters.stream | False |  |  |
| capacity.active_query_parameters.top_k | 60 |  |  |
| capacity.active_query_parameters.max_token_for_text_unit | 4000 |  |  |
| capacity.active_query_parameters.max_token_for_global_context | 4000 |  |  |
| capacity.active_query_parameters.max_token_for_local_context | 4000 |  |  |
| capacity.measurements.native_search_calls.observed_questions | 583 | 583 |  |
| capacity.measurements.native_search_calls.unit | native VDB calls | 583 |  |
| capacity.measurements.native_search_calls.mean | 2.000000 | 583 |  |
| capacity.measurements.native_search_calls.min | 2 | 583 |  |
| capacity.measurements.native_search_calls.max | 2 | 583 |  |
| capacity.measurements.native_search_calls.P50 | 2.000000 | 583 |  |
| capacity.measurements.native_search_calls.P95 | 2.000000 | 583 |  |
| capacity.measurements.native_search_calls.quantile_method | linear interpolation at (n-1)*q | 583 |  |
| capacity.measurements.native_search_calls.denominator | 583 | 583 |  |
| capacity.measurements.returned_entity_candidate_entries.observed_questions | 583 | 583 |  |
| capacity.measurements.returned_entity_candidate_entries.unit | returned entity entries across calls | 583 |  |
| capacity.measurements.returned_entity_candidate_entries.mean | 60.000000 | 583 |  |
| capacity.measurements.returned_entity_candidate_entries.min | 60 | 583 |  |
| capacity.measurements.returned_entity_candidate_entries.max | 60 | 583 |  |
| capacity.measurements.returned_entity_candidate_entries.P50 | 60.000000 | 583 |  |
| capacity.measurements.returned_entity_candidate_entries.P95 | 60.000000 | 583 |  |
| capacity.measurements.returned_entity_candidate_entries.quantile_method | linear interpolation at (n-1)*q | 583 |  |
| capacity.measurements.returned_entity_candidate_entries.denominator | 583 | 583 |  |
| capacity.measurements.returned_hyperedge_candidate_entries.observed_questions | 583 | 583 |  |
| capacity.measurements.returned_hyperedge_candidate_entries.unit | returned hyperedge entries across calls | 583 |  |
| capacity.measurements.returned_hyperedge_candidate_entries.mean | 60.000000 | 583 |  |
| capacity.measurements.returned_hyperedge_candidate_entries.min | 60 | 583 |  |
| capacity.measurements.returned_hyperedge_candidate_entries.max | 60 | 583 |  |
| capacity.measurements.returned_hyperedge_candidate_entries.P50 | 60.000000 | 583 |  |
| capacity.measurements.returned_hyperedge_candidate_entries.P95 | 60.000000 | 583 |  |
| capacity.measurements.returned_hyperedge_candidate_entries.quantile_method | linear interpolation at (n-1)*q | 583 |  |
| capacity.measurements.returned_hyperedge_candidate_entries.denominator | 583 | 583 |  |
| capacity.measurements.returned_native_candidate_entries.observed_questions | 583 | 583 |  |
| capacity.measurements.returned_native_candidate_entries.unit | returned entries across calls | 583 |  |
| capacity.measurements.returned_native_candidate_entries.mean | 120.000000 | 583 |  |
| capacity.measurements.returned_native_candidate_entries.min | 120 | 583 |  |
| capacity.measurements.returned_native_candidate_entries.max | 120 | 583 |  |
| capacity.measurements.returned_native_candidate_entries.P50 | 120.000000 | 583 |  |
| capacity.measurements.returned_native_candidate_entries.P95 | 120.000000 | 583 |  |
| capacity.measurements.returned_native_candidate_entries.quantile_method | linear interpolation at (n-1)*q | 583 |  |
| capacity.measurements.returned_native_candidate_entries.denominator | 583 | 583 |  |
| capacity.measurements.unique_entity_candidate_ids.observed_questions | 583 | 583 |  |
| capacity.measurements.unique_entity_candidate_ids.unit | unique entity IDs per question | 583 |  |
| capacity.measurements.unique_entity_candidate_ids.mean | 60.000000 | 583 |  |
| capacity.measurements.unique_entity_candidate_ids.min | 60 | 583 |  |
| capacity.measurements.unique_entity_candidate_ids.max | 60 | 583 |  |
| capacity.measurements.unique_entity_candidate_ids.P50 | 60.000000 | 583 |  |
| capacity.measurements.unique_entity_candidate_ids.P95 | 60.000000 | 583 |  |
| capacity.measurements.unique_entity_candidate_ids.quantile_method | linear interpolation at (n-1)*q | 583 |  |
| capacity.measurements.unique_entity_candidate_ids.denominator | 583 | 583 |  |
| capacity.measurements.unique_hyperedge_candidate_ids.observed_questions | 583 | 583 |  |
| capacity.measurements.unique_hyperedge_candidate_ids.unit | unique hyperedge IDs per question | 583 |  |
| capacity.measurements.unique_hyperedge_candidate_ids.mean | 60.000000 | 583 |  |
| capacity.measurements.unique_hyperedge_candidate_ids.min | 60 | 583 |  |
| capacity.measurements.unique_hyperedge_candidate_ids.max | 60 | 583 |  |
| capacity.measurements.unique_hyperedge_candidate_ids.P50 | 60.000000 | 583 |  |
| capacity.measurements.unique_hyperedge_candidate_ids.P95 | 60.000000 | 583 |  |
| capacity.measurements.unique_hyperedge_candidate_ids.quantile_method | linear interpolation at (n-1)*q | 583 |  |
| capacity.measurements.unique_hyperedge_candidate_ids.denominator | 583 | 583 |  |
| capacity.measurements.pre_threshold_native_candidate_entries.observed_questions | 0 | 0 | No verifiable observations; unknown values are not zeros |
| capacity.measurements.pre_threshold_native_candidate_entries.unit | unobserved pre-threshold entries | 0 | No verifiable observations; unknown values are not zeros |
| capacity.measurements.pre_threshold_native_candidate_entries.mean | NA | 0 | No verifiable observations; unknown values are not zeros |
| capacity.measurements.pre_threshold_native_candidate_entries.min | NA | 0 | No verifiable observations; unknown values are not zeros |
| capacity.measurements.pre_threshold_native_candidate_entries.max | NA | 0 | No verifiable observations; unknown values are not zeros |
| capacity.measurements.pre_threshold_native_candidate_entries.P50 | NA | 0 | No verifiable observations; unknown values are not zeros |
| capacity.measurements.pre_threshold_native_candidate_entries.P95 | NA | 0 | No verifiable observations; unknown values are not zeros |
| capacity.measurements.pre_threshold_native_candidate_entries.quantile_method | linear interpolation at (n-1)*q | 0 | No verifiable observations; unknown values are not zeros |
| capacity.measurements.pre_threshold_native_candidate_entries.denominator | 0 | 0 | No verifiable observations; unknown values are not zeros |
| capacity.measurements.pre_threshold_native_candidate_entries.reason | No verifiable observations; unknown values are not zeros | 0 | No verifiable observations; unknown values are not zeros |
| capacity.measurements.delivered_unique_document_count.observed_questions | 583 | 583 |  |
| capacity.measurements.delivered_unique_document_count.unit | unique original documents | 583 |  |
| capacity.measurements.delivered_unique_document_count.mean | 2.680961 | 583 |  |
| capacity.measurements.delivered_unique_document_count.min | 1 | 583 |  |
| capacity.measurements.delivered_unique_document_count.max | 6 | 583 |  |
| capacity.measurements.delivered_unique_document_count.P50 | 3.000000 | 583 |  |
| capacity.measurements.delivered_unique_document_count.P95 | 4.000000 | 583 |  |
| capacity.measurements.delivered_unique_document_count.quantile_method | linear interpolation at (n-1)*q | 583 |  |
| capacity.measurements.delivered_unique_document_count.denominator | 583 | 583 |  |
| capacity.measurements.delivered_raw_fragment_count.observed_questions | 583 | 583 |  |
| capacity.measurements.delivered_raw_fragment_count.unit | unique native Sources rows | 583 |  |
| capacity.measurements.delivered_raw_fragment_count.mean | 2.725557 | 583 |  |
| capacity.measurements.delivered_raw_fragment_count.min | 1 | 583 |  |
| capacity.measurements.delivered_raw_fragment_count.max | 6 | 583 |  |
| capacity.measurements.delivered_raw_fragment_count.P50 | 3.000000 | 583 |  |
| capacity.measurements.delivered_raw_fragment_count.P95 | 4.000000 | 583 |  |
| capacity.measurements.delivered_raw_fragment_count.quantile_method | linear interpolation at (n-1)*q | 583 |  |
| capacity.measurements.delivered_raw_fragment_count.denominator | 583 | 583 |  |
| capacity.measurements.delivered_source_mapping_occurrences.observed_questions | 583 | 583 |  |
| capacity.measurements.delivered_source_mapping_occurrences.unit | verified source mappings | 583 |  |
| capacity.measurements.delivered_source_mapping_occurrences.mean | 2.725557 | 583 |  |
| capacity.measurements.delivered_source_mapping_occurrences.min | 1 | 583 |  |
| capacity.measurements.delivered_source_mapping_occurrences.max | 6 | 583 |  |
| capacity.measurements.delivered_source_mapping_occurrences.P50 | 3.000000 | 583 |  |
| capacity.measurements.delivered_source_mapping_occurrences.P95 | 4.000000 | 583 |  |
| capacity.measurements.delivered_source_mapping_occurrences.quantile_method | linear interpolation at (n-1)*q | 583 |  |
| capacity.measurements.delivered_source_mapping_occurrences.denominator | 583 | 583 |  |
| capacity.measurements.source_occurrences_beyond_unique_documents.observed_questions | 583 | 583 |  |
| capacity.measurements.source_occurrences_beyond_unique_documents.unit | source occurrences, not discarded text | 583 |  |
| capacity.measurements.source_occurrences_beyond_unique_documents.mean | 0.044597 | 583 |  |
| capacity.measurements.source_occurrences_beyond_unique_documents.min | 0 | 583 |  |
| capacity.measurements.source_occurrences_beyond_unique_documents.max | 1 | 583 |  |
| capacity.measurements.source_occurrences_beyond_unique_documents.P50 | 0.000000 | 583 |  |
| capacity.measurements.source_occurrences_beyond_unique_documents.P95 | 0.000000 | 583 |  |
| capacity.measurements.source_occurrences_beyond_unique_documents.quantile_method | linear interpolation at (n-1)*q | 583 |  |
| capacity.measurements.source_occurrences_beyond_unique_documents.denominator | 583 | 583 |  |
| capacity.measurements.evidence_proxy_tokens.observed_questions | 583 | 583 |  |
| capacity.measurements.evidence_proxy_tokens.unit | o200k_base evidence proxy tokens | 583 |  |
| capacity.measurements.evidence_proxy_tokens.mean | 20954.349914 | 583 |  |
| capacity.measurements.evidence_proxy_tokens.min | 13824 | 583 |  |
| capacity.measurements.evidence_proxy_tokens.max | 30128 | 583 |  |
| capacity.measurements.evidence_proxy_tokens.P50 | 20983.000000 | 583 |  |
| capacity.measurements.evidence_proxy_tokens.P95 | 25105.400000 | 583 |  |
| capacity.measurements.evidence_proxy_tokens.quantile_method | linear interpolation at (n-1)*q | 583 |  |
| capacity.measurements.evidence_proxy_tokens.denominator | 583 | 583 |  |
| capacity.measurements.request_body_proxy_tokens.observed_questions | 583 | 583 |  |
| capacity.measurements.request_body_proxy_tokens.unit | o200k_base full JSON request proxy tokens | 583 |  |
| capacity.measurements.request_body_proxy_tokens.mean | 21543.219554 | 583 |  |
| capacity.measurements.request_body_proxy_tokens.min | 14381 | 583 |  |
| capacity.measurements.request_body_proxy_tokens.max | 30757 | 583 |  |
| capacity.measurements.request_body_proxy_tokens.P50 | 21549.000000 | 583 |  |
| capacity.measurements.request_body_proxy_tokens.P95 | 25711.900000 | 583 |  |
| capacity.measurements.request_body_proxy_tokens.quantile_method | linear interpolation at (n-1)*q | 583 |  |
| capacity.measurements.request_body_proxy_tokens.denominator | 583 | 583 |  |
| capacity.measurements.answer_input_messages_proxy_tokens.observed_questions | 583 | 583 |  |
| capacity.measurements.answer_input_messages_proxy_tokens.unit | o200k_base JSON messages proxy tokens | 583 |  |
| capacity.measurements.answer_input_messages_proxy_tokens.mean | 21499.219554 | 583 |  |
| capacity.measurements.answer_input_messages_proxy_tokens.min | 14337 | 583 |  |
| capacity.measurements.answer_input_messages_proxy_tokens.max | 30713 | 583 |  |
| capacity.measurements.answer_input_messages_proxy_tokens.P50 | 21505.000000 | 583 |  |
| capacity.measurements.answer_input_messages_proxy_tokens.P95 | 25667.900000 | 583 |  |
| capacity.measurements.answer_input_messages_proxy_tokens.quantile_method | linear interpolation at (n-1)*q | 583 |  |
| capacity.measurements.answer_input_messages_proxy_tokens.denominator | 583 | 583 |  |
| capacity.measurements.answer_provider_input_tokens.observed_questions | 583 | 583 |  |
| capacity.measurements.answer_provider_input_tokens.unit | provider reported input tokens | 583 |  |
| capacity.measurements.answer_provider_input_tokens.mean | 31522.178388 | 583 |  |
| capacity.measurements.answer_provider_input_tokens.min | 17651 | 583 |  |
| capacity.measurements.answer_provider_input_tokens.max | 43851 | 583 |  |
| capacity.measurements.answer_provider_input_tokens.P50 | 34056.000000 | 583 |  |
| capacity.measurements.answer_provider_input_tokens.P95 | 41264.400000 | 583 |  |
| capacity.measurements.answer_provider_input_tokens.quantile_method | linear interpolation at (n-1)*q | 583 |  |
| capacity.measurements.answer_provider_input_tokens.denominator | 583 | 583 |  |
| capacity.answer_send_gate.stage | before HTTP dispatch | 583 |  |
| capacity.answer_send_gate.observed_questions | 583 | 583 |  |
| capacity.answer_send_gate.rejected_questions | 0 | 583 |  |
| capacity.answer_send_gate.rejected_question_rate | 0.000000 | 583 |  |
| capacity.answer_send_gate.denominator | 583 | 583 |  |
| capacity.answer_send_gate.policy | Reject the whole request; do not pretend rejection is a known number of dropped candidates | 583 |  |
| capacity.answer_output_truncated_questions | 0 |  |  |
| capacity.definitions.search_entries | Returned native entity/hyperedge entries after NanoVectorDB threshold; repeated calls counted separately |  |  |
| capacity.definitions.native_ranking | No K1/K2/FAISS terminology or fabricated native document order |  |  |
| capacity.definitions.fragment_count | Distinct native Sources row locators, not count of source mappings |  |  |
| capacity.definitions.delivery | Only confirmed delivery plus exact source verification; NOT_DISPATCHED is zero, unknown delivery is NA |  |  |
| capacity.definitions.source_dedup | First occurrence per exact original URL; multiple source mappings are not capacity drops |  |  |
| capacity.definitions.proxy_tokens | tiktoken/o200k_base; proxy_tokens JSON serialization plus32; not provider billing or a pure text token count |  |  |
| capacity.definitions.provider_input_tokens | Provider-reported prompt/input tokens; unknown values remain NA |  |  |
| native_retrieval_context_selection.observed_calls | 2915 | 583 |  |
| native_retrieval_context_selection.original_units | 241805 | 583 |  |
| native_retrieval_context_selection.dropped_units | 117445 | 583 |  |
| native_retrieval_context_selection.dropped_proxy_tokens | 102410147 | 583 |  |
| native_retrieval_context_selection.unit | Native node/edge/chunk selection operations; duplicate appearances across stages are separate operations | 583 |  |
| native_retrieval_context_selection.affected_questions | 583 | 583 |  |
| native_retrieval_context_selection.tokenizer | Native tiktoken/o200k_base on original selection key text, before and after each native truncation | 583 |  |
| native_retrieval_context_selection.observed_questions | 583 | 583 |  |
| native_retrieval_context_selection.dropped_unit_rate | 0.485701 | 241805 |  |
| native_retrieval_context_selection.affected_question_rate | 1.000000 | 583 |  |
| native_retrieval_context_selection.denominator | 583 | 583 |  |
| native_retrieval_context_selection.stage | native retrieval context selection, before Answer packaging | 583 |  |
| native_retrieval_context_selection.by_callsite._find_most_related_text_unit_from_entities.<locals>.<lambda>.operations | 583 | 37307 |  |
| native_retrieval_context_selection.by_callsite._find_most_related_text_unit_from_entities.<locals>.<lambda>.original_units | 37307 | 37307 |  |
| native_retrieval_context_selection.by_callsite._find_most_related_text_unit_from_entities.<locals>.<lambda>.dropped_units | 36353 | 37307 |  |
| native_retrieval_context_selection.by_callsite._find_most_related_text_unit_from_entities.<locals>.<lambda>.dropped_proxy_tokens | 72920569 | 37307 |  |
| native_retrieval_context_selection.by_callsite._find_most_related_text_unit_from_entities.<locals>.<lambda>.denominator | 37307 | 37307 |  |
| native_retrieval_context_selection.by_callsite._find_most_related_text_unit_from_entities.<locals>.<lambda>.dropped_unit_rate | 0.974428 | 37307 |  |
| native_retrieval_context_selection.by_callsite._find_most_related_edges_from_entities.<locals>.<lambda>.operations | 583 | 105013 |  |
| native_retrieval_context_selection.by_callsite._find_most_related_edges_from_entities.<locals>.<lambda>.original_units | 105013 | 105013 |  |
| native_retrieval_context_selection.by_callsite._find_most_related_edges_from_entities.<locals>.<lambda>.dropped_units | 45723 | 105013 |  |
| native_retrieval_context_selection.by_callsite._find_most_related_edges_from_entities.<locals>.<lambda>.dropped_proxy_tokens | 1730525 | 105013 |  |
| native_retrieval_context_selection.by_callsite._find_most_related_edges_from_entities.<locals>.<lambda>.denominator | 105013 | 105013 |  |
| native_retrieval_context_selection.by_callsite._find_most_related_edges_from_entities.<locals>.<lambda>.dropped_unit_rate | 0.435403 | 105013 |  |
| native_retrieval_context_selection.by_callsite._get_edge_data.<locals>.<lambda>.operations | 583 | 34980 |  |
| native_retrieval_context_selection.by_callsite._get_edge_data.<locals>.<lambda>.original_units | 34980 | 34980 |  |
| native_retrieval_context_selection.by_callsite._get_edge_data.<locals>.<lambda>.dropped_units | 0 | 34980 |  |
| native_retrieval_context_selection.by_callsite._get_edge_data.<locals>.<lambda>.dropped_proxy_tokens | 0 | 34980 |  |
| native_retrieval_context_selection.by_callsite._get_edge_data.<locals>.<lambda>.denominator | 34980 | 34980 |  |
| native_retrieval_context_selection.by_callsite._get_edge_data.<locals>.<lambda>.dropped_unit_rate | 0.000000 | 34980 |  |
| native_retrieval_context_selection.by_callsite._find_most_related_entities_from_relationships.<locals>.<lambda>.operations | 583 | 50684 |  |
| native_retrieval_context_selection.by_callsite._find_most_related_entities_from_relationships.<locals>.<lambda>.original_units | 50684 | 50684 |  |
| native_retrieval_context_selection.by_callsite._find_most_related_entities_from_relationships.<locals>.<lambda>.dropped_units | 22537 | 50684 |  |
| native_retrieval_context_selection.by_callsite._find_most_related_entities_from_relationships.<locals>.<lambda>.dropped_proxy_tokens | 1857613 | 50684 |  |
| native_retrieval_context_selection.by_callsite._find_most_related_entities_from_relationships.<locals>.<lambda>.denominator | 50684 | 50684 |  |
| native_retrieval_context_selection.by_callsite._find_most_related_entities_from_relationships.<locals>.<lambda>.dropped_unit_rate | 0.444657 | 50684 |  |
| native_retrieval_context_selection.by_callsite._find_related_text_unit_from_relationships.<locals>.<lambda>.operations | 583 | 13821 |  |
| native_retrieval_context_selection.by_callsite._find_related_text_unit_from_relationships.<locals>.<lambda>.original_units | 13821 | 13821 |  |
| native_retrieval_context_selection.by_callsite._find_related_text_unit_from_relationships.<locals>.<lambda>.dropped_units | 12832 | 13821 |  |
| native_retrieval_context_selection.by_callsite._find_related_text_unit_from_relationships.<locals>.<lambda>.dropped_proxy_tokens | 25901440 | 13821 |  |
| native_retrieval_context_selection.by_callsite._find_related_text_unit_from_relationships.<locals>.<lambda>.denominator | 13821 | 13821 |  |
| native_retrieval_context_selection.by_callsite._find_related_text_unit_from_relationships.<locals>.<lambda>.dropped_unit_rate | 0.928442 | 13821 |  |
| historical_shared_build_walltime.value | NA |  | Archived physical BUILD receipts measure HTTP latency, not total shared construction wall time |
| historical_shared_build_walltime.reason | Archived physical BUILD receipts measure HTTP latency, not total shared construction wall time |  | Archived physical BUILD receipts measure HTTP latency, not total shared construction wall time |
| shared_build_time_receipts.first_pass.phases[0].phase | raw_vectors_and_parity |  |  |
| shared_build_time_receipts.first_pass.phases[0].wall_seconds | 46.466013 |  |  |
| shared_build_time_receipts.first_pass.phases[1].phase | native_extraction_aggregate_summary_derived_vectors |  |  |
| shared_build_time_receipts.first_pass.phases[1].wall_seconds | 7664.609791 |  |  |
| shared_build_time_receipts.first_pass.build_driver_wall_seconds | 7715.268699 |  |  |
| shared_build_time_receipts.first_pass.includes_network_waiting | True |  |  |
| shared_build_time_receipts.first_pass.excludes_new_process_reload_and_publication | True |  |  |
| shared_build_time_receipts.incremental_merge_seconds | 14.775949 |  |  |
| shared_build_time_receipts.scope | First-pass measured driver duration plus separately recorded incremental merge; staging/finalization duration not inferred |  |  |
| shared_build_time_receipts.final_model_counts.glm-5.3-flash | 380 |  |  |
| shared_build_time_receipts.final_model_counts.gpt-5.6-terra | 1 |  |  |
| current_run_observed_peak_HTTP_concurrency | 1 |  |  |
| peak_concurrency_evidence | Native per-question pipeline is sequential; request intervals and receipts retained |  |  |
| phase_wall_times.schema | HGR_TEMPORAL583_TIMINGS_V2 |  |  |
| phase_wall_times.status | COMPLETE |  |  |
| phase_wall_times.attempts[0].attempt | 1 |  |  |
| phase_wall_times.attempts[0].status | COMPLETE |  |  |
| phase_wall_times.attempts[0].stages[0].stage | preflight_without_gold |  |  |
| phase_wall_times.attempts[0].stages[0].attempt | 1 |  |  |
| phase_wall_times.attempts[0].stages[0].status | COMPLETE |  |  |
| phase_wall_times.attempts[0].stages[0].includes_waiting | True |  |  |
| phase_wall_times.attempts[0].stages[0].wall_seconds | 2.445952 |  |  |
| phase_wall_times.attempts[0].stages[1].stage | online_without_gold |  |  |
| phase_wall_times.attempts[0].stages[1].attempt | 1 |  |  |
| phase_wall_times.attempts[0].stages[1].status | COMPLETE |  |  |
| phase_wall_times.attempts[0].stages[1].includes_waiting | True |  |  |
| phase_wall_times.attempts[0].stages[1].wall_seconds | 12311.896935 |  |  |
| phase_wall_times.attempts[0].stages[2].stage | freeze_before_gold |  |  |
| phase_wall_times.attempts[0].stages[2].attempt | 1 |  |  |
| phase_wall_times.attempts[0].stages[2].status | COMPLETE |  |  |
| phase_wall_times.attempts[0].stages[2].includes_waiting | True |  |  |
| phase_wall_times.attempts[0].stages[2].wall_seconds | 7.228673 |  |  |
| phase_wall_times.attempts[0].stages[3].stage | offline_score_and_report |  |  |
| phase_wall_times.attempts[0].stages[3].attempt | 1 |  |  |
| phase_wall_times.attempts[0].stages[3].status | COMPLETE |  |  |
| phase_wall_times.attempts[0].stages[3].includes_waiting | True |  |  |
| phase_wall_times.attempts[0].stages[3].wall_seconds | 20.525792 |  |  |
| phase_wall_times.attempts[0].stages[4].stage | verify_frozen_graph_after_score |  |  |
| phase_wall_times.attempts[0].stages[4].attempt | 1 |  |  |
| phase_wall_times.attempts[0].stages[4].status | COMPLETE |  |  |
| phase_wall_times.attempts[0].stages[4].includes_waiting | True |  |  |
| phase_wall_times.attempts[0].stages[4].wall_seconds | 0.114530 |  |  |
| phase_wall_times.attempts[0].started_at | 2026-12-01T06:11:59.860183+00:00 |  |  |
| phase_wall_times.attempts[0].elapsed_seconds | 12343.268376 |  |  |
| phase_wall_times.stages[0].stage | preflight_without_gold |  |  |
| phase_wall_times.stages[0].attempt | 1 |  |  |
| phase_wall_times.stages[0].status | COMPLETE |  |  |
| phase_wall_times.stages[0].includes_waiting | True |  |  |
| phase_wall_times.stages[0].wall_seconds | 2.445952 |  |  |
| phase_wall_times.stages[1].stage | online_without_gold |  |  |
| phase_wall_times.stages[1].attempt | 1 |  |  |
| phase_wall_times.stages[1].status | COMPLETE |  |  |
| phase_wall_times.stages[1].includes_waiting | True |  |  |
| phase_wall_times.stages[1].wall_seconds | 12311.896935 |  |  |
| phase_wall_times.stages[2].stage | freeze_before_gold |  |  |
| phase_wall_times.stages[2].attempt | 1 |  |  |
| phase_wall_times.stages[2].status | COMPLETE |  |  |
| phase_wall_times.stages[2].includes_waiting | True |  |  |
| phase_wall_times.stages[2].wall_seconds | 7.228673 |  |  |
| phase_wall_times.stages[3].stage | offline_score_and_report |  |  |
| phase_wall_times.stages[3].attempt | 1 |  |  |
| phase_wall_times.stages[3].status | COMPLETE |  |  |
| phase_wall_times.stages[3].includes_waiting | True |  |  |
| phase_wall_times.stages[3].wall_seconds | 20.525792 |  |  |
| phase_wall_times.stages[4].stage | verify_frozen_graph_after_score |  |  |
| phase_wall_times.stages[4].attempt | 1 |  |  |
| phase_wall_times.stages[4].status | COMPLETE |  |  |
| phase_wall_times.stages[4].includes_waiting | True |  |  |
| phase_wall_times.stages[4].wall_seconds | 0.114530 |  |  |
| phase_wall_times.driver_elapsed_seconds | 12343.268376 |  |  |
| phase_wall_times.scope | Measured driver segments including network/waiting; excludes time between jobs, environment staging, final report refresh and final status-file flush |  |  |
| phase_wall_times.interrupted_attempt_policy | Unclean interruptions retain last measured snapshot; unknown tail is not reconstructed |  |  |
| phase_wall_times.slurm_total_wall_seconds.value | NA |  | Only known after Slurm job exits |
| phase_wall_times.slurm_total_wall_seconds.reason | Only known after Slurm job exits |  | Only known after Slurm job exits |

## 补充协议统计

| 指标 | 值 | 分母 | 原因/说明 |
|---|---|---|---|
| denominator | 583 | 583 |  |
| mutually_exclusive_pipeline_statuses.BUDGET_EXCEEDED.count | 0 | 583 |  |
| mutually_exclusive_pipeline_statuses.BUDGET_EXCEEDED.rate | 0.000000 | 583 |  |
| mutually_exclusive_pipeline_statuses.CAPACITY_ERROR.count | 0 | 583 |  |
| mutually_exclusive_pipeline_statuses.CAPACITY_ERROR.rate | 0.000000 | 583 |  |
| mutually_exclusive_pipeline_statuses.DISPATCH_UNKNOWN.count | 0 | 583 |  |
| mutually_exclusive_pipeline_statuses.DISPATCH_UNKNOWN.rate | 0.000000 | 583 |  |
| mutually_exclusive_pipeline_statuses.EMPTY.count | 0 | 583 |  |
| mutually_exclusive_pipeline_statuses.EMPTY.rate | 0.000000 | 583 |  |
| mutually_exclusive_pipeline_statuses.MISSING.count | 0 | 583 |  |
| mutually_exclusive_pipeline_statuses.MISSING.rate | 0.000000 | 583 |  |
| mutually_exclusive_pipeline_statuses.MISSING_RECORD.count | 0 | 583 |  |
| mutually_exclusive_pipeline_statuses.MISSING_RECORD.rate | 0.000000 | 583 |  |
| mutually_exclusive_pipeline_statuses.OK.count | 583 | 583 |  |
| mutually_exclusive_pipeline_statuses.OK.rate | 1.000000 | 583 |  |
| mutually_exclusive_pipeline_statuses.PROVIDER_ERROR.count | 0 | 583 |  |
| mutually_exclusive_pipeline_statuses.PROVIDER_ERROR.rate | 0.000000 | 583 |  |
| mutually_exclusive_pipeline_statuses.RETRIEVAL_DISPATCH_UNKNOWN.count | 0 | 583 |  |
| mutually_exclusive_pipeline_statuses.RETRIEVAL_DISPATCH_UNKNOWN.rate | 0.000000 | 583 |  |
| mutually_exclusive_pipeline_statuses.RETRIEVAL_EMPTY.count | 0 | 583 |  |
| mutually_exclusive_pipeline_statuses.RETRIEVAL_EMPTY.rate | 0.000000 | 583 |  |
| mutually_exclusive_pipeline_statuses.RETRIEVAL_ERROR.count | 0 | 583 |  |
| mutually_exclusive_pipeline_statuses.RETRIEVAL_ERROR.rate | 0.000000 | 583 |  |
| mutually_exclusive_pipeline_statuses.RETRIEVAL_PROVIDER_ERROR.count | 0 | 583 |  |
| mutually_exclusive_pipeline_statuses.RETRIEVAL_PROVIDER_ERROR.rate | 0.000000 | 583 |  |
| mutually_exclusive_pipeline_statuses.TRUNCATED.count | 0 | 583 |  |
| mutually_exclusive_pipeline_statuses.TRUNCATED.rate | 0.000000 | 583 |  |
| mutually_exclusive_pipeline_statuses.UNPARSED.count | 0 | 583 |  |
| mutually_exclusive_pipeline_statuses.UNPARSED.rate | 0.000000 | 583 |  |
| status_count_check | True | 583 |  |
| original_response_classes.json_block | 583 | 583 |  |
| answer_counts.original_completed_answers | 583 | 583 |  |
| answer_counts.parsed | 583 | 583 |  |
| answer_counts.unparsed | 0 | 583 |  |
| answer_counts.recovered | 0 | 583 |  |
| answer_counts.em_correct | 317 | 583 |  |
| answer_counts.unavailable_or_unparsed | 0 | 583 |  |
| answer_counts.abstention | 205 | 583 |  |
| answer_counts.all_parts_abstained | 202 | 583 |  |
| answer_counts.answer_provider_error_or_unknown | 0 | 583 |  |
| answer_counts.answer_timeouts | 0 | 583 |  |
| timeout_policy | Timeout is a subtype of Answer failure, not an additional mutually exclusive pipeline status | 583 |  |
| pipeline_unknown_before_answer_questions | 0 | 583 |  |
| full_auxiliary_output_contract_pass_rate.value | 1.000000 | 583 |  |
| full_auxiliary_output_contract_pass_rate.passed_questions | 583 | 583 |  |
| full_auxiliary_output_contract_pass_rate.denominator | 583 | 583 |  |
| full_auxiliary_output_contract_pass_rate.definition | One strict JSON object with exactly final_answer and explanation strings; unique accepted final answer | 583 |  |
| format_policy | Raw-format pass uses this method declared JSON contract. Other uniquely parsed formats are zero-call recovery; scoring formula unchanged | 583 |  |
| capacity_measurements.native_search_calls.observed_questions | 583 | 583 |  |
| capacity_measurements.native_search_calls.unit | native VDB calls | 583 |  |
| capacity_measurements.native_search_calls.mean | 2.000000 | 583 |  |
| capacity_measurements.native_search_calls.min | 2 | 583 |  |
| capacity_measurements.native_search_calls.max | 2 | 583 |  |
| capacity_measurements.native_search_calls.P50 | 2.000000 | 583 |  |
| capacity_measurements.native_search_calls.P95 | 2.000000 | 583 |  |
| capacity_measurements.native_search_calls.quantile_method | linear interpolation at (n-1)*q | 583 |  |
| capacity_measurements.native_search_calls.denominator | 583 | 583 |  |
| capacity_measurements.returned_entity_candidate_entries.observed_questions | 583 | 583 |  |
| capacity_measurements.returned_entity_candidate_entries.unit | returned entity entries across calls | 583 |  |
| capacity_measurements.returned_entity_candidate_entries.mean | 60.000000 | 583 |  |
| capacity_measurements.returned_entity_candidate_entries.min | 60 | 583 |  |
| capacity_measurements.returned_entity_candidate_entries.max | 60 | 583 |  |
| capacity_measurements.returned_entity_candidate_entries.P50 | 60.000000 | 583 |  |
| capacity_measurements.returned_entity_candidate_entries.P95 | 60.000000 | 583 |  |
| capacity_measurements.returned_entity_candidate_entries.quantile_method | linear interpolation at (n-1)*q | 583 |  |
| capacity_measurements.returned_entity_candidate_entries.denominator | 583 | 583 |  |
| capacity_measurements.returned_hyperedge_candidate_entries.observed_questions | 583 | 583 |  |
| capacity_measurements.returned_hyperedge_candidate_entries.unit | returned hyperedge entries across calls | 583 |  |
| capacity_measurements.returned_hyperedge_candidate_entries.mean | 60.000000 | 583 |  |
| capacity_measurements.returned_hyperedge_candidate_entries.min | 60 | 583 |  |
| capacity_measurements.returned_hyperedge_candidate_entries.max | 60 | 583 |  |
| capacity_measurements.returned_hyperedge_candidate_entries.P50 | 60.000000 | 583 |  |
| capacity_measurements.returned_hyperedge_candidate_entries.P95 | 60.000000 | 583 |  |
| capacity_measurements.returned_hyperedge_candidate_entries.quantile_method | linear interpolation at (n-1)*q | 583 |  |
| capacity_measurements.returned_hyperedge_candidate_entries.denominator | 583 | 583 |  |
| capacity_measurements.returned_native_candidate_entries.observed_questions | 583 | 583 |  |
| capacity_measurements.returned_native_candidate_entries.unit | returned entries across calls | 583 |  |
| capacity_measurements.returned_native_candidate_entries.mean | 120.000000 | 583 |  |
| capacity_measurements.returned_native_candidate_entries.min | 120 | 583 |  |
| capacity_measurements.returned_native_candidate_entries.max | 120 | 583 |  |
| capacity_measurements.returned_native_candidate_entries.P50 | 120.000000 | 583 |  |
| capacity_measurements.returned_native_candidate_entries.P95 | 120.000000 | 583 |  |
| capacity_measurements.returned_native_candidate_entries.quantile_method | linear interpolation at (n-1)*q | 583 |  |
| capacity_measurements.returned_native_candidate_entries.denominator | 583 | 583 |  |
| capacity_measurements.unique_entity_candidate_ids.observed_questions | 583 | 583 |  |
| capacity_measurements.unique_entity_candidate_ids.unit | unique entity IDs per question | 583 |  |
| capacity_measurements.unique_entity_candidate_ids.mean | 60.000000 | 583 |  |
| capacity_measurements.unique_entity_candidate_ids.min | 60 | 583 |  |
| capacity_measurements.unique_entity_candidate_ids.max | 60 | 583 |  |
| capacity_measurements.unique_entity_candidate_ids.P50 | 60.000000 | 583 |  |
| capacity_measurements.unique_entity_candidate_ids.P95 | 60.000000 | 583 |  |
| capacity_measurements.unique_entity_candidate_ids.quantile_method | linear interpolation at (n-1)*q | 583 |  |
| capacity_measurements.unique_entity_candidate_ids.denominator | 583 | 583 |  |
| capacity_measurements.unique_hyperedge_candidate_ids.observed_questions | 583 | 583 |  |
| capacity_measurements.unique_hyperedge_candidate_ids.unit | unique hyperedge IDs per question | 583 |  |
| capacity_measurements.unique_hyperedge_candidate_ids.mean | 60.000000 | 583 |  |
| capacity_measurements.unique_hyperedge_candidate_ids.min | 60 | 583 |  |
| capacity_measurements.unique_hyperedge_candidate_ids.max | 60 | 583 |  |
| capacity_measurements.unique_hyperedge_candidate_ids.P50 | 60.000000 | 583 |  |
| capacity_measurements.unique_hyperedge_candidate_ids.P95 | 60.000000 | 583 |  |
| capacity_measurements.unique_hyperedge_candidate_ids.quantile_method | linear interpolation at (n-1)*q | 583 |  |
| capacity_measurements.unique_hyperedge_candidate_ids.denominator | 583 | 583 |  |
| capacity_measurements.pre_threshold_native_candidate_entries.observed_questions | 0 | 0 | No verifiable observations; unknown values are not zeros |
| capacity_measurements.pre_threshold_native_candidate_entries.unit | unobserved pre-threshold entries | 0 | No verifiable observations; unknown values are not zeros |
| capacity_measurements.pre_threshold_native_candidate_entries.mean | NA | 0 | No verifiable observations; unknown values are not zeros |
| capacity_measurements.pre_threshold_native_candidate_entries.min | NA | 0 | No verifiable observations; unknown values are not zeros |
| capacity_measurements.pre_threshold_native_candidate_entries.max | NA | 0 | No verifiable observations; unknown values are not zeros |
| capacity_measurements.pre_threshold_native_candidate_entries.P50 | NA | 0 | No verifiable observations; unknown values are not zeros |
| capacity_measurements.pre_threshold_native_candidate_entries.P95 | NA | 0 | No verifiable observations; unknown values are not zeros |
| capacity_measurements.pre_threshold_native_candidate_entries.quantile_method | linear interpolation at (n-1)*q | 0 | No verifiable observations; unknown values are not zeros |
| capacity_measurements.pre_threshold_native_candidate_entries.denominator | 0 | 0 | No verifiable observations; unknown values are not zeros |
| capacity_measurements.pre_threshold_native_candidate_entries.reason | No verifiable observations; unknown values are not zeros | 0 | No verifiable observations; unknown values are not zeros |
| capacity_measurements.delivered_unique_document_count.observed_questions | 583 | 583 |  |
| capacity_measurements.delivered_unique_document_count.unit | unique original documents | 583 |  |
| capacity_measurements.delivered_unique_document_count.mean | 2.680961 | 583 |  |
| capacity_measurements.delivered_unique_document_count.min | 1 | 583 |  |
| capacity_measurements.delivered_unique_document_count.max | 6 | 583 |  |
| capacity_measurements.delivered_unique_document_count.P50 | 3.000000 | 583 |  |
| capacity_measurements.delivered_unique_document_count.P95 | 4.000000 | 583 |  |
| capacity_measurements.delivered_unique_document_count.quantile_method | linear interpolation at (n-1)*q | 583 |  |
| capacity_measurements.delivered_unique_document_count.denominator | 583 | 583 |  |
| capacity_measurements.delivered_raw_fragment_count.observed_questions | 583 | 583 |  |
| capacity_measurements.delivered_raw_fragment_count.unit | unique native Sources rows | 583 |  |
| capacity_measurements.delivered_raw_fragment_count.mean | 2.725557 | 583 |  |
| capacity_measurements.delivered_raw_fragment_count.min | 1 | 583 |  |
| capacity_measurements.delivered_raw_fragment_count.max | 6 | 583 |  |
| capacity_measurements.delivered_raw_fragment_count.P50 | 3.000000 | 583 |  |
| capacity_measurements.delivered_raw_fragment_count.P95 | 4.000000 | 583 |  |
| capacity_measurements.delivered_raw_fragment_count.quantile_method | linear interpolation at (n-1)*q | 583 |  |
| capacity_measurements.delivered_raw_fragment_count.denominator | 583 | 583 |  |
| capacity_measurements.delivered_source_mapping_occurrences.observed_questions | 583 | 583 |  |
| capacity_measurements.delivered_source_mapping_occurrences.unit | verified source mappings | 583 |  |
| capacity_measurements.delivered_source_mapping_occurrences.mean | 2.725557 | 583 |  |
| capacity_measurements.delivered_source_mapping_occurrences.min | 1 | 583 |  |
| capacity_measurements.delivered_source_mapping_occurrences.max | 6 | 583 |  |
| capacity_measurements.delivered_source_mapping_occurrences.P50 | 3.000000 | 583 |  |
| capacity_measurements.delivered_source_mapping_occurrences.P95 | 4.000000 | 583 |  |
| capacity_measurements.delivered_source_mapping_occurrences.quantile_method | linear interpolation at (n-1)*q | 583 |  |
| capacity_measurements.delivered_source_mapping_occurrences.denominator | 583 | 583 |  |
| capacity_measurements.source_occurrences_beyond_unique_documents.observed_questions | 583 | 583 |  |
| capacity_measurements.source_occurrences_beyond_unique_documents.unit | source occurrences, not discarded text | 583 |  |
| capacity_measurements.source_occurrences_beyond_unique_documents.mean | 0.044597 | 583 |  |
| capacity_measurements.source_occurrences_beyond_unique_documents.min | 0 | 583 |  |
| capacity_measurements.source_occurrences_beyond_unique_documents.max | 1 | 583 |  |
| capacity_measurements.source_occurrences_beyond_unique_documents.P50 | 0.000000 | 583 |  |
| capacity_measurements.source_occurrences_beyond_unique_documents.P95 | 0.000000 | 583 |  |
| capacity_measurements.source_occurrences_beyond_unique_documents.quantile_method | linear interpolation at (n-1)*q | 583 |  |
| capacity_measurements.source_occurrences_beyond_unique_documents.denominator | 583 | 583 |  |
| capacity_measurements.evidence_proxy_tokens.observed_questions | 583 | 583 |  |
| capacity_measurements.evidence_proxy_tokens.unit | o200k_base evidence proxy tokens | 583 |  |
| capacity_measurements.evidence_proxy_tokens.mean | 20954.349914 | 583 |  |
| capacity_measurements.evidence_proxy_tokens.min | 13824 | 583 |  |
| capacity_measurements.evidence_proxy_tokens.max | 30128 | 583 |  |
| capacity_measurements.evidence_proxy_tokens.P50 | 20983.000000 | 583 |  |
| capacity_measurements.evidence_proxy_tokens.P95 | 25105.400000 | 583 |  |
| capacity_measurements.evidence_proxy_tokens.quantile_method | linear interpolation at (n-1)*q | 583 |  |
| capacity_measurements.evidence_proxy_tokens.denominator | 583 | 583 |  |
| capacity_measurements.request_body_proxy_tokens.observed_questions | 583 | 583 |  |
| capacity_measurements.request_body_proxy_tokens.unit | o200k_base full JSON request proxy tokens | 583 |  |
| capacity_measurements.request_body_proxy_tokens.mean | 21543.219554 | 583 |  |
| capacity_measurements.request_body_proxy_tokens.min | 14381 | 583 |  |
| capacity_measurements.request_body_proxy_tokens.max | 30757 | 583 |  |
| capacity_measurements.request_body_proxy_tokens.P50 | 21549.000000 | 583 |  |
| capacity_measurements.request_body_proxy_tokens.P95 | 25711.900000 | 583 |  |
| capacity_measurements.request_body_proxy_tokens.quantile_method | linear interpolation at (n-1)*q | 583 |  |
| capacity_measurements.request_body_proxy_tokens.denominator | 583 | 583 |  |
| capacity_measurements.answer_input_messages_proxy_tokens.observed_questions | 583 | 583 |  |
| capacity_measurements.answer_input_messages_proxy_tokens.unit | o200k_base JSON messages proxy tokens | 583 |  |
| capacity_measurements.answer_input_messages_proxy_tokens.mean | 21499.219554 | 583 |  |
| capacity_measurements.answer_input_messages_proxy_tokens.min | 14337 | 583 |  |
| capacity_measurements.answer_input_messages_proxy_tokens.max | 30713 | 583 |  |
| capacity_measurements.answer_input_messages_proxy_tokens.P50 | 21505.000000 | 583 |  |
| capacity_measurements.answer_input_messages_proxy_tokens.P95 | 25667.900000 | 583 |  |
| capacity_measurements.answer_input_messages_proxy_tokens.quantile_method | linear interpolation at (n-1)*q | 583 |  |
| capacity_measurements.answer_input_messages_proxy_tokens.denominator | 583 | 583 |  |
| capacity_measurements.answer_provider_input_tokens.observed_questions | 583 | 583 |  |
| capacity_measurements.answer_provider_input_tokens.unit | provider reported input tokens | 583 |  |
| capacity_measurements.answer_provider_input_tokens.mean | 31522.178388 | 583 |  |
| capacity_measurements.answer_provider_input_tokens.min | 17651 | 583 |  |
| capacity_measurements.answer_provider_input_tokens.max | 43851 | 583 |  |
| capacity_measurements.answer_provider_input_tokens.P50 | 34056.000000 | 583 |  |
| capacity_measurements.answer_provider_input_tokens.P95 | 41264.400000 | 583 |  |
| capacity_measurements.answer_provider_input_tokens.quantile_method | linear interpolation at (n-1)*q | 583 |  |
| capacity_measurements.answer_provider_input_tokens.denominator | 583 | 583 |  |
| native_unique_document_count.value | NA | 583 | Native ranking units are entities/hyperedges |
| native_unique_document_count.reason | Native ranking units are entities/hyperedges | 583 | Native ranking units are entities/hyperedges |
| broad_graph_neighbor_association_coverage.value | NA | 583 | No independently audited ranked neighbor-document associations |
| broad_graph_neighbor_association_coverage.reason | No independently audited ranked neighbor-document associations | 583 | No independently audited ranked neighbor-document associations |
| new_build_model_sends | 0 | 583 |  |
| evaluation_model_api_calls | 0 | 583 |  |

## 阶段墙钟耗时

| 指标 | 值 | 分母 | 原因/说明 |
|---|---|---|---|
| schema | HGR_TEMPORAL583_TIMINGS_V2 |  |  |
| status | COMPLETE |  |  |
| attempts[0].attempt | 1 |  |  |
| attempts[0].status | COMPLETE |  |  |
| attempts[0].stages[0].stage | preflight_without_gold |  |  |
| attempts[0].stages[0].attempt | 1 |  |  |
| attempts[0].stages[0].status | COMPLETE |  |  |
| attempts[0].stages[0].includes_waiting | True |  |  |
| attempts[0].stages[0].wall_seconds | 2.445952 |  |  |
| attempts[0].stages[1].stage | online_without_gold |  |  |
| attempts[0].stages[1].attempt | 1 |  |  |
| attempts[0].stages[1].status | COMPLETE |  |  |
| attempts[0].stages[1].includes_waiting | True |  |  |
| attempts[0].stages[1].wall_seconds | 12311.896935 |  |  |
| attempts[0].stages[2].stage | freeze_before_gold |  |  |
| attempts[0].stages[2].attempt | 1 |  |  |
| attempts[0].stages[2].status | COMPLETE |  |  |
| attempts[0].stages[2].includes_waiting | True |  |  |
| attempts[0].stages[2].wall_seconds | 7.228673 |  |  |
| attempts[0].stages[3].stage | offline_score_and_report |  |  |
| attempts[0].stages[3].attempt | 1 |  |  |
| attempts[0].stages[3].status | COMPLETE |  |  |
| attempts[0].stages[3].includes_waiting | True |  |  |
| attempts[0].stages[3].wall_seconds | 20.525792 |  |  |
| attempts[0].stages[4].stage | verify_frozen_graph_after_score |  |  |
| attempts[0].stages[4].attempt | 1 |  |  |
| attempts[0].stages[4].status | COMPLETE |  |  |
| attempts[0].stages[4].includes_waiting | True |  |  |
| attempts[0].stages[4].wall_seconds | 0.114530 |  |  |
| attempts[0].started_at | 2026-12-01T06:11:59.860183+00:00 |  |  |
| attempts[0].elapsed_seconds | 12343.268376 |  |  |
| stages[0].stage | preflight_without_gold |  |  |
| stages[0].attempt | 1 |  |  |
| stages[0].status | COMPLETE |  |  |
| stages[0].includes_waiting | True |  |  |
| stages[0].wall_seconds | 2.445952 |  |  |
| stages[1].stage | online_without_gold |  |  |
| stages[1].attempt | 1 |  |  |
| stages[1].status | COMPLETE |  |  |
| stages[1].includes_waiting | True |  |  |
| stages[1].wall_seconds | 12311.896935 |  |  |
| stages[2].stage | freeze_before_gold |  |  |
| stages[2].attempt | 1 |  |  |
| stages[2].status | COMPLETE |  |  |
| stages[2].includes_waiting | True |  |  |
| stages[2].wall_seconds | 7.228673 |  |  |
| stages[3].stage | offline_score_and_report |  |  |
| stages[3].attempt | 1 |  |  |
| stages[3].status | COMPLETE |  |  |
| stages[3].includes_waiting | True |  |  |
| stages[3].wall_seconds | 20.525792 |  |  |
| stages[4].stage | verify_frozen_graph_after_score |  |  |
| stages[4].attempt | 1 |  |  |
| stages[4].status | COMPLETE |  |  |
| stages[4].includes_waiting | True |  |  |
| stages[4].wall_seconds | 0.114530 |  |  |
| driver_elapsed_seconds | 12343.268376 |  |  |
| scope | Measured driver segments including network/waiting; excludes time between jobs, environment staging, final report refresh and final status-file flush |  |  |
| interrupted_attempt_policy | Unclean interruptions retain last measured snapshot; unknown tail is not reconstructed |  |  |
| slurm_total_wall_seconds.value | NA |  | Only known after Slurm job exits |
| slurm_total_wall_seconds.reason | Only known after Slurm job exits |  | Only known after Slurm job exits |

## 配置与适用范围

| 指标 | 值 | 分母 | 原因/说明 |
|---|---|---|---|
| method | HyperGraphRAG | 583 |  |
| created_at | 2026-12-01T09:37:47+00:00 | 583 |  |
| denominator | 583 | 583 |  |
| protocol | /data/user/hd53286/jx/最新要求/scoring_rules_zh.txt | 583 |  |
| report_schema | HGR_TEMPORAL583_PROTOCOL_REPORT_V3 | 583 |  |
| profile | Temporal583-GoldDocUnion305-v3 | 583 |  |
| fixed_graph_version | /data/user/hd53286/jx/HyperGraphRAG/output/HyperGraphRAG_Temporal583_GoldDocUnion305_V3_Graph/versions/HyperGraphRAG_Temporal583_GoldDocUnion305_V3_GPTMerge_20261129_172955_job390745 | 583 |  |
| graph_manifest_sha256 | 8fe3a2afb425abbbbd0b568dacf073583e7bcb1d930d20fb147cc17274e06497 | 583 |  |
| graph_extraction_model_counts.glm-5.3-flash | 380 | 583 |  |
| graph_extraction_model_counts.gpt-5.6-terra | 1 | 583 |  |
| native_raw_scores.value | NA | 583 | Fresh HyperGraphRAG run has no archived native score; raw-message fixed583 diagnostic is computed in scores_583.json |
| native_raw_scores.reason | Fresh HyperGraphRAG run has no archived native score; raw-message fixed583 diagnostic is computed in scores_583.json | 583 | Fresh HyperGraphRAG run has no archived native score; raw-message fixed583 diagnostic is computed in scores_583.json |
| native_raw_scores.denominator | 583 | 583 | Fresh HyperGraphRAG run has no archived native score; raw-message fixed583 diagnostic is computed in scores_583.json |
| native_score_note | No archived original native score; raw-message fixed583 diagnostic is separately reported | 583 |  |
| scope.answer_denominator | All583 positions; failed/unparsed contribute zero, never dropped | 583 |  |
| scope.retrieval_denominator | Verifiable reference/delivery observations; unknown logs are NA, never inferred empty delivery | 583 |  |
| scope.conditional_metrics | No independent semantic-chain/temporal/sentence-precision labels; explicit NA reasons retained | 583 |  |
| scope.shared_build | Frozen graph reused. Historical observed BUILD sends/usage counted separately, not added per question | 583 |  |
| scope.timings | Measured driver stages across attempts; excludes inter-job downtime and final report refresh | 583 |  |
| scope.CSV | Aggregate scalar metrics; indexed arrays are expanded. Full per-question records remain in JSON/CSV artifacts | 583 |  |
| evaluation_model_api_calls | 0 | 583 |  |
| source_document_coverage_diagnostic.groups.all.questions | 583 | 583 |  |
| source_document_coverage_diagnostic.groups.all.coverage_states.NO_REFERENCE_DOCUMENT_HIT | 115 | 583 |  |
| source_document_coverage_diagnostic.groups.all.coverage_states.PARTIAL_REFERENCE_DOCUMENTS | 346 | 583 |  |
| source_document_coverage_diagnostic.groups.all.coverage_states.ALL_REFERENCE_DOCUMENTS | 122 | 583 |  |
| source_document_coverage_diagnostic.groups.all.multi_reference_document_questions | 583 | 583 |  |
| source_document_coverage_diagnostic.groups.all.document_recall.value | 0.493139 | 583 |  |
| source_document_coverage_diagnostic.groups.all.document_recall.valid_denominator | 583 | 583 |  |
| source_document_coverage_diagnostic.groups.all.verified_metadata_questions | 583 | 583 |  |
| source_document_coverage_diagnostic.groups.abstention.questions | 205 | 583 |  |
| source_document_coverage_diagnostic.groups.abstention.coverage_states.NO_REFERENCE_DOCUMENT_HIT | 64 | 583 |  |
| source_document_coverage_diagnostic.groups.abstention.coverage_states.PARTIAL_REFERENCE_DOCUMENTS | 137 | 583 |  |
| source_document_coverage_diagnostic.groups.abstention.coverage_states.ALL_REFERENCE_DOCUMENTS | 4 | 583 |  |
| source_document_coverage_diagnostic.groups.abstention.multi_reference_document_questions | 205 | 583 |  |
| source_document_coverage_diagnostic.groups.abstention.document_recall.value | 0.326016 | 205 |  |
| source_document_coverage_diagnostic.groups.abstention.document_recall.valid_denominator | 205 | 205 |  |
| source_document_coverage_diagnostic.groups.abstention.verified_metadata_questions | 205 | 583 |  |
| source_document_coverage_diagnostic.groups.completed_without_abstention.questions | 378 | 583 |  |
| source_document_coverage_diagnostic.groups.completed_without_abstention.coverage_states.NO_REFERENCE_DOCUMENT_HIT | 51 | 583 |  |
| source_document_coverage_diagnostic.groups.completed_without_abstention.coverage_states.PARTIAL_REFERENCE_DOCUMENTS | 209 | 583 |  |
| source_document_coverage_diagnostic.groups.completed_without_abstention.coverage_states.ALL_REFERENCE_DOCUMENTS | 118 | 583 |  |
| source_document_coverage_diagnostic.groups.completed_without_abstention.multi_reference_document_questions | 378 | 583 |  |
| source_document_coverage_diagnostic.groups.completed_without_abstention.document_recall.value | 0.583774 | 378 |  |
| source_document_coverage_diagnostic.groups.completed_without_abstention.document_recall.valid_denominator | 378 | 378 |  |
| source_document_coverage_diagnostic.groups.completed_without_abstention.verified_metadata_questions | 378 | 583 |  |
| source_document_coverage_diagnostic.groups.not_completed.questions | 0 | 583 |  |
| source_document_coverage_diagnostic.groups.not_completed.multi_reference_document_questions | 0 | 583 |  |
| source_document_coverage_diagnostic.groups.not_completed.document_recall.value | NA | 0 |  |
| source_document_coverage_diagnostic.groups.not_completed.document_recall.valid_denominator | 0 | 0 |  |
| source_document_coverage_diagnostic.groups.not_completed.verified_metadata_questions | 0 | 583 |  |
| source_document_coverage_diagnostic.per_question_file | source_coverage_per_question.csv | 583 |  |
| source_document_coverage_diagnostic.selection_feedback | False | 583 |  |
| source_document_coverage_diagnostic.model_api_calls | 0 | 583 |  |
