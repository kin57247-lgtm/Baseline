"""Post-score coverage diagnostics. This module is never used for online selection."""
from collections import Counter
import csv
import json
from pathlib import Path

from .build import now, sha
from .config import WORKSPACE
from .graph_bundle import read_json, save_json


def coverage_rows(predictions, retrieval_rows, gold):
    metrics = {r['question_id']: r for r in retrieval_rows}
    references = {r['question_id']: r for r in gold}
    rows = []
    for p in predictions:
        qid = p['question_id']; metric = metrics[qid]
        refs = references[qid].get('evidence_list')
        public = {}
        for ref in refs or []:
            if ref.get('url'):
                public.setdefault(ref['url'], {k: ref.get(k) for k in
                    ('url', 'title', 'source', 'published_at')})
        delivered = metric.get('delivered_doc_order')
        valid = bool(public) and isinstance(delivered, list)
        hits = [url for url in public if url in delivered] if valid else []
        missing = [doc for url, doc in public.items() if url not in hits] if valid else []
        state = ('ALL_REFERENCE_DOCUMENTS' if not missing else
                 'PARTIAL_REFERENCE_DOCUMENTS' if hits else 'NO_REFERENCE_DOCUMENT_HIT') if valid else 'NA'
        trace = p.get('delivery_trace') or {}
        rows.append({
            'question_id': qid, 'query': p['query'], 'prediction_status': p['prediction_status'],
            'abstention': bool(p.get('abstention')), 'coverage_state': state,
            'reference_document_count': len(public) if public else 'NA',
            'delivered_document_count': len(delivered) if isinstance(delivered, list) else 'NA',
            'reference_document_hits': len(hits) if valid else 'NA',
            'missing_reference_document_count': len(missing) if valid else 'NA',
            'reference_documents': list(public.values()), 'delivered_document_urls': delivered,
            'missing_reference_documents': missing if valid else None,
            'document_recall': metric.get('Delivered_document_R', 'NA'),
            'literal_fact_recall': metric.get('literal_fact_recall', 'NA'),
            'all_literal_facts_delivered': metric.get('AllLiteralFact_delivered', 'NA'),
            'metadata_delivery_verified': bool(p.get('source_metadata_verified_against_raw_request')),
            'delivered_metadata_rows': len(trace.get('source_metadata') or []),
            'NA_reason': metric.get('delivered_NA_reason') or metric.get('NA_reason')
                         or (None if valid else 'No verifiable reference document labels'),
        })
    return rows


def coverage_summary(rows):
    groups = {
        'all': rows,
        'abstention': [r for r in rows if r['abstention']],
        'completed_without_abstention': [r for r in rows if r['prediction_status'] == 'OK' and not r['abstention']],
        'not_completed': [r for r in rows if r['prediction_status'] != 'OK'],
    }
    result = {}
    for name, group in groups.items():
        recalls = [r['document_recall'] for r in group if isinstance(r['document_recall'], (int, float))]
        result[name] = {
            'questions': len(group), 'coverage_states': dict(Counter(r['coverage_state'] for r in group)),
            'multi_reference_document_questions': sum(isinstance(r['reference_document_count'], int)
                                                       and r['reference_document_count'] > 1 for r in group),
            'document_recall': {'value': sum(recalls)/len(recalls) if recalls else 'NA',
                                'valid_denominator': len(recalls)},
            'verified_metadata_questions': sum(r['metadata_delivery_verified'] for r in group),
        }
    return result


def write_coverage_audit(run_dir, evaluated_dir, output_dir, *, gold_path=None):
    """Read frozen, already-scored files; no API, reranking or answer updates."""
    run_dir = Path(run_dir).resolve(); evaluated_dir = Path(evaluated_dir).resolve()
    output_dir = Path(output_dir).resolve()
    freeze = read_json(evaluated_dir/'freeze_manifest.json')
    if freeze['status'] != 'FROZEN_BEFORE_GOLD' or freeze['gold_opened'] is not False:
        raise ValueError('Coverage diagnostics require a Gold-blind answer freeze')
    for name, digest in freeze['files'].items():
        if sha(evaluated_dir/name) != digest:
            raise ValueError('Frozen coverage input changed: ' + name)
    scoring = read_json(evaluated_dir/'reassessment_manifest.json')
    for name in ('scores_583.json', 'retrieval_delivery_metrics.json'):
        if sha(evaluated_dir/name) != scoring['outputs'][name]:
            raise ValueError('Scored coverage input changed: ' + name)
    predictions = [json.loads(s) for s in (evaluated_dir/'predictions_frozen.jsonl').read_text().splitlines()]
    denominator = read_json(evaluated_dir/'scores_583.json')['denominator']
    retrieval = read_json(evaluated_dir/'retrieval_delivery_metrics.json')
    if len(predictions) != denominator or len({r['question_id'] for r in predictions}) != denominator:
        raise ValueError('Coverage diagnostics require every fixed question position')
    metric_ids = [r['question_id'] for r in retrieval['per_question']]
    if len(metric_ids) != denominator or set(metric_ids) != {p['question_id'] for p in predictions}:
        raise ValueError('Coverage metric question set mismatch')
    # First reference-label read in this module happens only after frozen/scored checks.
    gold_path = Path(gold_path) if gold_path is not None else WORKSPACE/'datasets/temporal583/evaluation/gold.jsonl'
    gold = [json.loads(s) for s in gold_path.read_text().splitlines() if s.strip()]
    gold_by_id = {r['question_id']: r for r in gold}
    for p in predictions:
        if p['question_id'] not in gold_by_id or gold_by_id[p['question_id']]['query'] != p['query']:
            raise ValueError('Coverage reference question identity mismatch')
    rows = coverage_rows(predictions, retrieval['per_question'], gold)
    summary = coverage_summary(rows)
    payload = {
        'schema': 'HGR_TEMPORAL583_POSTSCORE_SOURCE_COVERAGE_V1', 'created_at': now(),
        'run_dir': str(run_dir), 'denominator': denominator, 'groups': summary,
        'reference_labels_path': str(gold_path.resolve()),
        'model_api_calls': 0, 'gold_used_only_after_scoring': True,
        'online_selection_or_answers_changed': False,
        'interpretation': 'Reference-document coverage diagnoses omissions; full coverage does not prove semantic sufficiency. Missing documents are not fed back to retrieval.',
        'input_sha256': {str(p): sha(p) for p in (
            evaluated_dir/'predictions_frozen.jsonl', evaluated_dir/'retrieval_delivery_metrics.json',
            evaluated_dir/'scores_583.json', gold_path)},
        'per_question': rows,
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    save_json(output_dir/'source_coverage_report.json', payload)
    with (output_dir/'source_coverage_per_question.csv').open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]) if rows else [])
        writer.writeheader()
        for row in rows:
            writer.writerow({key: json.dumps(value, ensure_ascii=False) if isinstance(value, (list, dict))
                             else value for key, value in row.items()})
    labels = {'all': '全部题目', 'abstention': '含弃答',
              'completed_without_abstention': '完成且未弃答', 'not_completed': '未完成回答'}
    lines = ['# HyperGraphRAG Temporal583 多篇报道交付诊断', '',
             '运行：'+str(run_dir), '',
             '冻结并评分后离线诊断，模型调用0。缺失参考文档仅用于分析，不反馈到在线检索。', '',
             '| 分组 | 题数 | 无参考文档命中 | 部分命中 | 全部命中 | NA | 元数据交付已核验题数 |',
             '|---|---:|---:|---:|---:|---:|---:|']
    for name, group in summary.items():
        c = group['coverage_states']
        lines.append(f"| {labels[name]} | {group['questions']} | {c.get('NO_REFERENCE_DOCUMENT_HIT',0)} | "
                     f"{c.get('PARTIAL_REFERENCE_DOCUMENTS',0)} | {c.get('ALL_REFERENCE_DOCUMENTS',0)} | "
                     f"{c.get('NA',0)} | {group['verified_metadata_questions']} |")
    cases = [r for r in rows if r['abstention'] and r['coverage_state'] == 'ALL_REFERENCE_DOCUMENTS']
    lines += ['', '参考文档全齐但仍弃答的题号：'+', '.join(str(r['question_id']) for r in cases), '',
              '逐题CSV列出问题、参考报道的标题/媒体/发布时间/URL、实际交付URL及缺失报道。',
              '原生文档排名不可核验时仍为NA；本表不将实体/超边候选冒充文档检索顺序。',
              '参考文档齐全不等于必要命题、时间字段或语义证据链齐全。']
    (output_dir/'source_coverage_report.md').write_text('\n'.join(lines)+'\n')
    names = ('source_coverage_report.json', 'source_coverage_per_question.csv', 'source_coverage_report.md')
    save_json(output_dir/'source_coverage_manifest.json', {
        'status': 'COMPLETE_OFFLINE_COVERAGE_AUDIT', 'model_api_calls': 0,
        'files': {name: sha(output_dir/name) for name in names}, 'input_sha256': payload['input_sha256']})
    return payload
