"""HyperGraphRAG protocol accounting and reports; no Gold or model access."""
from collections import Counter
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import time

from .graph_bundle import read_json, save_json

NA = 'NA'


def distribution(values, unit):
    from .online_protocol import protocol_module
    values = [v for v in values if isinstance(v, (int, float))
              and not isinstance(v, bool) and math.isfinite(v)]
    result = protocol_module('reassessment_report').distribution(values, unit)
    result['denominator'] = len(values)
    if not values:
        result['reason'] = 'No verifiable observations; unknown values are not zeros'
    return result


def output_contract(raw, parsed):
    """The declared contract is strict two-field JSON, not TH's one-line text."""
    if parsed['prediction_status'] != 'OK' or not isinstance(raw, str):
        return False
    try:
        value = json.loads(raw)
    except (ValueError, TypeError):
        return False
    # The shared parser has already rejected duplicate fields and conflicts.
    return (isinstance(value, dict) and set(value) == {'final_answer', 'explanation'}
            and isinstance(value['final_answer'], str)
            and isinstance(value['explanation'], str)
            and value['final_answer'].strip() == parsed['final_answer'])


def native_capacity(predictions, query_parameters):
    """Count native search entries and verified delivery, never invent doc rank."""
    from .llm import proxy_tokens
    rows = []
    reasons = Counter()
    for p in predictions:
        row = {'question_id': p['question_id']}
        native = p.get('native_candidates') or {}
        searches = native.get('searches')
        known = (isinstance(searches, list) and all(
            isinstance(s, dict) and s.get('unit') in {'entities', 'hyperedges'}
            and isinstance(s.get('candidates'), list) for s in searches))
        row['native_search_calls'] = len(searches) if known else NA
        for unit, label in (('entities', 'entity'), ('hyperedges', 'hyperedge')):
            entries = [c for s in searches for c in s['candidates'] if s['unit'] == unit] if known else None
            row[f'returned_{label}_candidate_entries'] = len(entries) if known else NA
            row[f'unique_{label}_candidate_ids'] = (len({c['id'] for c in entries})
                if known and all(isinstance(c, dict) and c.get('id') is not None for c in entries) else NA)
        row['returned_native_candidate_entries'] = (sum(len(s['candidates']) for s in searches) if known else NA)
        row['pre_threshold_native_candidate_entries'] = NA
        row['pre_threshold_native_candidate_entries_reason'] = 'NanoVectorDB query exposes returned entries only'
        objects = p.get('ordered_delivered_evidence')
        state = p.get('evidence_delivery_state')
        delivered = (state in {'ACCEPTED', 'HTTP_ACCEPTED_ANSWER_FAILED'}
                     and p.get('delivery_verified_against_raw_request') and isinstance(objects, list))
        if state == 'NOT_DISPATCHED':
            row.update(delivered_unique_document_count=0, delivered_raw_fragment_count=0,
                       delivered_source_mapping_occurrences=0, source_occurrences_beyond_unique_documents=0)
        elif delivered:
            sources = [o.get('source') for o in objects]
            docs_known = all(isinstance(s, dict) and s.get('url') for s in sources)
            docs = {s['url'] for s in sources} if docs_known else None
            locations = [(o.get('serialized_request_locator') or {}).get('source_row') for o in objects]
            row.update(delivered_unique_document_count=len(docs) if docs_known else NA,
                       delivered_raw_fragment_count=len(set(locations)) if all(x is not None for x in locations) else NA,
                       delivered_source_mapping_occurrences=len(objects),
                       source_occurrences_beyond_unique_documents=len(objects)-len(docs) if docs_known else NA)
        else:
            row.update({key: NA for key in ('delivered_unique_document_count', 'delivered_raw_fragment_count',
                'delivered_source_mapping_occurrences', 'source_occurrences_beyond_unique_documents')})
            row['delivery_measurement_reason'] = 'Answer delivery or exact source mapping is unverified'
        cap = p.get('capacity_accounting')
        row['evidence_proxy_tokens'] = cap.get('evidence_proxy_tokens', NA) if isinstance(cap, dict) else NA
        row['request_body_proxy_tokens'] = cap.get('request_proxy_tokens', NA) if isinstance(cap, dict) else NA
        row['answer_input_messages_proxy_tokens'] = NA
        ref = p.get('raw_response_ref')
        if ref and Path(ref).is_file():
            receipt = read_json(ref)
            messages = (receipt.get('request') or {}).get('messages')
            if isinstance(messages, list):
                row['answer_input_messages_proxy_tokens'] = proxy_tokens(messages)
        usage = p.get('usage')
        row['answer_provider_input_tokens'] = (usage.get('prompt_tokens', usage.get('input_tokens', NA))
                                               if isinstance(usage, dict) else NA)
        row['answer_output_truncated'] = p['prediction_status'] == 'TRUNCATED'
        reason = cap.get('rejection_reason') if isinstance(cap, dict) else None
        row['answer_send_gate_rejected'] = bool(reason)
        if reason:
            reasons[reason] += 1
        row['answer_send_gate_observed'] = isinstance(cap, dict)
        rows.append({k: NA if v is None else v for k, v in row.items()})
    units = {
        'native_search_calls': 'native VDB calls',
        'returned_entity_candidate_entries': 'returned entity entries across calls',
        'returned_hyperedge_candidate_entries': 'returned hyperedge entries across calls',
        'returned_native_candidate_entries': 'returned entries across calls',
        'unique_entity_candidate_ids': 'unique entity IDs per question',
        'unique_hyperedge_candidate_ids': 'unique hyperedge IDs per question',
        'pre_threshold_native_candidate_entries': 'unobserved pre-threshold entries',
        'delivered_unique_document_count': 'unique original documents',
        'delivered_raw_fragment_count': 'unique native Sources rows',
        'delivered_source_mapping_occurrences': 'verified source mappings',
        'source_occurrences_beyond_unique_documents': 'source occurrences, not discarded text',
        'evidence_proxy_tokens': 'o200k_base evidence proxy tokens',
        'request_body_proxy_tokens': 'o200k_base full JSON request proxy tokens',
        'answer_input_messages_proxy_tokens': 'o200k_base JSON messages proxy tokens',
        'answer_provider_input_tokens': 'provider reported input tokens',
    }
    n = len(predictions)
    observed = sum(r['answer_send_gate_observed'] for r in rows)
    rejected = sum(r['answer_send_gate_rejected'] for r in rows)
    return {
        'method': 'HyperGraphRAG / NanoVectorDB entity and hyperedge retrieval',
        'questions': n, 'questions_with_accounting': observed, 'questions_without_accounting': n-observed,
        'active_query_parameters': query_parameters,
        'measurements': {key: distribution([r[key] for r in rows], unit) for key, unit in units.items()},
        'answer_send_gate': {'stage': 'before HTTP dispatch', 'observed_questions': observed,
            'rejected_questions': rejected, 'rejected_question_rate': rejected/observed if observed else NA,
            'denominator': observed, 'rejection_reasons': dict(reasons),
            'policy': 'Reject the whole request; do not pretend rejection is a known number of dropped candidates'},
        'answer_output_truncated_questions': sum(r['answer_output_truncated'] for r in rows),
        'definitions': {
            'search_entries': 'Returned native entity/hyperedge entries after NanoVectorDB threshold; repeated calls counted separately',
            'native_ranking': 'No K1/K2/FAISS terminology or fabricated native document order',
            'fragment_count': 'Distinct native Sources row locators, not count of source mappings',
            'delivery': 'Only confirmed delivery plus exact source verification; NOT_DISPATCHED is zero, unknown delivery is NA',
            'source_dedup': 'First occurrence per exact original URL; multiple source mappings are not capacity drops',
            'proxy_tokens': 'tiktoken/o200k_base; proxy_tokens JSON serialization plus32; not provider billing or a pure text token count',
            'provider_input_tokens': 'Provider-reported prompt/input tokens; unknown values remain NA'},
        'per_question': rows,
    }


def additional_accounting(scores, predictions, retrieval):
    n = scores['denominator']
    statuses = Counter(p['prediction_status'] for p in predictions)
    names = sorted(set(statuses) | {'OK', 'UNPARSED', 'TRUNCATED', 'EMPTY', 'MISSING', 'MISSING_RECORD',
        'PROVIDER_ERROR', 'DISPATCH_UNKNOWN', 'CAPACITY_ERROR', 'BUDGET_EXCEEDED',
        'RETRIEVAL_PROVIDER_ERROR', 'RETRIEVAL_DISPATCH_UNKNOWN', 'RETRIEVAL_EMPTY', 'RETRIEVAL_ERROR'})
    passed = sum(bool(p.get('declared_output_contract_pass')) for p in predictions)
    counts = scores['counts']
    return {
        'denominator': n,
        'mutually_exclusive_pipeline_statuses': {key: {'count': statuses[key], 'rate': statuses[key]/n} for key in names},
        'status_count_check': sum(statuses.values()) == n,
        'original_response_classes': dict(Counter(p['original_string_class'] for p in predictions)),
        'answer_counts': {key: counts.get(key, 0) for key in ('original_completed_answers', 'parsed', 'unparsed',
            'recovered', 'em_correct', 'unavailable_or_unparsed', 'abstention', 'all_parts_abstained',
            'answer_provider_error_or_unknown', 'answer_timeouts')},
        'timeout_policy': 'Timeout is a subtype of Answer failure, not an additional mutually exclusive pipeline status',
        'pipeline_unknown_before_answer_questions': sum(
            p['prediction_status'].endswith('DISPATCH_UNKNOWN')
            and not any(e.get('stage') == 'final_answer' for e in p.get('requests', [])) for p in predictions),
        'full_auxiliary_output_contract_pass_rate': {'value': passed/n, 'passed_questions': passed, 'denominator': n,
            'definition': 'One strict JSON object with exactly final_answer and explanation strings; unique accepted final answer'},
        'format_policy': 'Raw-format pass uses this method declared JSON contract. Other uniquely parsed formats are zero-call recovery; scoring formula unchanged',
        'capacity_measurements': retrieval['efficiency']['capacity']['measurements'],
        'native_unique_document_count': {'value': NA, 'reason': 'Native ranking units are entities/hyperedges'},
        'broad_graph_neighbor_association_coverage': {'value': NA, 'reason': 'No independently audited ranked neighbor-document associations'},
        'new_build_model_sends': 0, 'evaluation_model_api_calls': 0,
    }


def metric_rows(value, prefix='', denominator='', reason=''):
    """Export aggregate scalars with their own observation denominators."""
    if isinstance(value, dict):
        denominator = value.get('valid_denominator', value.get('denominator', denominator))
        reason = value.get('reason', reason)
        for key, item in value.items():
            local_denominator = denominator
            if key in {'retrieval_delivery_and_efficiency', 'efficiency', 'phase_wall_times'}:
                local_denominator = ''
            ratio_denominators = {'cache_hit_rate': 'verifiable_logical_request_positions',
                'request_failure_rate': 'actual_sends', 'dropped_unit_rate': 'original_units',
                'affected_question_rate': 'observed_questions', 'observed_sum': 'observed_records'}
            if key in ratio_denominators:
                local_denominator = value.get(ratio_denominators[key], denominator)
            yield from metric_rows(item, f'{prefix}.{key}' if prefix else key, local_denominator, reason)
    elif isinstance(value, list):
        for i, item in enumerate(value):
            yield from metric_rows(item, f'{prefix}[{i}]', denominator, reason)
    else:
        yield {'metric': prefix, 'value': NA if value is None else value,
               'denominator': denominator, 'reason': reason}


def report_summary(payload):
    summary = dict(payload)
    retrieval = dict(payload['retrieval_delivery_and_efficiency'])
    retrieval.pop('per_question', None)
    efficiency = dict(retrieval['efficiency'])
    efficiency.pop('observed_request_record_sha256', None)
    capacity = dict(efficiency['capacity'])
    capacity.pop('per_question', None)
    efficiency['capacity'] = capacity
    retrieval['efficiency'] = efficiency
    summary['retrieval_delivery_and_efficiency'] = retrieval
    return summary


def markdown_report(payload):
    """Include every aggregate metric, not only the five answer metrics."""
    summary = report_summary(payload)
    def clean(value):
        if isinstance(value, float):
            return f'{value:.6f}'
        return str(value).replace('|', '&#124;').replace('\n', ' ')
    lines = ['# HyperGraphRAG Temporal583 协议评估报告', '',
             f'固定答案分母：{payload["denominator"]}。离线评分模型调用：0。', '',
             '图版本：'+payload['fixed_graph_version'], '',
             'Native文档排名及缺独立标注的语义/时间约束指标按协议记NA；NA不作为0分。', '',
             '比率使用0–1；时延和墙钟耗时使用秒。逐题记录保存在JSON/CSV，本文展示全部汇总字段。']
    def section(title, value, denominator=''):
        lines.extend(['', '## '+title, '', '| 指标 | 值 | 分母 | 原因/说明 |', '|---|---|---|---|'])
        for row in metric_rows(value, denominator=denominator):
            lines.append('| '+' | '.join(clean(row[k]) for k in ('metric', 'value', 'denominator', 'reason'))+' |')
    scores = dict(summary.pop('answers'))
    section('答案主指标', scores.pop('main'), payload['denominator'])
    section('答案状态、原字符串对照及诊断', scores, payload['denominator'])
    retrieval = dict(summary.pop('retrieval_delivery_and_efficiency'))
    efficiency = retrieval.pop('efficiency')
    section('文档检索与字面证据覆盖', retrieval)
    section('容量、请求、用量、时延与共享构图费用', efficiency)
    section('补充协议统计', summary.pop('additional_protocol_accounting'), payload['denominator'])
    section('阶段墙钟耗时', summary.pop('phase_wall_times'))
    section('配置与适用范围', summary)
    return '\n'.join(lines)+'\n'


class RunTimings:
    """Persist measured attempt segments; resumed runs retain prior durations."""
    def __init__(self, run_dir):
        self.path = Path(run_dir)/'protocol_timings.json'
        old = read_json(self.path) if self.path.is_file() else {}
        self.attempts = old.get('attempts', [])
        if old and not self.attempts:
            self.attempts = [{'status': 'LEGACY_SNAPSHOT', 'stages': old.get('stages', []),
                              'elapsed_seconds': old.get('driver_elapsed_seconds', NA)}]
        for attempt in self.attempts:
            if attempt.get('status') == 'RUNNING':
                attempt['status'] = 'INTERRUPTED_LAST_SNAPSHOT'
        self.started = time.perf_counter()
        self.current = {'attempt': len(self.attempts)+1, 'status': 'RUNNING', 'stages': [],
                        'started_at': datetime.now(timezone.utc).isoformat()}
        self.attempts.append(self.current)
        self.persist()

    def persist(self, status=None):
        if status:
            self.current['status'] = status
        self.current['elapsed_seconds'] = time.perf_counter()-self.started
        save_json(self.path, {'schema': 'HGR_TEMPORAL583_TIMINGS_V2', 'status': self.current['status'],
            'attempts': self.attempts, 'stages': [stage for a in self.attempts for stage in a['stages']],
            'driver_elapsed_seconds': sum(a['elapsed_seconds'] for a in self.attempts
                                          if isinstance(a.get('elapsed_seconds'), (int, float))),
            'scope': 'Measured driver segments including network/waiting; excludes time between jobs, environment staging, final report refresh and final status-file flush',
            'interrupted_attempt_policy': 'Unclean interruptions retain last measured snapshot; unknown tail is not reconstructed',
            'slurm_total_wall_seconds': {'value': NA, 'reason': 'Only known after Slurm job exits'}})

    def timed(self, name, action):
        print('[PHASE]', name, flush=True)
        begin = time.perf_counter()
        stage = {'stage': name, 'attempt': self.current['attempt'], 'status': 'RUNNING', 'includes_waiting': True}
        self.current['stages'].append(stage)
        self.persist()
        try:
            result = action()
        except BaseException:
            stage['status'] = 'FAILED_OR_INTERRUPTED'
            raise
        else:
            stage['status'] = 'COMPLETE'
            return result
        finally:
            stage['wall_seconds'] = time.perf_counter()-begin
            self.persist()
