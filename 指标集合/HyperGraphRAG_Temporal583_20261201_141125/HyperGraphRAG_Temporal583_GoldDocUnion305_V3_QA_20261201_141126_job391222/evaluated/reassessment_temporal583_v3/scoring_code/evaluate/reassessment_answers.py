"""Frozen TH metric functions and fixed-denominator scoring; no model imports."""
from __future__ import annotations
import ast
from collections import Counter, defaultdict
import hashlib
from pathlib import Path
import re
import string

METRICS = ('exact_match', 'token_precision', 'token_recall', 'token_f1', 'contains_gold_accuracy')


def metric_functions(path):
    """Load only the two reference pure functions, without importing config/API code."""
    path = Path(path)
    source = path.read_text(encoding='utf-8')
    nodes = [n for n in ast.parse(source).body if isinstance(n, ast.FunctionDef) and n.name in {'normalize', 'compute_metrics'}]
    if {n.name for n in nodes} != {'normalize', 'compute_metrics'}:
        raise ValueError('Reference metric functions are missing')
    namespace = {'re': re, 'string': string, 'Counter': Counter}
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(path), 'exec'), namespace)
    return namespace['normalize'], namespace['compute_metrics'], {
        'source': str(path), 'source_sha256': hashlib.sha256(path.read_bytes()).hexdigest(),
        'functions_ast_sha256': hashlib.sha256(ast.dump(ast.Module(body=nodes, type_ignores=[]), include_attributes=False).encode()).hexdigest(),
        'loading': 'Only normalize and compute_metrics AST nodes; no config, client or pipeline import',
    }


def score_frozen(predictions, gold, protocols, reference_path, denominator=583):
    normalize, compute, metadata = metric_functions(reference_path)
    if len(gold) != denominator or len({g['question_id'] for g in gold}) != denominator:
        raise ValueError('Gold must cover the fixed unique question set')
    by_id = {p['question_id']: p for p in predictions}
    if len(by_id) != len(predictions) or set(by_id) != {g['question_id'] for g in gold}:
        raise ValueError('Frozen prediction IDs do not match Gold')
    totals = Counter(); raw_totals = Counter(); statuses = Counter(); original = Counter()
    per_question = []; matrix = defaultdict(Counter); class_cases = []; out_of_protocol = []
    counts = Counter()
    def values(answer, expected, accepted):
        if not accepted:
            return dict.fromkeys(METRICS, 0.0)
        em, f1, precision, recall = compute(answer, expected)
        # Keep the reference contains predicate. Missing predictions never enter it.
        contains = int(normalize(expected) in normalize(answer))
        return dict(zip(METRICS, (em, precision, recall, f1, contains)))
    for g in gold:
        qid = g['question_id']; p = by_id[qid]
        if p['query'] != g['query']:
            raise ValueError(f'Query mismatch at official row {qid}')
        accepted = p['prediction_status'] == 'OK'
        current = values(p.get('final_answer'), g['answer'], accepted)
        old = values(p.get('original_scoring_string'), g['answer'],
                     p.get('original_prediction_status') == 'OK' and isinstance(p.get('original_scoring_string'), str))
        totals.update(current); raw_totals.update(old)
        statuses[p['prediction_status']] += 1; original[p.get('original_prediction_status', 'MISSING')] += 1
        counts['parsed'] += accepted
        counts['recovered'] += accepted and bool(p.get('recovered_format'))
        counts['original_format_pass'] += accepted and bool(p.get('raw_format_pass'))
        counts['abstention'] += accepted and bool(p.get('abstention'))
        counts['all_parts_abstained'] += accepted and bool(p.get('all_parts_abstained'))
        counts['answer_provider_error_or_unknown'] += p.get('final_api_status') in {'PROVIDER_ERROR', 'DISPATCH_UNKNOWN'}
        counts['answer_timeouts'] += bool(p.get('final_error_type') and 'timeout' in p['final_error_type'].casefold())
        row = {'question_id': qid, 'query': p['query'], 'gold_answer': g['answer'],
               'original_prediction_status': p.get('original_prediction_status'),
               'prediction_status': p['prediction_status'], 'original_scoring_string': p.get('original_scoring_string'),
               'final_answer': p.get('final_answer'), 'parse_rule': p.get('parse_rule'),
               'parse_reason': p.get('parse_reason'), 'recovered_format': p.get('recovered_format', False),
               'abstention': p.get('abstention', False), **current,
               **{'raw_' + key: value for key, value in old.items()}}
        per_question.append(row)
        protocol = protocols[qid]
        if len(protocol['parts']) == 1 and protocol['parts'][0]['kind'] in {'boolean', 'explicit_labels'}:
            allowed = {normalize(label) for label in protocol['parts'][0]['allowed_labels']}
            label = normalize(g['answer'])
            if label not in allowed:
                out_of_protocol.append(qid)
            else:
                predicted = normalize(p['final_answer']) if accepted else 'UNPARSED'
                matrix[label][predicted] += 1; class_cases.append((label, predicted))
    label_scores = {}
    for label in sorted({a for a, _ in class_cases}):
        tp = sum(a == label and b == label for a, b in class_cases)
        fp = sum(a != label and b == label for a, b in class_cases)
        fn = sum(a == label and b != label for a, b in class_cases)
        precision = tp / (tp+fp) if tp+fp else 0.0
        recall = tp / (tp+fn) if tp+fn else 0.0
        label_scores[label] = {'support': tp+fn, 'TP': tp, 'FP': fp, 'FN': fn,
                              'precision': precision, 'recall': recall,
                              'f1': 2*precision*recall/(precision+recall) if precision+recall else 0.0}
    main = {key: totals[key]/denominator for key in METRICS}
    raw = {key: raw_totals[key]/denominator for key in METRICS}
    return {
        'denominator': denominator, 'primary_metric': 'exact_match', 'main': main,
        'raw_scoring_string_fixed_583': raw, 'reference_metric_functions': metadata,
        'original_statuses': dict(original), 'statuses': dict(statuses),
        'counts': {**dict(counts), 'original_completed_answers': original['OK'],
                   'unparsed': statuses['UNPARSED'], 'em_correct': int(totals['exact_match']),
                   'unavailable_or_unparsed': denominator-counts['parsed']},
        'format_pass_rate': counts['parsed']/denominator,
        'original_format_pass_rate': counts['original_format_pass']/denominator,
        'zero_call_format_recovery_rate': counts['recovered']/denominator,
        'abstention_rate': counts['abstention']/denominator,
        'abstention_rate_among_parsed': counts['abstention']/counts['parsed'] if counts['parsed'] else 'NA',
        'answer_call_failure_rate': counts['answer_provider_error_or_unknown']/denominator,
        'parsed_subset_diagnostic': {'denominator': counts['parsed'],
                                    **{k:totals[k]/counts['parsed'] if counts['parsed'] else 'NA' for k in METRICS}},
        'macro_class_f1_diagnostic': {
            'selection': 'Single-part boolean or explicit-label protocol, frozen before Gold',
            'denominator': len(class_cases), 'gold_outside_declared_options_question_ids': out_of_protocol,
            'confusion_matrix': {a:dict(v) for a,v in sorted(matrix.items())},
            'per_class': label_scores,
            'macro_class_f1': sum(s['f1'] for s in label_scores.values())/len(label_scores) if label_scores else 'NA',
            'unparsed_prediction_column': 'UNPARSED', 'not_token_f1': True,
        },
    }, per_question
