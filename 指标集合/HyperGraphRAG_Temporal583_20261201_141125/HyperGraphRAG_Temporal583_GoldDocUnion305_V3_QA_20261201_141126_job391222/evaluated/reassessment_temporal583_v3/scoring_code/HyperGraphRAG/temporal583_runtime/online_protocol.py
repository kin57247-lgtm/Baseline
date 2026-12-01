"""Shared Temporal583 protocol access: parser/scoring code, never online Gold."""
import importlib
from pathlib import Path
import sys

from .config import WORKSPACE
from .graph_bundle import read_json

TH_REPO = WORKSPACE / 'TH-RAG'
RULES_FILE = TH_REPO / 'evaluate/reassessment_rules_v1.json'
PROTOCOL_FILE = TH_REPO / 'thrag_reassessment_protocol_zh.txt'


def protocol_module(name):
    if str(TH_REPO) not in sys.path:
        sys.path.insert(0, str(TH_REPO))
    module = importlib.import_module('evaluate.' + name)
    if not Path(module.__file__).resolve().is_relative_to(TH_REPO / 'evaluate'):
        raise ValueError('Unexpected evaluation package; refusing a different scorer')
    return module


def protocol_sources():
    return sorted((TH_REPO / 'evaluate').glob('reassessment_*.py')) + [
        TH_REPO / 'evaluate/reassess_temporal583.py', RULES_FILE,
        TH_REPO / 'evaluate/judge_F1.py', PROTOCOL_FILE]


def question_contract(query, rules_file=RULES_FILE):
    rules = read_json(rules_file)
    protocol = protocol_module('reassessment_parser').question_protocol(query, rules)
    text = ('Return exactly one JSON object with keys final_answer and explanation. '
            'final_answer must contain only the shortest complete answer; put reasons only in explanation. '
            'For multiple independent subquestions, answer every part in order, separated by "; ". '
            'Use the declared options exactly; never turn an explicit consistency/change choice into Yes/No. '
            'When the evidence is insufficient, use "Insufficient evidence" for that part. '
            'Do not put citations, rationale, or Markdown inside final_answer.\n'
            'Question-only output protocol (derived without reference answers):\n')
    import json
    text += json.dumps(protocol, ensure_ascii=False)
    return protocol, text
