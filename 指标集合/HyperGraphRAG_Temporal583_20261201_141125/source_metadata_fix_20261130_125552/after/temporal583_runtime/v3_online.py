"""V3 fixed-graph QA preflight: exact source scope and question-only inputs."""
import ast
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile

from .build import REPO,sha
from .config import WORKSPACE
from .data import load_online_queries
from .graph_bundle import read_json,save_json,verify_version
from .online import online_code_hashes
from .online_protocol import TH_REPO,protocol_module
from .v3_inputs import PROFILE,SPEC,INPUTS,export_chunks,verify_export
from .source_metadata import POLICY as METADATA_POLICY, metadata_inventory

GRAPH=REPO/'output/HyperGraphRAG_Temporal583_GoldDocUnion305_V3_Graph/versions/HyperGraphRAG_Temporal583_GoldDocUnion305_V3_GPTMerge_20261129_172955_job390745'
RULES=TH_REPO/'evaluate/reassessment_rules_temporal583_v3.json'
PROTOCOL=SPEC/'scoring_rules_zh.txt'
OUT_NAME='reassessment_temporal583_v3'


def queries():
    receipt=read_json(INPUTS/'prepare_receipt.json')
    path=INPUTS/'questions_583.jsonl'
    if receipt['profile']!=PROFILE or sha(path)!=receipt['sha256']['questions_583.jsonl']:
        raise ValueError('V3 query input changed from its preparation receipt')
    rows=load_online_queries(path)
    scope=read_json(SPEC/'scope_manifest.json')
    if [row['question_id'] for row in rows]!=scope['question_ids']:
        raise ValueError('V3 query ID order differs from frozen official583')
    return rows


def verify_metric_reference():
    """Compare only the two pure scoring functions with the pinned TH commit."""
    source=TH_REPO/'evaluate/judge_F1.py'
    pinned=subprocess.check_output(['git','show',
        '6543fc2a8f5aadecd3032352d7d31dcd5791ec73:evaluate/judge_F1.py'],cwd=TH_REPO,text=True)
    def signature(text):
        nodes=[n for n in ast.parse(text).body if isinstance(n,ast.FunctionDef)
               and n.name in {'normalize','compute_metrics'}]
        if len(nodes)!=2:raise ValueError('Reference pure scoring functions missing')
        return ast.dump(ast.Module(body=nodes,type_ignores=[]),include_attributes=False)
    current=signature(source.read_text())
    if current!=signature(pinned):raise ValueError('Answer metric functions differ from pinned TH reference')
    return hashlib.sha256(current.encode()).hexdigest()


def preflight(graph=GRAPH,*,run_dir=None):
    graph=Path(graph).resolve()
    manifest=verify_version(graph)
    if (manifest['status']!='COMPLETE' or manifest['profile']!=PROFILE
        or manifest['source_documents']!=305 or manifest['successful_chunks']!=381
        or manifest['unique_chunks']!=381 or manifest['missing_chunks']):
        raise ValueError('V3 QA requires complete305/381 graph, not historical609')
    if read_json(graph/'storage_reload.json')['status']!='PASS_RELOAD':
        raise ValueError('V3 fixed graph lacks successful new-process GPU reload')
    if manifest['extraction_model_counts']!={'glm-5.3-flash':380,'gpt-5.6-terra':1}:
        raise ValueError('Explicit one-window GPT exception provenance changed')
    if manifest['mixed_extraction_model_chunks']['gpt-5.6-terra']!=['chunk-00247']:
        raise ValueError('GPT exception window changed')
    scope=read_json(SPEC/'scope_manifest.json');prepared=read_json(INPUTS/'prepare_receipt.json')
    if sha(SPEC/'scope_manifest.json')!=manifest['scope_manifest_sha256']:
        raise ValueError('V3 graph scope manifest differs from current handoff')
    for name,digest in prepared['sha256'].items():
        if sha(INPUTS/name)!=digest:raise ValueError('Prepared V3 input changed: '+name)
    rows=queries()
    chunks=read_json(graph/'index/kv_store_text_chunks.json')
    if list(chunks)!=[w['chunk_id'] for w in scope['windows']]:
        raise ValueError('Native indexed window identities/order differ from V3')
    public_metadata=metadata_inventory(chunks)
    # Export the index actually used for QA, never a preparation-only inventory.
    with tempfile.TemporaryDirectory(prefix='hypergraphrag-v3-qa-scope-') as temp:
        actual=Path(temp)/'qa_source_windows.jsonl'
        export_chunks(chunks,actual)
        receipt=verify_export(actual,Path(temp)/'qa_scope_receipt.json')
        export_sha=sha(actual)
        if run_dir is not None:
            run_dir=Path(run_dir);run_dir.mkdir(parents=True,exist_ok=True)
            (run_dir/'qa_source_windows.jsonl').write_bytes(actual.read_bytes())
            receipt['actual']=str(run_dir/'qa_source_windows.jsonl')
            save_json(run_dir/'scope_qa_receipt.json',receipt)
    metric_hash=verify_metric_reference()
    return {'profile':PROFILE,'graph_version':str(graph),
        'graph_manifest_sha256':sha(graph/'build_manifest.json'),'index_sha256':manifest['index_sha256'],
        'question_count':len(rows),'queries_sha256':sha(INPUTS/'questions_583.jsonl'),
        'source_metadata_policy':METADATA_POLICY,'public_source_metadata':public_metadata,
        'prepared_input_receipt':prepared,'scope_manifest_sha256':sha(SPEC/'scope_manifest.json'),
        'qa_source_windows_sha256':export_sha,'qa_scope':'PASS_305_DOCUMENTS_381_WINDOWS',
        'mixed_extraction_models':True,'extraction_model_counts':manifest['extraction_model_counts'],
        'protocol_sha256':sha(PROTOCOL),'rules_sha256':sha(RULES),
        'scoring_protocol_file':str(PROTOCOL),'reference_metric_functions_AST_sha256':metric_hash,
        'source_sha256':online_code_hashes(),'graph_rebuilt':False,'gold_read':False}


def verify_frozen_artifacts(run,out):
    plan=read_json(Path(run)/'experiment_plan.json')
    if plan['profile']!=PROFILE or plan['graph_version']!=str(GRAPH):
        raise ValueError('V3 scoring cannot evaluate a historical graph')
    for name,expected in plan['source_sha256'].items():
        if sha(name)!=expected:raise ValueError('Online/scoring source changed during QA: '+name)
    for name in ('qa_source_windows.jsonl','scope_qa_receipt.json'):
        if not (Path(run)/name).is_file():raise ValueError('Missing pre-QA scope receipt')
    if sha(Path(run)/'qa_source_windows.jsonl')!=plan['qa_source_windows_sha256']:
        raise ValueError('Pre-QA indexed-source export changed')
    if read_json(Path(out)/'freeze_manifest.json')['gold_opened'] is not False:
        raise ValueError('Gold-blind freeze not recorded')
