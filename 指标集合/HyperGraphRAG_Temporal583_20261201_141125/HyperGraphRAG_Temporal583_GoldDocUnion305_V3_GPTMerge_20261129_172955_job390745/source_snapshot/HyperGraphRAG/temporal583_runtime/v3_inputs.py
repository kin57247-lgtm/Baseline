"""Exact V3 body windows; construction never loads questions or Gold."""
from contextlib import contextmanager
import builtins
import hashlib
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from unittest.mock import patch

from .build import now, sha, write_jsonl
from .config import WORKSPACE
from .graph_bundle import read_json, save_json

PROFILE = 'Temporal583-GoldDocUnion305-v3'
SPEC = WORKSPACE/'最新要求'
INPUTS = WORKSPACE/'datasets/temporal583/v3'


def text_sha(text):
    return hashlib.sha256(text.encode()).hexdigest()


def jsonl(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def verify_export(path, receipt, *, spec=SPEC):
    result = subprocess.run([sys.executable, str(spec/'scope_guard.py'), 'verify-index',
                             '--actual', str(path)], check=True, capture_output=True, text=True)
    value = json.loads(result.stdout)
    if value['status'] != 'PASS' or value['profile'] != PROFILE:
        raise ValueError('V3 scope guard did not pass')
    value.update(actual=str(Path(path).resolve()), scope_manifest_sha256=sha(spec/'scope_manifest.json'),
                 scope_guard_sha256=sha(spec/'scope_guard.py'), checked_at_utc=now())
    save_json(receipt, value)
    return value


def prepare_inputs(audit_dir, *, spec=SPEC, inputs=INPUTS):
    """Preparation boundary alone may read the official question bank."""
    audit_dir=Path(audit_dir);audit_dir.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='hgr-v3-inputs-') as tmp:
        result=subprocess.run([sys.executable,str(spec/'scope_guard.py'),'prepare',
            '--corpus',str(WORKSPACE/'datasets/temporal583/raw/corpus.json'),
            '--questions',str(WORKSPACE/'datasets/temporal583/raw/MultiHopRAG.json'),
            '--out',tmp],check=True,capture_output=True,text=True)
        receipt=json.loads(result.stdout)
        inputs=Path(inputs);inputs.mkdir(parents=True,exist_ok=True)
        for name,digest in receipt['sha256'].items():
            source=Path(tmp)/name;target=inputs/name
            if target.exists() and sha(target)!=digest:
                raise ValueError('Existing V3 prepared input differs: '+str(target))
            if not target.exists():
                target.write_bytes(source.read_bytes())
        receipt.update(status='PASS',scope_manifest_sha256=sha(spec/'scope_manifest.json'),
            scope_guard_sha256=sha(spec/'scope_guard.py'),inputs=str(inputs),checked_at_utc=now(),
            scope='Preparation only; Gold-derived global union is frozen here; construction receives no questions/answers')
        save_json(audit_dir/'prepare_receipt.json',receipt)
    return receipt


def load_windows(*, inputs=INPUTS, spec=SPEC):
    """Return native dictionaries keyed by fixed window IDs, with no splitter."""
    manifest=read_json(spec/'scope_manifest.json')
    if manifest['profile']!=PROFILE or len(manifest['question_ids'])!=583:
        raise ValueError('Unexpected V3 scope manifest')
    documents=jsonl(Path(inputs)/'corpus_305.jsonl')
    windows=jsonl(Path(inputs)/'windows_381.jsonl')
    if len(documents)!=305 or len(windows)!=381:
        raise ValueError('Require exactly305 documents and381 windows')
    if [d['corpus_index'] for d in documents]!=[d['corpus_index'] for d in manifest['documents']]:
        raise ValueError('Document order/identities differ from V3')
    docs={};by_index={};metadata={}
    forbidden={'question','query','answer','evidence_list','reference_documents','question_id'}
    for d,ref in zip(documents,manifest['documents']):
        if forbidden.intersection(d) or text_sha(d['body'])!=ref['body_sha256'] or text_sha(d['url'])!=ref['url_sha256'] or d['document_id']!=ref['document_id']:
            raise ValueError('V3 document body/metadata identity mismatch')
        by_index[d['corpus_index']]=d
        public={k:v for k,v in d.items() if k!='body'}
        metadata[d['document_id']]=public
        docs[d['document_id']]={'content':d['body'],'source_mappings':[public]}
    import tiktoken
    encoding=tiktoken.get_encoding('o200k_base')
    chunks={};occurrences=[]
    for w,ref in zip(windows,manifest['windows']):
        if forbidden.intersection(w) or any(w[k]!=v for k,v in ref.items()):
            raise ValueError('V3 window identity/order mismatch')
        d=by_index[w['corpus_index']]
        if d['body'][w['start']:w['end']]!=w['body'] or text_sha(w['body'])!=w['body_sha256']:
            raise ValueError('Fixed raw window body/span/hash mismatch')
        if any(w[k]!=d[k] for k in ('url','title','source','published_at')):
            raise ValueError('Fixed window public metadata mismatch')
        if w['chunk_id'] in chunks:
            raise ValueError('Duplicate fixed window')
        source={'chunk_id':w['chunk_id'],'window_id':w['chunk_id'],'doc_id':w['document_id'],
            'document_id':w['document_id'],'corpus_index':w['corpus_index'],'url':w['url'],
            'char_start':w['start'],'char_end':w['end'],'content_sha256':w['body_sha256'],
            'body_sha256':text_sha(d['body']),'span_unit':'unicode_codepoint_half_open',
            'public_metadata':metadata[w['document_id']]}
        chunks[w['chunk_id']]={'content':w['body'],'tokens':len(encoding.encode(w['body'],disallowed_special=())),
            'full_doc_id':w['document_id'],'chunk_order_index':w['source_window'],
            'source_mappings':[source]}
        occurrences.append(source)
    return documents,metadata,docs,chunks,occurrences


def export_chunks(chunks, path):
    rows=[]
    for cid,c in chunks.items():
        mappings=c['source_mappings']
        if len(mappings)!=1 or mappings[0]['window_id']!=cid:
            raise ValueError('V3 native chunk is not one fixed window')
        source=mappings[0]
        rows.append({'chunk_id':cid,'corpus_index':source['corpus_index'],
            'start':source['char_start'],'end':source['char_end'],'body':c['content'],
            'body_sha256':text_sha(c['content'])})
    write_jsonl(path,rows)
    return rows


@contextmanager
def build_only_inputs():
    """Build can read fixed body windows/public metadata, never question files."""
    original_open=builtins.open;original_io=io.open
    def safe(fn):
        def wrapper(file,*args,**kwargs):
            if isinstance(file,(str,os.PathLike)):
                name=str(Path(file).resolve())
                if ('/datasets/temporal583/raw/' in name or '/datasets/temporal583/evaluation/' in name
                    or '/datasets/temporal583/online/' in name or name.endswith('/questions_583.jsonl')):
                    raise RuntimeError('V3 BUILD forbids questions/Gold/raw bank: '+name)
            return fn(file,*args,**kwargs)
        return wrapper
    with patch('builtins.open',safe(original_open)),patch('io.open',safe(original_io)):
        yield
