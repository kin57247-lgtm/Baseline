"""Prepare fixed ComplexTR329 inputs, bypassing the default insert/rechunk path."""
import hashlib
import json
import os
import sys
from collections import defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory

import tiktoken

ROOT = Path(__file__).resolve().parent
HANDOFF = ROOT.parent / 'Temporal583_ComplexTR329_基线补实验交接_20261207'
DATA = HANDOFF / 'data' / 'complextr112'
STAGE = ROOT / 'storage' / 'ComplexTR329'
CORPUS = STAGE / 'corpus'
QUESTIONS = STAGE / 'query' / 'queries.jsonl'
MANIFEST_HASH = '8ac6e04c60a2d43b9626d5ba7bb8e6dc8ad1243e47dacbe90c31a4d45fa056bd'


def check(ok, message):
    if not ok:
        raise ValueError(message)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def verified(path):
    manifest = (HANDOFF / 'manifest.json').read_bytes()
    check(sha(manifest) == MANIFEST_HASH, 'Handoff manifest changed')
    name = path.relative_to(HANDOFF).as_posix()
    expected = json.loads(manifest)['files'][name]
    raw = path.read_bytes()
    check(len(raw) == expected['bytes'] and sha(raw) == expected['sha256'], name)
    return raw


def rows(raw, fields, key, count, text):
    items = [json.loads(line) for line in raw.decode('utf-8-sig').splitlines()]
    check(len(items) == count and all(set(r) == fields for r in items), key + ' schema/count')
    for field in (key, text):
        values = [r[field] for r in items]
        check(all(v.strip() for v in values) and len(set(values)) == count, field + ' duplicates/empty')
    return items


def parse_queries(raw):
    return rows(raw, {'query_id', 'question'}, 'query_id', 329, 'question')


def prepare_records():
    files = {n: verified(DATA / (n + '.jsonl')) for n in ('documents', 'windows', 'queries')}
    docs = rows(files['documents'], {'document_id', 'source_document_id', 'title', 'text',
                'text_sha256'}, 'document_id', 112, 'text')
    windows = rows(files['windows'], {'chunk_id', 'document_id', 'start', 'end', 'text',
                   'source_window'}, 'chunk_id', 160, 'text')
    queries = parse_queries(files['queries'])
    full, chunks, groups = {}, {}, defaultdict(list)
    for d in docs:
        check(sha(d['text'].encode()) == d['text_sha256'], d['document_id'])
        full[d['document_id']] = dict(d)
        full[d['document_id']]['content'] = full[d['document_id']].pop('text')
    enc = tiktoken.get_encoding('o200k_base')

    def length(text):
        return len(enc.encode(text, disallowed_special=()))

    for w in windows:
        did, cid = w['document_id'], w['chunk_id']
        doc = full[did]['content']
        start, end = w['start'], w['end']
        check(0 <= start < end <= len(doc) and doc[start:end] == w['text'], cid)
        tokens = length(w['text'])
        check(0 < tokens <= 3000, cid + ' tokens')
        chunks[cid] = dict(w, full_doc_id=did, chunk_order_index=w['source_window'], tokens=tokens)
        chunks[cid]['content'] = chunks[cid].pop('text')
        groups[did].append(w)
    check(groups.keys() == full.keys(), 'Coverage differs from corpus')
    overlaps = 0
    for did, parts in groups.items():
        doc = full[did]['content']
        parts.sort(key=lambda w: w['start'])
        check(parts[0]['start'] == 0 and parts[-1]['end'] == len(doc), did)
        check([w['source_window'] for w in parts] == list(range(len(parts))), did)
        for a, b in zip(parts, parts[1:]):
            check(a['start'] < b['start'] < a['end'] < b['end'], did)
            check(length(doc[b['start']:a['end']]) == 300 and length(a['text']) == 3000, did)
            overlaps += 1
    report = dict(documents=len(full), windows=len(chunks), questions=len(queries),
                  covered_documents=len(groups), coverage_percent=100, overlaps=overlaps,
                  overlap_tokens=300, max_tokens=max(v['tokens'] for v in chunks.values()),
                  sha256={n: sha(v) for n, v in files.items()})
    return full, chunks, files['queries'], report


def prepare_build_records():
    """Load only build documents and fixed windows. Never opens queries or labels."""
    files = {n: verified(DATA / (n + '.jsonl')) for n in ('documents', 'windows')}
    docs = rows(files['documents'], {'document_id', 'source_document_id', 'title', 'text',
                'text_sha256'}, 'document_id', 112, 'text')
    windows = rows(files['windows'], {'chunk_id', 'document_id', 'start', 'end', 'text',
                   'source_window'}, 'chunk_id', 160, 'text')
    full, chunks, groups = {}, {}, defaultdict(list)
    for d in docs:
        check(sha(d['text'].encode()) == d['text_sha256'], d['document_id'])
        full[d['document_id']] = dict(d)
        full[d['document_id']]['content'] = full[d['document_id']].pop('text')
    enc = tiktoken.get_encoding('o200k_base')
    length = lambda text: len(enc.encode(text, disallowed_special=()))
    for w in windows:
        did, cid = w['document_id'], w['chunk_id']
        doc = full[did]['content']
        check(0 <= w['start'] < w['end'] <= len(doc) and doc[w['start']:w['end']] == w['text'], cid)
        tokens = length(w['text'])
        check(0 < tokens <= 3000, cid + ' tokens')
        chunks[cid] = dict(w, full_doc_id=did, chunk_order_index=w['source_window'], tokens=tokens)
        chunks[cid]['content'] = chunks[cid].pop('text')
        groups[did].append(w)
    check(groups.keys() == full.keys(), 'Coverage differs from corpus')
    overlaps = 0
    for did, parts in groups.items():
        doc = full[did]['content']
        parts.sort(key=lambda w: w['start'])
        check(parts[0]['start'] == 0 and parts[-1]['end'] == len(doc), did)
        check([w['source_window'] for w in parts] == list(range(len(parts))), did)
        for a, b in zip(parts, parts[1:]):
            check(a['start'] < b['start'] < a['end'] < b['end'], did)
            check(length(doc[b['start']:a['end']]) == 300 and length(a['text']) == 3000, did)
            overlaps += 1
    report = dict(documents=len(full), windows=len(chunks), covered_documents=len(groups),
                  coverage_percent=100, overlaps=overlaps, overlap_tokens=300,
                  max_tokens=max(v['tokens'] for v in chunks.values()),
                  sha256={n: sha(v) for n, v in files.items()})
    return full, chunks, report


def stores(folder):
    from hypergraphrag.storage import JsonKVStorage
    return tuple(JsonKVStorage(namespace=n, global_config={'working_dir': str(folder)},
                               embedding_func=None) for n in ('full_docs', 'text_chunks'))


async def compare(folder, docs, chunks):
    for store, expected in zip(stores(folder), (docs, chunks)):
        keys = await store.all_keys()
        check(keys == list(expected), store.namespace + ' ID mismatch')
        check(await store.get_by_ids(keys) == list(expected.values()), store.namespace + ' mismatch')


async def prepare():
    docs, chunks, questions, report = prepare_records()
    if not STAGE.exists():
        STAGE.parent.mkdir(exist_ok=True)
        with TemporaryDirectory(dir=STAGE.parent) as tmp:
            ready = Path(tmp) / 'prepared'
            corpus, query = ready / 'corpus', ready / 'query'
            corpus.mkdir(parents=True)
            query.mkdir()
            for store, data in zip(stores(corpus), (docs, chunks)):
                check(await store.upsert(data) == data, store.namespace + ' write incomplete')
                await store.index_done_callback()
            await compare(corpus, docs, chunks)
            (query / 'queries.jsonl').write_bytes(questions)
            ready.rename(STAGE)
    # Existing data is verified, never overwritten or silently merged.
    await compare(CORPUS, docs, chunks)
    check(QUESTIONS.read_bytes() == questions, 'Question file changed')
    report['native_reload'] = True
    report['native_sha256'] = {p.name: sha(p.read_bytes()) for p in sorted(CORPUS.glob('kv_store_*.json'))}
    return report


def restrict_inputs(phase):
    """Install once per worker. Guard against accidental access to excluded inputs."""
    check(phase in ('build', 'query'), 'Unknown phase')
    forbidden = [HANDOFF / 'evaluation', ROOT / 'evaluation', HANDOFF / 'data',
                 HANDOFF.with_suffix('.zip')]
    if phase == 'build':
        forbidden.append(QUESTIONS.parent)

    def guard(event, args):
        if event in ('open', 'os.listdir', 'os.scandir') and args and isinstance(args[0], (str, bytes)):
            path = Path(os.fsdecode(args[0])).resolve()
            # Query runs may read the hash-verified question list, while answers,
            # evidence labels, and evaluation files remain outside the input scope.
            allowed_question_file = phase == 'query' and path == (DATA / 'queries.jsonl').resolve()
            if not allowed_question_file and any(path.is_relative_to(p) for p in forbidden):
                raise PermissionError('Excluded input for ' + phase)
    sys.addaudithook(guard)


def query_inputs():
    # The prepared query directory can be ACL-restricted to keep Gold artifacts
    # inaccessible. Read only the verified, question-only handoff file instead.
    return parse_queries(verified(DATA / 'queries.jsonl'))
