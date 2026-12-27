"""ECT-QA Local base only. Prepare native stores without using an LLM or indexing."""
import asyncio
import hashlib
import importlib.metadata as meta
import json
import os
import sys
from pathlib import Path
from tempfile import TemporaryDirectory, NamedTemporaryFile

os.environ.update(HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', HF_HUB_DISABLE_TELEMETRY='1')
ROOT = Path(__file__).resolve().parent
PACK = ROOT.parent / 'baseline_handoff_3057212701c8'
STAGE = ROOT / 'storage' / 'ECTQA656'
TASK = 'ect__HyperGraphRAG'
RESULTS = ROOT / 'results' / TASK
MANIFEST = '3057212701c83e5f68fb9d37d9942fe5decc2a2816eda56b1491d16a1314b78e'


def check(ok, why):
    if not ok:
        raise ValueError(why)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def file_hash(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def encode(obj):
    return json.dumps(obj, ensure_ascii=False, allow_nan=False, sort_keys=True)


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as f:
        f.write((encode(value) + '\n').encode())
        f.flush()
        os.fsync(f.fileno())
    os.replace(f.name, path)


def read(path):
    return json.loads(path.read_bytes())


check(file_hash(PACK / 'manifest.json') == MANIFEST, 'ECT handoff manifest changed')
FILES = read(PACK / 'manifest.json')


def verified(name):
    data = (PACK / name).read_bytes()
    check(sha(data) == FILES[name], name)
    return data


CFG = json.loads(verified('config.json'))
COMMON = CFG['common']
ROLES = COMMON['model_roles']
METHOD = CFG['methods']['HyperGraphRAG']
INPUTS = {k:v for k,v in FILES.items() if k.startswith('data/ect384/')}
check(meta.version('tiktoken') == COMMON['tiktoken_version'], 'Need pinned tiktoken')


def rows(raw):
    return [json.loads(line) for line in raw.decode('utf-8-sig').splitlines() if line.strip()]


def questions():
    path = 'data/ect384/queries.jsonl'
    data = (STAGE / 'query' / 'queries.jsonl').read_bytes()
    check(sha(data) == INPUTS[path], 'Staged questions changed')
    qs = rows(data)
    check(len(qs) == 656 and all(set(q) == {'query_id','question'} and
          q['question'].strip() and q['query_id'] == f'ectqa:local:base:{i}'
          for i,q in enumerate(qs)), 'Question order/schema')
    return qs


def corpus():
    import tiktoken
    enc = tiktoken.get_encoding(COMMON['tokenizer'])
    docs, windows, ends, counts = {}, {}, {}, {}
    for d in rows(verified('data/ect384/documents.jsonl')):
        did = d['document_id']
        text = d.pop('text')
        check(did not in docs and sha(text.encode()) == d['text_sha256'], did)
        docs[did] = dict(d, content=text)
        ends[did] = counts[did] = 0
    for w in rows(verified('data/ect384/windows.jsonl')):
        did,cid,a,b = (w[k] for k in ('document_id','chunk_id','start','end'))
        text = w.pop('text')
        original = docs[did]['content']
        check(cid not in windows and 0 <= a <= ends[did] < b <= len(original)
              and original[a:b] == text, cid)
        tokens = len(enc.encode(text, disallowed_special=()))
        windows[cid] = dict(w, full_doc_id=did, content=text, tokens=tokens,
                            chunk_order_index=counts[did], source_sha256=sha(text.encode()))
        counts[did] += 1
        ends[did] = b
    check(len(docs)==384 and len(windows)==697 and all(
        ends[k]==len(d['content']) and counts[k] for k,d in docs.items()), 'Corpus coverage')
    return docs, windows


def staged():
    report = read(STAGE / 'data_manifest.json')
    check(report['manifest_sha256']==MANIFEST, 'Re-run ect_data.py')
    docs, chunks = corpus()
    for name, expected in [('full_docs',docs),('text_chunks',chunks)]:
        path = STAGE / 'corpus' / f'kv_store_{name}.json'
        check(file_hash(path)==report['native_sha256'][path.name] and
              read(path)==expected, f'Staged {name} mismatch')
    return docs, chunks


async def prepare():
    import torch
    import aioboto3, nano_vectordb, ollama, tenacity
    from hypergraphrag.storage import JsonKVStorage
    from complextr_embedding import local_embedding
    from dotenv import dotenv_values
    docs, windows = corpus()
    raw = verified('data/ect384/queries.jsonl')
    check(len(rows(raw)) == 656, 'Question count')
    if not STAGE.exists():
        STAGE.parent.mkdir(exist_ok=True)
        with TemporaryDirectory(dir=STAGE.parent) as tmp:
            target = Path(tmp) / 'prepared'
            folder = target / 'corpus'
            folder.mkdir(parents=True)
            for name, items in [('full_docs',docs),('text_chunks',windows)]:
                store = JsonKVStorage(namespace=name, global_config={'working_dir':str(folder)}, embedding_func=None)
                await store.upsert(items)
                await store.index_done_callback()
                store = JsonKVStorage(namespace=name, global_config={'working_dir':str(folder)}, embedding_func=None)
                check(await store.all_keys()==list(items) and
                      await store.get_by_ids(list(items))==list(items.values()), name)
            (target / 'query').mkdir()
            (target / 'query' / 'queries.jsonl').write_bytes(raw)
            save(target / 'data_manifest.json', dict(task_id=TASK, manifest_sha256=MANIFEST,
                 inputs=INPUTS, native_sha256={p.name:file_hash(p) for p in folder.iterdir()},
                 documents=len(docs), windows=len(windows), questions=656, coverage_percent=100,
                 max_window_tokens=max(w['tokens'] for w in windows.values()), second_chunking=False))
            target.rename(STAGE)
    staged()
    questions()
    env = dotenv_values(ROOT.parent/'.env', encoding='utf-8-sig', interpolate=False)
    for name, role in [('GRAPH_BUILD','build'),('ANSWER','online')]:
        url = (env.get(name+'_API_URL') or '').strip().rstrip('/')
        check(url.removesuffix('/chat/completions')+'/chat/completions' == ROLES[role]['chat_completions_url']
              and bool((env.get(name+'_API_KEY') or '').strip()), name+' configuration')
    model = local_embedding(ROLES['embedding'], batch_size=4)
    v = await model(['Synthetic encoder test.', 'Synthetic encoder test.'])
    check(float(v[0] @ v[1]) > .99999, 'Embedding consistency')
    versions = sorted({d.metadata['Name']+'=='+d.version for d in meta.distributions()}, key=str.lower)
    (STAGE/'requirements.lock').write_text('\n'.join(versions)+'\n', encoding='utf8')
    info = dict(python=sys.version.split()[0], torch=torch.__version__, cuda=torch.version.cuda,
                gpu=torch.cuda.get_device_name(), embedding_shape=list(v.shape), dtype=str(v.dtype),
                local_only=True, api_calls=0, credentials_present=True, tiktoken=meta.version('tiktoken'),
                lock_sha256=file_hash(STAGE/'requirements.lock'))
    save(STAGE/'environment.json', info)
    print(encode(dict(**read(STAGE/'data_manifest.json'), environment=info)))


if __name__ == '__main__':
    def offline(event, args):
        if event == 'socket.connect' and args[1][0] not in ('127.0.0.1', '::1'):
            raise PermissionError('Offline preparation')
    sys.addaudithook(offline)
    asyncio.run(prepare())
