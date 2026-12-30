"""Frozen TimeQA adapter. Corpus and QA have separate readers."""
from collections import Counter, defaultdict
import os
from pathlib import Path
import hashlib
import json
import re

from experiments.temporal583.fixed_window_adapter import to_dyg_records

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
CFG = HERE / 'config.json'


def require(ok, why):
    if not ok:
        raise ValueError(why)


def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def digest(text):
    return hashlib.sha256(text.encode('utf-8')).hexdigest()


def read(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


C = read(CFG)
HAND = REPO.parent / C['handoff']
DATA = HAND / 'data' / 'timeqa3159'
METHOD = C['method']
COMMON = C['common']
EXEC = C['execution']


def credential(role):
    """Read the user-designated file without exporting secrets into the environment."""
    from dotenv import dotenv_values
    name = EXEC['credentials'][role]
    path = REPO.parent / '.env'
    values = dotenv_values(path, encoding='utf-8-sig', interpolate=False) if path.is_file() else {}
    return (values.get(name) or os.environ.get(name) or '').strip()


def manifest():
    require(sha(HAND/'manifest.json') == C['manifest_sha256'], 'Handoff manifest changed')
    return read(HAND/'manifest.json')


def load_rows(name, key):
    path = DATA / (name + '.jsonl')
    require(sha(path) == manifest()['data/timeqa3159/'+path.name], f'Bad input: {name}')
    with path.open(encoding='utf-8-sig') as f:
        rows = [json.loads(line) for line in f]
    ids = [x[key] for x in rows]
    require(len(rows) == len(set(ids)) == C['counts'][name]
            and all(isinstance(k,str) and k.strip() for k in ids), f'IDs/count: {name}')
    return rows


def questions():
    items = load_rows('queries','query_id')
    for q in items:
        require(set(q)=={'query_id','question'} and
                re.fullmatch(r'timeqa:dyg:query:\d+',q['query_id']) and
                isinstance(q['question'],str) and q['question'].strip(),'Invalid question')
    require(len({q['question'] for q in items})==2611,'Unexpected question projection')
    return items


def adapt(docs, windows):
    full, chunks = to_dyg_records(docs, windows)
    require(len(full)==len(docs) and len(chunks)==len(windows), 'Adapter lost IDs')
    covered = defaultdict(int)
    orders = Counter()
    for w in sorted(windows, key=lambda x:x['start']):
        k, d = w['chunk_id'], w['document_id']
        a,b = w['start'],w['end']
        source = full[d]['content']
        require(type(a) is int and type(b) is int and 0 <= a <= covered[d] and a < b <= len(source)
                and source[a:b] == w['text'], f'Gap or invalid offset {k}')
        require(not re.search(r'[<>:"/\\|?*\x00-\x1f]',k), 'Unsafe checkpoint ID')
        item = chunks[k]
        require((item['source_window_id'],item['source_document_id'],item['source_start'],
                 item['source_end'],item['content']) == (k,d,a,b,w['text']), f'Changed window {k}')
        item.update(source_sha256=digest(w['text']),chunk_order_index=orders[d])
        covered[d] = max(covered[d],b)
        orders[d] += 1
    require(all(covered[d] == len(row['content']) for d,row in full.items()), 'Missing source text')
    return full, chunks


def corpus():
    docs = load_rows('documents','document_id')
    windows = load_rows('windows','chunk_id')
    for x in docs:
        require(set(x)=={'document_id','text','text_sha256','title'} and
                digest(x['text'])==x['text_sha256'], x['document_id'])
    require(all(set(w)=={'chunk_id','document_id','text','start','end'} for w in windows),'Window fields')
    return adapt(docs,windows)


def normalize_time(value):
    """Keep upstream ISO precision and never let dateutil invent a calendar field."""
    from dateutil.parser import parse
    from datetime import datetime
    if not isinstance(value,str) or len(re.findall(r'(?<!\d)\d{4}(?!\d)',value)) != 1:
        return 'static'
    value = value.strip()
    if re.search(r'(?i)\b(?:FY|Q[1-4]|quarter)\b',value):
        return 'static'
    try:
        # A field inherited from the parser default is not part of the source.
        a,b = (parse(value,default=datetime(yr,month,day))
               for yr,month,day in [(2000,1,1),(2004,2,2)])
    except (ValueError,OverflowError):
        return 'static'
    if a.year != b.year:
        return 'static'
    if a.month != b.month:
        return f'{a.year:04d}'
    return a.strftime('%Y-%m' if a.day!=b.day else '%Y-%m-%d')


def offline_tokenizer():
    # tiktoken otherwise attempts a download on a cache miss, even in HF offline mode.
    name = 'fb374d419588a4632f3f557e76b4b70aebbca790'
    expected = '446a9538cb6c348e3516120d7c08b09f57c36495e2acfffe59a5bf8b0cfb1a2d'
    for folder in [os.getenv('TIKTOKEN_CACHE_DIR'), Path.home()/'AppData/Local/Temp/data-gym-cache']:
        if folder and (Path(folder)/name).is_file() and sha(Path(folder)/name)==expected:
            os.environ['TIKTOKEN_CACHE_DIR'] = str(folder)
            return
    raise FileNotFoundError('Set TIKTOKEN_CACHE_DIR to the verified local o200k_base cache')
