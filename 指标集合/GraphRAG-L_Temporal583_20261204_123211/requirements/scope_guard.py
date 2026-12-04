"""Prepare and verify the shared Temporal583 baseline inputs without model calls."""

import argparse
import hashlib
import json
from pathlib import Path


MANIFEST = Path(__file__).with_name('scope_manifest.json')


def sha256(value):
    return hashlib.sha256(value).hexdigest()


def digest(text):
    return sha256(text.encode('utf-8'))


def load_official(path, expected):
    data = path.read_bytes()
    if sha256(data) != expected:
        raise ValueError(f'官方文件 SHA256 不符: {path}')
    return json.loads(data)


def write_jsonl(path, rows):
    body = ''.join(json.dumps(row, ensure_ascii=False, sort_keys=True) + '\n' for row in rows)
    data = body.encode('utf-8')
    if path.exists() and path.read_bytes() != data:
        raise ValueError(f'输出路径已有不同文件: {path}')
    path.write_bytes(data)
    return sha256(data)


def prepare(corpus_path, question_path, output, manifest):
    corpus = load_official(corpus_path, manifest['official']['corpus_sha256'])
    questions = load_official(question_path, manifest['official']['questions_sha256'])
    by_url = {row['url']: idx for idx, row in enumerate(corpus)}
    temporal = {idx: row for idx, row in enumerate(questions) if row['question_type'] == 'temporal_query'}
    union = sorted({by_url[item['url']] for row in temporal.values() for item in row['evidence_list']})
    expected_doc_ids = [row['corpus_index'] for row in manifest['documents']]
    if len(corpus) != 609 or len(by_url) != 609 or union != expected_doc_ids or len(union) != 305:
        raise ValueError('正式构图语料必须为清单内的 305 篇完整文章')
    if list(temporal) != manifest['question_ids'] or len(temporal) != 583:
        raise ValueError('题集必须为清单内的全部官方 Temporal 583 题')
    docs = {}
    for ref in manifest['documents']:
        idx = ref['corpus_index']
        row = corpus[idx]
        if digest(row['body']) != ref['body_sha256'] or digest(row['url']) != ref['url_sha256']:
            raise ValueError(f'文章正文或 URL 校验失败: {idx}')
        docs[idx] = dict(corpus_index=idx, document_id=ref['document_id'], **row)
    windows = []
    for ref in manifest['windows']:
        doc = docs[ref['corpus_index']]
        body = doc['body'][ref['start']:ref['end']]
        if not body or digest(body) != ref['body_sha256']:
            raise ValueError(f'原文窗口校验失败: {ref["chunk_id"]}')
        windows.append(dict(ref, body=body, url=doc['url'], title=doc['title'], source=doc['source'],
                            published_at=doc['published_at']))
    output.mkdir(parents=True, exist_ok=True)
    question_rows = [dict(question_id=idx, query=row['query']) for idx, row in temporal.items()]
    receipt = {name: write_jsonl(output/name, rows) for name, rows in (
        ('corpus_305.jsonl', docs.values()), ('windows_381.jsonl', windows), ('questions_583.jsonl', question_rows))}
    print(json.dumps(dict(profile=manifest['profile'], documents=len(docs), windows=len(windows),
        questions=len(question_rows), sha256=receipt), ensure_ascii=False, indent=2))


def verify_index(path, manifest):
    """Check an export of the actual raw chunks used by a baseline."""
    fields = ('chunk_id', 'corpus_index', 'start', 'end', 'body_sha256')
    expected = {row['chunk_id']: tuple(row[k] for k in fields) for row in manifest['windows']}
    found = {}
    for line in path.read_text(encoding='utf-8').splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        key = row['chunk_id']
        if key in found:
            raise ValueError(f'实际构图或索引清单有重复窗口: {key}')
        if digest(row['body']) != row['body_sha256']:
            raise ValueError(f'实际窗口正文哈希不符: {key}')
        found[key] = tuple(row[k] for k in fields)
    if expected != found:
        bad = sorted(k for k in expected.keys() & found.keys() if expected[k] != found[k])
        raise ValueError(f'实际来源范围不符: expected={len(expected)}, found={len(found)}, '
                         f'missing={len(expected.keys()-found.keys())}, extra={len(found.keys()-expected.keys())}, '
                         f'drift={len(bad)}, examples={bad[:3]}')
    print(json.dumps(dict(profile=manifest['profile'], status='PASS', windows=len(found),
        documents=len({row[1] for row in found.values()}), export_sha256=sha256(path.read_bytes())), indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    prep = commands.add_parser('prepare')
    for flag in ('corpus', 'questions', 'out'):
        prep.add_argument('--'+flag, type=Path, required=True)
    verify = commands.add_parser('verify-index')
    verify.add_argument('--actual', type=Path, required=True)
    args = parser.parse_args()
    manifest = json.loads(MANIFEST.read_text(encoding='utf-8'))
    if args.command == 'prepare':
        prepare(args.corpus, args.questions, args.out, manifest)
    else:
        verify_index(args.actual, manifest)


if __name__ == '__main__':
    main()
