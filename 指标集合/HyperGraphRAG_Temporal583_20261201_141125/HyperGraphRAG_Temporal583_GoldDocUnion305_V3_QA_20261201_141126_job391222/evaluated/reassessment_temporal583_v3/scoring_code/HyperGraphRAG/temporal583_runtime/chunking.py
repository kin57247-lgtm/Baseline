"""Shared 1200/100 o200k_base rule with exact Unicode source coordinates."""
import bisect
import hashlib
import os
from pathlib import Path
import tiktoken

os.environ.setdefault('TIKTOKEN_CACHE_DIR', str(Path(__file__).resolve().parents[2] / '.cache/tiktoken'))


def article_chunks(body, max_tokens=1200, overlap=100):
    if not 0 <= overlap < max_tokens:
        raise ValueError("Require 0 <= overlap < max_tokens")
    encoding = tiktoken.get_encoding("o200k_base")
    tokens = encoding.encode(body, disallowed_special=())
    byte_to_char = {0: 0}
    byte_offset = 0
    for index, char in enumerate(body):
        byte_offset += len(char.encode("utf-8"))
        byte_to_char[byte_offset] = index + 1
    boundaries = {0: 0}
    byte_offset = 0
    for index, token in enumerate(tokens):
        byte_offset += len(encoding.decode_single_token_bytes(token))
        if byte_offset in byte_to_char:
            boundaries[index + 1] = byte_to_char[byte_offset]
    valid = sorted(boundaries)
    start = 0
    previous_end = 0
    while start < len(tokens):
        end_i = bisect.bisect_right(valid, min(start + max_tokens, len(tokens))) - 1
        end = valid[end_i]
        while end > start:
            content = body[boundaries[start]:boundaries[end]]
            count = len(encoding.encode(content, disallowed_special=()))
            if count <= max_tokens:
                break
            end_i -= 1
            end = valid[end_i]
        if end <= start:
            raise ValueError("Cannot fit a Unicode codepoint into chunk budget")
        yield {"content": content, "char_start": boundaries[start], "char_end": boundaries[end],
               "token_start": start, "token_end": end, "tokens": count,
               "overlap_with_previous_tokens": max(0, previous_end - start)}
        if end == len(tokens):
            break
        # Round forward only where a token boundary splits a Unicode codepoint.
        next_i = bisect.bisect_left(valid, max(start + 1, end - overlap))
        previous_end, start = end, valid[next_i]


def prepare_documents(documents, metadata):
    """Keep native content IDs plus ALL original source occurrences, without strip()."""
    docs = {}; chunks = {}; occurrences = []
    for doc in documents:
        body = doc['body']
        expected = hashlib.sha256(body.encode()).hexdigest()
        if doc['body_sha256'] != expected:
            raise ValueError('Article body hash changed: ' + doc['doc_id'])
        if not body.strip():
            raise ValueError('Empty original article: ' + doc['doc_id'])
        full_id = 'doc-' + hashlib.md5(body.encode()).hexdigest()
        source = {k: doc[k] for k in ('doc_id', 'corpus_index', 'url', 'body_sha256')}
        source['public_metadata'] = metadata[doc['doc_id']]
        if full_id not in docs:
            docs[full_id] = {'content': body, 'source_mappings': []}
        elif docs[full_id]['content'] != body:
            raise ValueError('Document content-hash collision')
        docs[full_id]['source_mappings'].append(source)
        for order, fragment in enumerate(article_chunks(body)):
            content = fragment['content']
            if body[fragment['char_start']:fragment['char_end']] != content:
                raise ValueError('Chunk source span mismatch')
            chunk_id = 'chunk-' + hashlib.md5(content.encode()).hexdigest()
            mapping = {**source, **{k: v for k, v in fragment.items() if k != 'content'},
                       'full_doc_id': full_id, 'chunk_id': chunk_id,
                       'source_chunk_id': 'source-chunk-' + str(len(occurrences)).zfill(5),
                       'chunk_order_index': order, 'span_unit': 'unicode_codepoint_half_open',
                       'content_sha256': hashlib.sha256(content.encode()).hexdigest()}
            occurrences.append(mapping)
            if chunk_id not in chunks:
                chunks[chunk_id] = {**fragment, 'full_doc_id': full_id,
                                    'chunk_order_index': order, 'source_mappings': []}
            elif chunks[chunk_id]['content'] != content:
                raise ValueError('Chunk content-hash collision')
            chunks[chunk_id]['source_mappings'].append(mapping)
    return docs, chunks, occurrences
