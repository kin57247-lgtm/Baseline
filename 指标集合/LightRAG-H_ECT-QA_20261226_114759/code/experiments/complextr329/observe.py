"""Observe native searches and actual prompt context without changing selection."""
from contextlib import contextmanager, ExitStack
from time import perf_counter
from unittest.mock import patch
from lightrag import operate


def edge(row):
    return list(row['src_tgt']) if 'src_tgt' in row else [row['src_id'], row['tgt_id']]


def selection(before, after):
    return dict(before=len(before), kept=len(after), dropped=[x for x in before if x not in after])


@contextmanager
def observe(rag, session, index: dict, trace: dict):
    native = trace['native'] = dict(document_ids=None, reason='Hybrid ranks graph objects only')
    drops = trace['drops'] = dict(outside_vector_top_k='NA: not returned by native vector stores')
    delivery = trace['delivered'] = dict(document_ids=None)
    truncate = operate._apply_token_truncation
    build_context = operate._build_context_str
    process = operate.process_chunks_unified
    sources = []

    def vector_query(method, name):
        async def query(*args, **kwargs):
            rows = await method(*args, **kwargs)
            native[name] = [{k: float(row[k]) if k == 'distance' else row[k]
                             for k in ('id', 'entity_name', 'src_id', 'tgt_id', 'distance')
                             if k in row} for row in rows]
            return rows
        return query

    def record_chunks(method):
        async def call(*args, **kwargs):
            result = await method(*args, **kwargs)
            sources.extend(x['chunk_id'] for x in result)
            return result
        return call

    async def quotas(search, *args, **kwargs):
        result = await truncate(search, *args, **kwargs)
        for name, key in [('entities', lambda r: r['entity_name']), ('relations', edge)]:
            drops[name] = selection([key(x) for x in search['final_' + name]],
                                    [key(x) for x in result['filtered_' + name]])
        return result

    async def chunks(**kwargs):
        before = [x['chunk_id'] for x in kwargs['unique_chunks']]
        result = await process(**kwargs)
        cap = kwargs['query_param'].chunk_top_k
        kept = [x['chunk_id'] for x in result]
        drops['duplicate_chunks'] = [x for i, x in enumerate(sources) if x in sources[:i]]
        drops['chunk_top_k'] = selection(before, before[:cap])
        drops['chunk_token_budget'] = selection(before[:cap], kept)
        delivery.update(windows=[index[x] for x in kept],
                        document_ids=list(dict.fromkeys(index[x]['document_id'] for x in kept)))
        return result

    async def context(**kwargs):
        result = await build_context(**kwargs)
        session.evidence = result[0]
        delivery['context'] = session.evidence
        return result

    with ExitStack() as stack:
        for obj, name in [(rag.entities_vdb, 'entities'), (rag.relationships_vdb, 'relations')]:
            stack.enter_context(patch.object(obj, 'query', vector_query(obj.query, name)))
        for name in ('_find_related_text_unit_from_entities', '_find_related_text_unit_from_relations'):
            stack.enter_context(patch.object(operate, name, record_chunks(getattr(operate, name))))
        for key, hook in [('_apply_token_truncation', quotas), ('_build_context_str', context),
                          ('process_chunks_unified', chunks)]:
            stack.enter_context(patch.object(operate, key, hook))
        original = operate._build_query_context

        async def timed(*args, **kwargs):
            start = perf_counter()
            try:
                return await original(*args, **kwargs)
            finally:
                trace['retrieval_s'] = perf_counter() - start
        stack.enter_context(patch.object(operate, '_build_query_context', timed))
        yield
    delivery['request_sent'] = session.sent
    delivery['request_id'] = session.response_id
    if not session.sent:
        delivery['document_ids'] = []
