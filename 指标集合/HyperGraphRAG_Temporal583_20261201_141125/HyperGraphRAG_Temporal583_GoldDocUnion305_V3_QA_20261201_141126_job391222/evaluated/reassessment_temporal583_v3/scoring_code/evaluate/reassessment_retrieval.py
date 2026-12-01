"""Document-ranked delivery and source-verified literal facts, never semantic judging."""
from __future__ import annotations
from collections import Counter, defaultdict
import math

NA = 'NA'


def ranked_metrics(order, references, k):
    top = order[:k]; hits = sum(doc in references for doc in top)
    dcg = sum((doc in references)/math.log2(i+2) for i,doc in enumerate(top))
    idcg = sum(1/math.log2(i+2) for i in range(min(k,len(references))))
    return {'P': hits/k, 'R': hits/len(references) if references else NA,
            'nDCG': dcg/idcg if idcg else NA, 'AllDoc': int(references <= set(top))}


def _unique(items):
    return list(dict.fromkeys(items))


def _doc(source, docs, by_index):
    if not isinstance(source, dict):
        raise ValueError('source_metadata_missing')
    url = source.get('url'); index = source.get('corpus_index')
    if url is None and type(index) is int:
        url = by_index.get(index)
    if url not in docs:
        raise ValueError('source_not_in_frozen_corpus')
    if index is not None and (type(index) is not int or docs[url]['corpus_index'] != index):
        raise ValueError('source_index_url_conflict')
    return url


def _sources(item):
    if item.get('kind') == 'chunk':
        return [item.get('source')]
    return item.get('source_mappings') or []


def _native(prediction, docs, by_index):
    native = prediction.get('native_candidates')
    if not isinstance(native, dict) or not native.get('searches'):
        return None, 'native_search_not_reached_or_missing_log'
    edges = native.get('edges')
    if not isinstance(edges, list):
        return None, 'returned_edge_order_missing'
    if edges and [e.get('rank') for e in edges] != list(range(1,len(edges)+1)):
        return None, 'native_returned_edge_rank_not_trustworthy'
    ordered = []
    try:
        for edge in edges:
            sources = edge.get('source_mappings')
            if not sources:
                raise ValueError('native_edge_original_source_missing')
            ordered.extend(_doc(s,docs,by_index) for s in sources)
    except ValueError as error:
        return None, str(error)
    return _unique(ordered), None


def _delivered(prediction, docs, by_index):
    state = prediction.get('evidence_delivery_state')
    if state == 'NOT_DISPATCHED':
        return [], [], None
    if state not in {'ACCEPTED','HTTP_ACCEPTED_ANSWER_FAILED'}:
        return None, None, 'answer_delivery_not_confirmed'
    if not prediction.get('delivery_verified_against_raw_request'):
        return None, None, 'delivered_objects_not_verified_against_request'
    objects = prediction.get('ordered_delivered_evidence')
    if not isinstance(objects,list):
        return None,None,'ordered_delivered_evidence_missing'
    ordered = []
    try:
        for obj in objects:
            sources = _sources(obj)
            if not sources:
                raise ValueError('delivered_original_source_missing')
            ordered.extend(_doc(s,docs,by_index) for s in sources)
    except ValueError as error:
        return None,None,str(error)
    return _unique(ordered),objects,None


def _literal(objects, references, docs, by_index):
    spans = defaultdict(list); standalone = defaultdict(list); normalized_standalone = defaultdict(list); bad = Counter()
    compact = lambda text:' '.join(text.split())
    for obj in objects:
        if obj.get('derived_summary') or obj.get('kind') not in {'chunk','edge'}:
            continue
        text = obj.get('text','')
        raw = text.split('\n',1)[1] if obj['kind']=='chunk' and '\n' in text else (obj.get('native_edge') or {}).get('sentence')
        if not isinstance(raw,str) or not raw or raw not in text:
            bad['missing_raw_text_in_delivered_object'] += 1; continue
        for source in _sources(obj):
            try:
                url = _doc(source,docs,by_index)
            except ValueError:
                bad['unverifiable_object_source'] += 1; continue
            body = docs[url]['body']; a=source.get('char_start'); b=source.get('char_end')
            if type(a) is int and type(b) is int and 0<=a<b<=len(body) and body[a:b]==raw:
                spans[url].append((a,b))
            elif raw in body:
                standalone[url].append(raw)
            elif compact(raw) in compact(body):
                normalized_standalone[url].append(compact(raw))
            else:
                bad['unverifiable_or_rewritten_span'] += 1
    available = defaultdict(list); available_normalized = defaultdict(list)
    for url, intervals in spans.items():
        merged = []
        for a,b in sorted(intervals):
            if merged and a<=merged[-1][1]:
                merged[-1][1] = max(b,merged[-1][1])
            else:
                merged.append([a,b])
        quotes=[docs[url]['body'][a:b] for a,b in merged]
        available[url].extend(quotes)
        available_normalized[url].extend(compact(quote) for quote in quotes)
    for url,texts in standalone.items():
        available[url].extend(texts)
        available_normalized[url].extend(compact(text) for text in texts)
    for url,texts in normalized_standalone.items():
        available_normalized[url].extend(texts)
    known = hits = normalized_known = normalized_hits = 0
    for reference in references:
        url=reference.get('url');fact=reference.get('fact')
        if url not in docs or not isinstance(fact,str) or not fact.strip():
            continue
        body=docs[url]['body']
        exact_source=fact in body
        normalized_source=compact(fact) in compact(body)
        if exact_source:
            known += 1
            hits += any(fact in quote for quote in available[url])
        if normalized_source:
            normalized_known += 1
            normalized_hits += any(compact(fact) in quote for quote in available_normalized[url])
    return {'literal_fact_recall':hits/known if known else NA,
            'AllLiteralFact_delivered':int(hits==known) if known and known==len(references) else NA,
            'literal_fact_recall_whitespace_normalized':normalized_hits/normalized_known if normalized_known else NA,
            'AllLiteralFact_delivered_whitespace_normalized':int(normalized_hits==normalized_known) if normalized_known and normalized_known==len(references) else NA,
            'reference_facts':len(references),'verifiable_reference_facts':known,'literal_fact_hits':hits,
            'whitespace_normalized_reference_facts':normalized_known,
            'whitespace_normalized_literal_fact_hits':normalized_hits,
            'unverified_delivered_spans':dict(bad)}


def aggregate(rows, keys):
    result = {}
    for key in keys:
        values=[r.get(key,NA) for r in rows];valid=[x for x in values if isinstance(x,(int,float))]
        result[key]={'value':sum(valid)/len(valid) if valid else NA,
                     'valid_denominator':len(valid),'NA_questions':len(values)-len(valid)}
    return result


def evaluate_retrieval(predictions, gold, documents, ks=(5,10,20)):
    docs={d['url']:d for d in documents};by_index={d['corpus_index']:d['url'] for d in documents}
    gold_by_id={g['question_id']:g for g in gold};rows=[]
    metric_keys=[f'{prefix}_{metric}@{k}' for prefix in ('Native','Delivered') for k in ks for metric in ('P','R','nDCG','AllDoc')]
    metric_keys+=['Native_MRR','Delivered_MRR','Delivered_document_P','Delivered_document_R','Delivered_document_F1','AllDoc_delivered',
                  'literal_fact_recall','AllLiteralFact_delivered',
                  'literal_fact_recall_whitespace_normalized','AllLiteralFact_delivered_whitespace_normalized']
    for p in predictions:
        q=p['question_id'];g=gold_by_id[q];refs=g.get('evidence_list')
        row={'question_id':q, **dict.fromkeys(metric_keys,NA)}
        if not isinstance(refs,list) or not refs or any(e.get('url') not in docs for e in refs):
            row.update(NA_reason='reference_document_labels_missing_or_unverifiable');rows.append(row);continue
        G={e['url'] for e in refs}
        native,native_reason=_native(p,docs,by_index)
        delivered,objects,delivery_reason=_delivered(p,docs,by_index)
        row.update(native_NA_reason=native_reason, delivered_NA_reason=delivery_reason,
                   reference_doc_count=len(G), native_doc_order=native, delivered_doc_order=delivered)
        for prefix,order in [('Native',native),('Delivered',delivered)]:
            if order is None:continue
            for k in ks:
                row.update({f'{prefix}_{key}@{k}':value for key,value in ranked_metrics(order,G,k).items()})
            row[prefix+'_MRR']=next((1/(i+1) for i,d in enumerate(order) if d in G),0.0)
        if delivered is not None:
            hits=len(set(delivered)&G);precision=hits/len(delivered) if delivered else 0.0;recall=hits/len(G)
            row.update(Delivered_document_P=precision,Delivered_document_R=recall,
                       Delivered_document_F1=2*precision*recall/(precision+recall) if precision+recall else 0.0,
                       AllDoc_delivered=int(G<=set(delivered)))
            row.update(_literal(objects,refs,docs,by_index))
        rows.append(row)
    aggregated=aggregate(rows,metric_keys)
    verified_cohort={
        key:{'valid_questions':value['valid_denominator'],
             'fraction_of_fixed_583':value['valid_denominator']/len(rows) if rows else NA,
             'unverifiable_questions':value['NA_questions']}
        for key,value in aggregated.items()
    }
    return {
        'questions':len(rows),'K':list(ks),'ranking_unit':'Unique official original documents, first occurrence order',
        'Native_definition':'Projection of returned K1 source-sentence/edge rank through original source mappings. Pre-filter FAISS candidates and K2 expanded chunks are not interleaved into this ranking.',
        'Delivered_definition':'Original sources of the verified, actually injected ordered evidence; chunks and source sentences in message order. No unrendered graph-neighbor associations.',
        'MRR_scope':'Full available document order, not separately truncated at K; optional diagnostic',
        'metrics':aggregated,
        'fixed_583_cohort_coverage':verified_cohort,
        'NA_reasons':{'Native':dict(Counter(r.get('native_NA_reason') or r.get('NA_reason') for r in rows if r.get('native_NA_reason') or r.get('NA_reason'))),
                      'Delivered':dict(Counter(r.get('delivered_NA_reason') or r.get('NA_reason') for r in rows if r.get('delivered_NA_reason') or r.get('NA_reason')))},
        'conditional_metrics':{
            'sentence_precision':{'value':NA,'reason':'No independent non-reference-sentence relevance labels'},
            'sentence_f1':{'value':NA,'reason':'Sentence precision is not labeled'},
            'semantic_all_evidence_chain_accuracy':{'value':NA,'reason':'No independent necessary-proposition, connection and scope labels'},
            'temporal_consistency_constraint_accuracy':{'value':NA,'reason':'No independent temporal role, boundary, scope and decision labels'},
            'All_evidence_Coverage_at_K':{'value':NA,'reason':'Only official reference documents/facts are labeled; see explicitly named AllDoc@K and literal coverage instead'},
        },
        'literal_matching':'Primary: exact raw fact substring in actually delivered exact same-source spans; merge only overlapping/adjacent spans within the same URL. Supplement: whitespace-normalized matches, reported separately. Never bridge gaps or documents; exclude derived summaries.',
        'per_question':rows,
    }
