"""Pure V3 document/literal metrics and auditable NA aggregation."""
from collections import defaultdict
import math


def ordered_unique(values):
    return list(dict.fromkeys(values))


def document_metrics(ranking,gold):
    if not gold or ranking is None:
        return None
    assert len(set(ranking))==len(ranking)
    result={}
    for k in (5,10,20):
        chosen=ranking[:k]
        hit=len(set(chosen)&gold)
        dcg=sum(1/math.log2(i+2) for i,doc in enumerate(chosen) if doc in gold)
        idcg=sum(1/math.log2(i+2) for i in range(min(k,len(gold))))
        result.update({f'P@{k}':hit/k,f'R@{k}':hit/len(gold),f'nDCG@{k}':dcg/idcg,
                       f'AllDoc@{k}':int(gold<=set(chosen))})
    hit=len(set(ranking)&gold)
    p=hit/len(ranking) if ranking else 0
    r=hit/len(gold)
    result.update(P_full=p,R_full=r,F1_full=2*p*r/(p+r) if p+r else 0,
                  AllDoc_delivered=int(gold<=set(ranking)),
                  MRR_full=next((1/(i+1) for i,d in enumerate(ranking) if d in gold),0))
    return result


def aggregate(values,total=583):
    known=[float(v) for v in values if v is not None]
    assert len(values)==total
    return {'available_case_mean':sum(known)/len(known) if known else None,
        'valid_questions':len(known),'unknown_questions':total-len(known),'total_questions':total,
        'verified_question_coverage_583':len(known)/total,
        'verified_contribution_583':sum(known)/total,
        'interpretation':'verified_contribution is a lower bound for [0,1] metrics; unknown cases are not semantic zeros'}


def literal_metrics(sources,facts,documents):
    """Match exact raw substrings in unioned continuous delivered spans per article."""
    by_url={d['url']:idx for idx,d in documents.items()}
    ranges=defaultdict(list)
    for source in sources or []:
        doc=source['corpus_index']
        start,end=source['char_start'],source['char_end']
        assert doc in documents and source['url']==documents[doc]['url']
        assert 0<=start<end<=len(documents[doc]['body'])
        ranges[doc].append((start,end))
    spans=defaultdict(list)
    for doc,intervals in ranges.items():
        merged=[]
        for start,end in sorted(intervals):
            if merged and start<=merged[-1][1]:
                merged[-1]=(merged[-1][0],max(end,merged[-1][1]))
            else:
                merged.append((start,end))
        spans[doc]=[documents[doc]['body'][start:end] for start,end in merged]
    flags,normalized=[],[]
    unknown=0
    missing_from_article=0
    details=[]
    for fact in facts or []:
        value=fact.get('fact')
        doc=by_url.get(fact.get('url'))
        if doc is None or not isinstance(value,str) or not value:
            unknown+=1
            details.append({'source_verified':False,'literal_hit':None,'whitespace_normalized_hit':None})
            continue
        if value not in documents[doc]['body']:
            missing_from_article+=1
        exact=any(value in text for text in spans[doc]) if sources is not None else None
        normalized_hit=any(' '.join(value.split()) in ' '.join(text.split()) for text in spans[doc]) if sources is not None else None
        flags.append(exact)
        normalized.append(normalized_hit)
        details.append({'source_verified':True,'corpus_index':doc,'literal_hit':exact,
                        'whitespace_normalized_hit':normalized_hit})
    ready=bool(flags) and sources is not None
    return {'strict_literal_fact_recall':sum(flags)/len(flags) if ready else None,
        'AllLiteralFact_delivered':int(all(flags)) if ready and not unknown else None,
        'whitespace_normalized_fact_recall_appendix':sum(normalized)/len(normalized) if ready else None,
        'AllWhitespaceNormalizedFact_appendix':int(all(normalized)) if ready and not unknown else None,
        'verifiable_facts':len(flags),'unverifiable_facts':unknown,'facts_not_literal_in_full_article':missing_from_article,
        'fact_details':details}
