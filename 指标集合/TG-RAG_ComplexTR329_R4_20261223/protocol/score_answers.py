"""Offline final-answer scoring; no extraction by Gold and no model calls.

Common_* are normalized string/token metrics. ComplexTR additionally reports
the unchanged official DyG short_eval protocol, including its multi-answer
coverage behavior. These are different metric families.
"""
import argparse
from collections import Counter
import importlib.util
import json
from pathlib import Path
import re
import string


def normalize(value):
    value=str(value or '').lower()
    value=''.join(c for c in value if c not in string.punctuation)
    return ' '.join(re.sub(r'\b(a|an|the)\b',' ',value).split())


def common_score(prediction, gold):
    pred=normalize(prediction);ref=normalize(gold)
    a=pred.split();b=ref.split();overlap=sum((Counter(a)&Counter(b)).values())
    precision=overlap/len(a) if a else 0.0
    recall=overlap/len(b) if b else 0.0
    f1=2*precision*recall/(precision+recall) if precision+recall else 0.0
    return dict(EM=int(pred==ref),Precision=precision,Recall=recall,F1=f1,
        Accuracy_contains_gold=int(bool(ref) and ref in pred))


def read_jsonl(path):
    return [json.loads(v) for v in Path(path).read_text(encoding='utf-8-sig').splitlines() if v.strip()]


def score(root,dataset,prediction_path):
    root=Path(root)
    label_name='temporal583_labels.jsonl' if dataset=='Temporal583' else 'complextr329_labels.jsonl'
    labels=read_jsonl(root/'evaluation'/label_name)
    expected=583 if dataset=='Temporal583' else 329
    assert len(labels)==expected
    supplied=read_jsonl(prediction_path);predictions={str(v['query_id']):v for v in supplied}
    if len(predictions)!=len(supplied):raise ValueError('DUPLICATE_PREDICTION_ID')
    if not set(predictions)<={str(v['query_id']) for v in labels}:raise ValueError('UNKNOWN_PREDICTION_ID')
    per=[];raw_predictions=[];gold_values=[]
    for label in labels:
        qid=str(label['query_id']);record=predictions.get(qid,{})
        state=record.get('status','PARSED' if 'final_answer' in record else 'MISSING')
        answer=record.get('final_answer') or ''
        if state in ('UNPARSED','FAILED','UNKNOWN','MISSING','NOT_SENT'):answer=''
        if answer and 'raw_response' in record and 'start' in record and 'end' in record:
            if record['raw_response'][record['start']:record['end']]!=answer:
                raise ValueError('FINAL_ANSWER_IS_NOT_A_COPIED_RESPONSE_SPAN:'+qid)
        metrics=common_score(answer,label['answer'])
        row=dict(query_id=qid,status=state,final_answer=answer,**metrics)
        if 'original_reference_answers' in label:
            references=label['original_reference_answers'];pred=normalize(answer)
            hits=sum(bool(normalize(v)) and normalize(v) in pred for v in references)
            row.update(OriginalReference_ANY=int(hits>0),
                OriginalReference_ALL=int(bool(references) and hits==len(references)),
                OriginalReference_coverage=hits/len(references) if references else 0.0)
        per.append(row)
        raw_predictions.append(answer);gold_values.append(label['answer'])
    common={k:sum(v[k] for v in per)*100/expected for k in ('EM','Precision','Recall','F1','Accuracy_contains_gold')}
    report=dict(dataset=dataset,denominator=expected,Common_percent=common,
        Common_correct_contains_gold=sum(v['Accuracy_contains_gold'] for v in per),
        statuses=dict(Counter(v['status'] for v in per)),per_question=per,
        answer_extraction_not_performed_by_this_scorer=True,network_calls=0,model_calls=0)
    if dataset=='ComplexTR329':
        report['OriginalReference_percent']={k:sum(v[k] for v in per)*100/expected
            for k in ('OriginalReference_ANY','OriginalReference_ALL','OriginalReference_coverage')}
        report['OriginalReference_note']='Original 70 multi-answer items are flattened to their first answer in released scalar Gold; diagnostics do not replace the historical primary score.'
        # The source is the official file at the pinned commit, copied verbatim.
        import pandas as pd
        path=root/'native_dyg_evaluate.py'
        spec=importlib.util.spec_from_file_location('handoff_native_dyg_evaluator',path)
        module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
        metrics,frame=module.Evaluator().short_eval(pd.DataFrame(dict(answer=gold_values,output=raw_predictions)))
        report['DyG_native_percent']=metrics
        report['DyG_native_correct']=int(frame['accuracy'].sum())
        report['DyG_native_note']='Multi-answer P/R/F1 are coverage ratios; EM follows official short_eval, not Common token metrics.'
    return report


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset',choices=['Temporal583','ComplexTR329'],required=True)
    parser.add_argument('--predictions',required=True,help='JSONL: query_id/status/final_answer; optional raw_response/start/end')
    parser.add_argument('--output',required=True)
    args=parser.parse_args()
    result=score(Path(__file__).resolve().parent,args.dataset,args.predictions)
    Path(args.output).write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print(json.dumps({k:v for k,v in result.items() if k!='per_question'},ensure_ascii=False))
