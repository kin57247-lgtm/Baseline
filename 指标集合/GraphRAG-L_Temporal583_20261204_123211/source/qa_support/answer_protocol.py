"""Gold-free GraphRAG short-answer acceptance; frozen from validated V3 rules."""
import json
import re

VERSION = 'graphrag-v3-short-answer-20261203-v1'
ANSWER_FIELDS = ('final_answer', 'short_answer', 'answer')
ABSTENTION = 'Insufficient evidence'
AUX = r'did|does|do|is|are|was|were|has|have|had|can|could|will|would|should'
WH = r'which|what|who|when|where|how'
PAIRS = (
    ('consistent', 'inconsistent'), ('consistent', 'changed'), ('consistent', 'change'),
    ('consistent', 'unchanged'), ('changed', 'unchanged'), ('change', 'no change'),
    ('earlier', 'later'), ('before', 'after'), ('same', 'different'),
    ('increase', 'decrease'), ('increased', 'decreased'), ('yes', 'no'),
    ('agree','disagree'), ('agreement','disagreement'),
    ('larger','smaller'), ('successful','unsuccessful'), ('change','consistency'),
    ('a win','a loss'), ('win','loss'),
)
BOUNDARIES = ',.:!?;—–-，。：！？；'


def _pair(text):
    found = []
    for a,b in PAIRS:
        for first,second in ((a,b),(b,a)):
            pattern = r'\b(' + re.escape(first) + r')\s*(?:/|\bor\b)\s*(' + re.escape(second) + r')\b'
            match = re.search(pattern,text,flags=re.I)
            if match:
                found.append((match.start(), [match.group(1),match.group(2)]))
    if found:
        return sorted(found,key=lambda x:x[0])[-1][1]
    return None


def _single(text):
    labels = _pair(text)
    boundary = r'(?:^|[,;:]|\n)[\s\"”’\)]*'
    initial = re.match(r'\s*(' + AUX + r')\b',text,flags=re.I)
    boolean_heads = list(re.finditer(boundary + r'(' + AUX + r')\b',text,flags=re.I))
    wh_heads = list(re.finditer(boundary + r'(' + WH + r')\b',text,flags=re.I))
    # A trailing standalone "A or B?" clarifies the preceding question;
    # proper-name options are retained verbatim, without label synonym mapping.
    if labels is None:
        tail = re.search(r'\?\s+([^?\n]{1,80}?)\s+or\s+([^?\n]{1,80}?)\s*\?\s*$',text,flags=re.I)
        if tail and all(len(s.split()) <= 6 for s in tail.groups()):
            labels = [s.strip() for s in tail.groups()]
    if labels is None and wh_heads and not(initial or boolean_heads):
        tail = re.search(r',\s*([^,?]{1,180}?)\s+or\s+([^,?]{1,180}?)\s*\?\s*$',text,flags=re.I)
        if tail and all(len(s.split())<=24 for s in tail.groups()):
            labels = [s.strip().strip(chr(34)+chr(39)) for s in tail.groups()]
    if labels:
        return {'kind':'labels','allowed':labels,'query':text,'basis':'explicit_question_options'}
    if initial or boolean_heads:
        return {'kind':'labels','allowed':['Yes','No',ABSTENTION],'query':text,'basis':'boolean_question_head'}
    return {'kind':'open','allowed':None,'query':text,'basis':'open_or_no_unique_closed_label_head'}


def question_protocol(query):
    parts = [p.strip() for p in re.split(r'(?<=\?)\s+',query.strip()) if p.strip()]
    if not parts:
        parts = [query.strip()]
    # A bare option fragment is not a second independent subquestion.
    while len(parts) > 1:
        last = parts[-1]
        head = re.search(r'(?:^|[,;:]|\n)\s*(?:' + AUX + '|' + WH + r')\b',last,flags=re.I)
        if head or not re.search(r'\bor\b|/',last,flags=re.I):
            break
        parts[-2:] = [parts[-2] + ' ' + parts[-1]]
    subquestions = [_single(part) for part in parts]
    return {'version':VERSION,'kind':'compound' if len(parts)>1 else subquestions[0]['kind'],
            'subquestions':subquestions,'answer_separator':'; ',
            'compound_policy':'all_subanswers_required_in_question_order',
            'open_first_line_max_whitespace_tokens':12}


def _unwrap(text):
    recovered = False
    text = text.strip()
    for _ in range(3):
        for marker in ('**','__',chr(96)):
            if text.startswith(marker) and text.endswith(marker) and len(text)>2*len(marker):
                text = text[len(marker):-len(marker)].strip()
                recovered = True
                break
        else:
            break
    return text,recovered


def _head(text, allowed):
    """Whitespace alone is never a boundary after a permitted closed label."""
    text,wrapped = _unwrap(text)
    for label in sorted(allowed,key=len,reverse=True):
        candidate = text
        label_wrapped = False
        for marker in ('**','__',chr(96)):
            pattern = re.escape(marker) + re.escape(label) + re.escape(marker)
            match = re.match(pattern,candidate,flags=re.I)
            if match:
                candidate = label + candidate[match.end():]
                label_wrapped = True
                break
        if candidate[:len(label)].casefold() != label.casefold():
            continue
        suffix = candidate[len(label):]
        trimmed = suffix.lstrip()
        if not trimmed or trimmed[0] in BOUNDARIES:
            explanation = trimmed.lstrip(BOUNDARIES+' ').strip()
            return label,explanation,wrapped or label_wrapped,candidate
    return None,None,wrapped,text


def _value(text, subquestion, explicit=False):
    text,wrapped = _unwrap(text)
    if subquestion['kind']=='open':
        first = next((line.strip() for line in text.splitlines() if line.strip()),'')
        if not first:
            return None,'empty_open_answer',wrapped,None
        if not explicit and len(first.split())>12:
            return None,'open_first_line_exceeds_12_tokens',wrapped,None
        if re.match(r'^(because\b|according to\b|the article\b|the evidence\b|i think\b|it appears\b)',first,flags=re.I):
            return None,'open_explanation_without_unique_answer',wrapped,None
        if not explicit and re.search(r'\bi (?:do not|don.t) know\b|\bcannot determine\b',first,flags=re.I):
            return None,'unregistered_abstention_phrase',wrapped,None
        return (text if explicit else first),'accepted_open_answer',wrapped,None
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    if explicit and len(lines)>1:
        return None,'multiline_explicit_closed_answer',wrapped,None
    first = lines[0] if lines else ''
    label,tail,wrapped_head,prepared = _head(first,subquestion['allowed'])
    if label is None:
        return None,'no_allowed_complete_label_at_answer_head',wrapped or wrapped_head,None
    # Only immediately listed independent labels are checked. No searching in explanations.
    remainder = prepared[len(label):].lstrip()
    remainder = remainder.lstrip(BOUNDARIES+' ').strip()
    if remainder:
        another,_,_,_ = _head(remainder,subquestion['allowed'])
        if another is not None:
            return None,'multiple_independently_listed_labels',wrapped or wrapped_head,None
    return label,'accepted_allowed_label',wrapped or wrapped_head,tail or None


def _unique_object(pairs):
    result = {}
    for key,value in pairs:
        if key in result:
            raise ValueError('duplicate_json_field')
        result[key] = value
    return result


def extract_answer(content, protocol, finish_reason='stop'):
    base = {'prediction_status':'UNPARSED','final_answer':None,'explanation':None,
            'parse_rule':VERSION,'parse_reason':None,'recovered_format':False,
            'raw_format_accepted':False,'answer_location':None,'refusal':False,'all_abstention':False}
    def fail(reason,status='UNPARSED'):
        return {**base,'prediction_status':status,'parse_reason':reason}
    if finish_reason is not None and finish_reason not in ('stop','eos','end_turn'):
        return fail('non_normal_finish_reason:'+str(finish_reason),'TRUNCATED')
    if not isinstance(content,str) or not content.strip():
        return fail('no_response_content','EMPTY')
    if finish_reason is None:
        return fail('missing_finish_reason')
    text = content.strip()
    fence = chr(96)*3
    recovery = []
    if text.startswith(fence):
        match = re.fullmatch(re.escape(fence)+r'(?:text|json)?\s*\n(.*?)\n'+re.escape(fence),text,flags=re.S)
        if not match or fence in match.group(1):
            return fail('unpaired_or_nested_response_fence')
        text = match.group(1).strip()
        recovery.append('paired_whole_response_fence')
    explicit = False
    values = []
    if text.startswith('{'):
        try:
            obj = json.loads(text,object_pairs_hook=_unique_object)
        except ValueError as exc:
            return fail('invalid_or_duplicate_json_fields')
        if not isinstance(obj,dict):
            return fail('json_not_an_object')
        values = [obj[k] for k in ANSWER_FIELDS if k in obj]
        if not values or any(not isinstance(value,str) for value in values):
            return fail('no_unique_string_answer_field')
        explicit = True
        base['answer_location'] = 'explicit_json_answer_field'
        base['explanation'] = obj.get('explanation') if isinstance(obj.get('explanation'),str) else None
        if any(key in obj for key in ('sub_answers','answers')):
            for sub_key in ('sub_answers','answers'):
                if sub_key not in obj:
                    continue
                sub = obj[sub_key]
                if not isinstance(sub,list) or not all(isinstance(x,str) for x in sub) or len(sub)!=len(protocol['subquestions']):
                    return fail('invalid_or_incomplete_explicit_subanswers')
                values.append('; '.join(sub))
    else:
        matches = list(re.finditer(r'^\s*(?:final[_ ]answer|short[_ ]answer|answer)\s*:\s*(.*?)\s*$',text,flags=re.I|re.M))
        if len(matches)>1:
            return fail('duplicate_or_multiple_final_answer_markers')
        if matches:
            values = [matches[0].group(1)]
            explicit = True
            base['answer_location'] = 'explicit_answer_marker_line'
        else:
            values = [next((line.strip() for line in text.splitlines() if line.strip()),'')]
            base['answer_location'] = 'first_nonempty_response_line'
    parsed_values,notes,explanations = [],[],[]
    for value in values:
        if len(protocol['subquestions'])>1:
            parts = re.split(r'[;；]',value.strip())
            if len(parts)!=len(protocol['subquestions']):
                return fail('compound_subanswer_count_or_separator_mismatch')
        else:
            parts = [value]
        answers = []
        for part,subquestion in zip(parts,protocol['subquestions']):
            answer,reason,wrapped,explanation = _value(part,subquestion,explicit)
            if answer is None:
                return fail(reason)
            answers.append(answer)
            notes.append(reason)
            if wrapped:
                recovery.append('paired_markdown_shell')
            if explanation:
                recovery.append('punctuation_separated_explanation')
                explanations.append(explanation)
        parsed_values.append('; '.join(answers))
    if len(set(parsed_values))!=1:
        return fail('conflicting_total_or_subanswers')
    final = parsed_values[0]
    if explicit:
        recovery.append('explicit_answer_location')
    components = final.split('; ')
    refusal = [answer.casefold()==ABSTENTION.casefold() for answer in components]
    base.update(prediction_status='OK',final_answer=final,
        parse_reason=';'.join(sorted(set(notes+recovery))),
        recovered_format=bool(recovery),raw_format_accepted=not recovery,
        refusal=any(refusal),all_abstention=all(refusal))
    if not base['explanation'] and explanations:
        base['explanation']='; '.join(explanations)
    return base
