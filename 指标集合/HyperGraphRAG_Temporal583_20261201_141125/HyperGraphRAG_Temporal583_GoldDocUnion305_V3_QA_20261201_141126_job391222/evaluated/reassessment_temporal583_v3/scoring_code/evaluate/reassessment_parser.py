"""Gold-blind question protocols and deterministic recovery of existing replies."""
from __future__ import annotations
import json
import re


def _question_parts(query):
    # A trailing 'A or B?' choice is not an independent question.
    start = r'(?:between|after|before|considering|did|do|does|was|were|is|are|has|have|had|can|could|will|would|which|what|who|when|where|how)\b'
    return [p.strip() for p in re.split(r'(?<=\?)\s+(?=' + start + ')', query, flags=re.I) if p.strip()]


def _choice_text(text):
    text = text.strip().rstrip('?.!').strip()
    for a, b in [('\"', '\"'), ("'", "'"), ('“', '”'), ('‘', '’')]:
        if text.startswith(a) and text.endswith(b):
            text = text[len(a):-len(b)].strip()
    return text


def question_protocol(query, rules):
    parts = []
    for text in _question_parts(query):
        choices = []
        matches = []
        for a, b in rules['explicit_option_pairs']:
            pattern = r'\b(' + re.escape(a) + r'|'+re.escape(b)+r')\s*(?:or|/)\s*(' + re.escape(a)+r'|'+re.escape(b)+r')\b'
            for match in re.finditer(pattern, text, re.I):
                if match[1].casefold() != match[2].casefold():
                    matches.append((match.start(), [match[1].capitalize(), match[2].capitalize()]))
        if matches:
            choices = max(matches, key=lambda item: item[0])[1]
            kind = 'explicit_labels'
        else:
            # Named choices are taken verbatim from the question, never from Gold.
            tail = re.search(r'(?:,|\?)\s*([^,?;]+?)\s+or\s+([^,?;]+)\?\s*$', text, re.I)
            if tail and re.search(r'\bwhich\b', text, re.I):
                choices = [_choice_text(tail[1]), _choice_text(tail[2])]
                if any(not x or len(x.split()) > 16 for x in choices):
                    choices = []
            if choices:
                kind = 'explicit_choices'
            elif re.match(r'^(did|do|does|was|were|is|are|has|have|had|can|could|will|would|should)\b',text,re.I) or re.search(r',\s*(did|do|does|was|were|is|are|has|have|had|can|could|will|would|should)\b',text,re.I):
                kind = 'boolean'
                choices = list(rules['boolean_labels'])
            elif re.search(r'\b(which|what|who|when|where|how many|how much)\b', text, re.I):
                kind = 'open'
            elif re.search(r'\b(did|do|does|was|were|is|are|has|have|had|can|could|will|would|should)\b',text,re.I):
                kind = 'boolean'
                choices = list(rules['boolean_labels'])
            else:
                kind = 'unresolved'
        parts.append({'query': text, 'kind': kind, 'allowed_labels': choices + [rules['abstention_label']],
                      'options_source': 'query_and_declared_protocol_only'})
    return {'query': query, 'parts': parts, 'composite': len(parts) > 1,
            'requires_manual_review': not parts or any(p['kind'] == 'unresolved' for p in parts)}


def _unwrap(text):
    text = text.strip()
    changes = []
    if text.startswith('```'):
        match = re.fullmatch(r'```(?:json|text)?[ \t]*\n([\s\S]*?)\n```', text, re.I)
        if not match:
            raise ValueError('unpaired_or_ambiguous_code_fence')
        inner = match[1].strip()
        if not inner.startswith('{') and len([l for l in inner.splitlines() if l.strip()]) != 1:
            raise ValueError('code_fence_has_multiple_reply_lines')
        text = inner
        changes.append('paired_code_fence')
    # Only paired shells at the start are removed, never arbitrary Markdown.
    for _ in range(4):
        found = False
        for marker in ('**', '__', '`', '*', '_'):
            if text.startswith(marker):
                pos = text.find(marker, len(marker))
                if pos < 0:
                    raise ValueError('unpaired_markdown_shell')
                text = text[len(marker):pos] + text[pos+len(marker):]
                changes.append('paired_markdown_shell')
                found = True
                break
        if not found:
            break
    return text.strip(), changes


def _head_label(text, labels, rules):
    for label in sorted(labels, key=len, reverse=True):
        if not text.casefold().startswith(label.casefold()):
            continue
        rest = text[len(label):]
        if not rest.strip():
            return label, ''
        trimmed = rest.lstrip(' \t')
        if trimmed and trimmed[0] in rules['label_explanation_punctuation']:
            if trimmed[0]=='-' and rules.get('ascii_hyphen_requires_spaces') and not re.match(r'^[ \t]+-[ \t]+',rest):
                continue
            return label, trimmed[1:].strip()
    return None, None


def _one(text, part, rules, explicit=False):
    text, changes = _unwrap(text)
    if not text:
        raise ValueError('empty_answer')
    abstain, remainder = _head_label(text, rules['abstention_forms'], rules)
    if abstain:
        return rules['abstention_label'], remainder or None, changes, True
    if part['kind'] == 'unresolved':
        raise ValueError('question_protocol_requires_review')
    if part['kind'] != 'open':
        label, remainder = _head_label(text, part['allowed_labels'], rules)
        if label is None:
            raise ValueError('no_complete_allowed_label_at_start')
        # Only independently listed labels can contradict the head. Do not scan prose.
        for segment in re.split(r'[;；\n]', remainder or ''):
            candidate, _ = _unwrap(segment)
            other, tail = _head_label(candidate, part['allowed_labels'], rules)
            if other and not (tail or '').strip():
                raise ValueError('multiple_independently_listed_answers')
        return label, remainder or None, changes, label == rules['abstention_label']
    if '\n' in text or ';' in text or '；' in text:
        raise ValueError('open_answer_has_multiple_parts')
    if not explicit and len(text.split()) > rules['open_answer_max_words']:
        raise ValueError('open_answer_exceeds_word_limit')
    if any(text.casefold().startswith(x) for x in rules['open_explanation_prefixes']):
        raise ValueError('open_reply_is_explanation_not_unique_answer')
    if not explicit and (re.search(r'\b(because|therefore)\b', text, re.I) or '—' in text):
        raise ValueError('open_reply_contains_unseparated_explanation')
    return text, None, changes, False


def _parts_answer(value, protocol, rules, explicit=False):
    parts = protocol['parts']
    if isinstance(value, list):
        strings = value
    elif isinstance(value, str):
        strings = re.split(r'[;；]', value) if len(parts) > 1 else [value]
    else:
        raise ValueError('answer_field_is_not_text_or_ordered_list')
    if len(strings) != len(parts) or any(not isinstance(s, str) for s in strings):
        raise ValueError('independent_subquestion_answer_count_mismatch')
    answers, explanations, changes, abstentions = [], [], [], []
    for text, part in zip(strings, parts):
        answer, explanation, edits, abstention = _one(text.strip(), part, rules, explicit)
        answers.append(answer); explanations.append(explanation); changes.extend(edits); abstentions.append(abstention)
    return rules['composite_separator'].join(answers), explanations, changes, abstentions


def parse_reply(raw, protocol, rules, *, status='OK', finish_reason='stop'):
    """Accept text only from an already completed transport record; never accepts Gold."""
    result = {'prediction_status': status, 'final_answer': None, 'explanation': None,
              'parse_rule': None, 'parse_reason': None, 'recovered_format': False,
              'raw_format_pass': False, 'abstention': False, 'all_parts_abstained': False,
              'raw_answer': raw, 'finish_reason': finish_reason}
    if status != 'OK':
        result['parse_reason'] = 'original_transport_or_pipeline_status_preserved'
        return result
    if finish_reason in rules['truncated_finish_reasons']:
        result.update(prediction_status='TRUNCATED', parse_reason='non_normal_finish_reason')
        return result
    if finish_reason not in rules['normal_finish_reasons']:
        result.update(prediction_status='UNPARSED', parse_reason='missing_or_unregistered_finish_reason')
        return result
    if not isinstance(raw, str) or not raw.strip():
        result.update(prediction_status='EMPTY', parse_reason='no_response_content')
        return result
    try:
        text, shells = _unwrap(raw)
        explanation = None
        subanswers = None
        preceding_head = None
        explicit = False
        if text.startswith('{'):
            def pairs(items):
                output = {}
                for key, value in items:
                    if key in output:
                        raise ValueError('duplicate_json_field')
                    output[key] = value
                return output
            payload = json.loads(text, object_pairs_hook=pairs)
            fields = [key for key in rules['answer_fields'] if key in payload]
            if len(fields) != 1:
                raise ValueError('missing_or_multiple_explicit_answer_fields')
            value = payload[fields[0]]
            explicit = True
            rule = 'unique_json_answer_field:' + fields[0]
            explanation = {k: payload[k] for k in rules['explanation_fields'] if k in payload} or None
            subs = [payload[k] for k in rules['subanswer_fields'] if k in payload]
            if len(subs) > 1:
                raise ValueError('multiple_subanswer_fields')
            subanswers = subs[0] if subs else None
        else:
            names = '|'.join(re.escape(x) for x in rules['answer_markers'])
            marked = list(re.finditer(r'^\s*(?:' + names + r')\s*:\s*(.*)$', text, re.I | re.M))
            if len(marked) > 1:
                raise ValueError('multiple_final_answer_markers')
            if marked:
                value = marked[0][1].strip()
                explicit = True
                rule = 'unique_line_final_answer_marker'
                before = text[:marked[0].start()].strip()
                explanation = '\n'.join(x for x in (before,text[marked[0].end():].strip()) if x) or None
                if before and all(p['kind'] not in {'open','unresolved'} for p in protocol['parts']):
                    head = next(line.strip() for line in before.splitlines() if line.strip())
                    try:
                        preceding_head = _parts_answer(head,protocol,rules)[0]
                    except ValueError:
                        pass
                subnames='|'.join(re.escape(x) for x in rules.get('subanswer_markers',[]))
                subs=list(re.finditer(r'^\s*(?:(?:'+subnames+r')\s*)?(\d+)[.):]\s*(.+)$',text,re.I|re.M)) if subnames else []
                if subs:
                    if [int(x[1]) for x in subs] != list(range(1,len(protocol['parts'])+1)):
                        raise ValueError('subanswer_numbering_or_count_conflict')
                    subanswers=[x[2] for x in subs]
            else:
                value = next(line.strip() for line in text.splitlines() if line.strip())
                rule = 'first_nonempty_line_allowed_label_or_short_text'
        answer, reasons, edits, abstentions = _parts_answer(value, protocol, rules, explicit)
        if preceding_head is not None and preceding_head != answer:
            raise ValueError('explicit_answer_conflicts_with_head_answer')
        if subanswers is not None:
            if _parts_answer(subanswers, protocol, rules, True)[0] != answer:
                raise ValueError('overall_answer_conflicts_with_subanswers')
        if not explicit:
            # A second standalone answer line is a conflict, not an explanation.
            later = [line.strip() for line in text.splitlines()[1:] if line.strip()]
            for line in later:
                try:
                    other = _parts_answer(line, protocol, rules)[0]
                except ValueError:
                    continue
                if other:
                    raise ValueError('multiple_independent_answer_lines')
            if later:
                reasons.append('\n'.join(later))
        no_extra = str(value).strip().casefold().rstrip('.!?。！？') == answer.casefold()
        raw_pass = not shells and not edits and not explicit and no_extra and len(text.splitlines()) == 1
        result.update(prediction_status='OK', final_answer=answer,
                      explanation=explanation or ('\n'.join(x for x in reasons if x) or None),
                      parse_rule=rule, parse_reason='unique_answer_accepted',
                      recovered_format=not raw_pass, raw_format_pass=raw_pass,
                      abstention=any(abstentions), all_parts_abstained=all(abstentions),
                      recovery_steps=shells + edits)
    except (ValueError, TypeError, StopIteration) as error:
        result.update(prediction_status='UNPARSED', parse_reason=str(error))
    return result
