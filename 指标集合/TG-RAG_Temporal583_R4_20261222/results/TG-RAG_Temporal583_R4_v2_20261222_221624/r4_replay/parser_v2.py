"""Deterministic, extractive parser. Inputs are a question and visible text only."""
import re

VERSION = "r4-extractive-v2"
# All matching substitutions preserve the number of Unicode characters.
FOLD = str.maketrans({"’": "'", "‘": "'", "*": " ", "_": " ", "\r": " ", "\u00a0": " "})
HEADER = re.compile(r"(?im)^[ \t#]*(final answer|answer|conclusion|in conclusion|overall|in summary|therefore|thus|in short)\b[ \t]*(?:[:,.—–-]|(?=\n|$))[ \t\n]*")
POLAR = re.compile(
    r"(?im)(?:^|(?<=[.!?;])\s+)[ \t#•-]*(?:\(?\d+[.)]\s*|(?:first|second)(?: question)?\s*:\s*)?"
    r"(?:(?:broadly|generally|overall|in short|in summary|in conclusion|therefore|thus|accordingly|so|"
    r"based on [^,\n]+|on balance|in general|in broad terms),?\s+)?"
    r"(?:(?:the\s+)?(?:short\s+|final\s+|direct\s+)?answer(?:\s+to\s+[^.\n:]+?)?\s+(?:is|would be)\s*[:,]?\s*)?"
    r"(yes|no)\b(?=[ \t]*(?:[,.;:!–—-]|$))(?![ \t]*-[ \t]*or\b)")
REFUSE = re.compile(
    r"(?i)\b(?:"
    r"(?:can(?:not|'t)|could not|couldn't|unable to|not possible to|isn't possible to|impossible to|not enough to)"
    r"(?:\s+(?:be|reliably|directly|conclusively|confidently|definitively|independently|fairly|fully|accurately|meaningfully|safely|reasonably|itself|from this)){0,3}"
    r"\s+(?:determin\w*|ascertain\w*|establish\w*|assess\w*|verif\w*|compar\w*|confirm\w*|conclud\w*|tell|answer\w*|infer\w*|know|judge\w*|decide\w*|say|evaluat\w*|identify|resolve\w*|make a comparison)"
    r"|no (?:definitive |direct |reliable |meaningful |clear |firm |valid |conclusive )?"
    r"(?:determination|comparison|conclusion|explicit evidence|answer|way to tell|basis for|basis to)"
    r"|(?:insufficient|not enough|inadequate)(?:\s+(?:information|data|evidence|material|context|detail|to|for))"
    r"|(?:does not|doesn't|do not|don't|cannot|can't)\s+(?:directly |independently |fully )?"
    r"(?:establish (?:whether|that)|confirm whether|show whether|say whether|permit a determination|allow a determination|provide enough|support a (?:direct |definitive |reliable )?comparison)"
    r"|(?:is|remains) (?:indeterminate|undetermined|unclear)|(?:would be|is) speculative"
    r"|(?:can't|cannot) make the requested comparison|(?:doesn't|does not) establish which"
    r"|(?:the )?(?:question|comparison|answer) (?:is )?(?:unanswerable|unknown)"
    r")\b")
ABSENT = re.compile(
    r"(?i)\b(?:available|provided|supplied|given|input|source|table|data|material|excerpt|information|evidence|context|record)\b"
    r"[^.!?\n]{0,110}?\b(?:(?:does not|do not|doesn't|don't|did not)\s+(?:include|contain|cover|mention|discuss|describe|report|provide|address|supply)|"
    r"(?:contain|include|provide)s? (?:neither|no|only)|(?:is|are) empty|lack[s]?)\b")
CLAIM = re.compile(
    r"(?i)\b(?:(?:is|are|was|were|remain(?:ed)?|appears?|seem(?:s)?|show(?:s|ed)?|supports?|suggests?|reflect(?:s|ed)?|indicates?|establishes?)\s+"
    r"(?:(?:a|an|broadly|generally|largely|broad|clear|material|thematic|substantial|some|partial|not|no|consistent|apparent|more|significant|factual|direct|to be|in|did)\s+){0,5}"
    r"(?:inconsistent|consistent|inconsistency|consistency|agreement|disagreement|shift|change|contradiction|difference|continuity|aligned)"
    r"|(?:reports|accounts|sources|articles|they)\s+(?:agree|disagree|differ|conflict)"
    r"|no (?:material |clear |apparent |factual )*(?:inconsistency|change|contradiction|difference|disagreement)"
    r"|(?:did|has|had|have)\s+(?:not )?(?:change|changed|shifted|remained consistent))\b")
HEDGE = re.compile(r"(?i)\b(?:if|unless|whether|would|could|might|hypothetically|assume|assuming|suppose|possibly|perhaps)\b")
CITE = re.compile(r"(?i)(?:\s*\[(?:\d+(?:,\s*\d+)*|(?:source|data|document)s?:[^\]]+)\])+\s*[.]?$")
PAIRS = re.compile(r"(?i)\b(consistent|inconsistent|agreement|disagreement|agree|disagree|larger|smaller|before|after|successful|unsuccessful|change|consistency|win|loss)\s+(?:or|/)\s+(?:a |an )?(\w+)\b")


def first_sentence(text):
    stop = re.search(r"(?<!\b[A-Za-z])(?<!\bvs)[.!?](?=[”’]?(?:\s|$))|\n", text)
    return text[:stop.start() if stop else len(text)].rstrip()


def choice(question, sentence):
    """An alternative must be asserted in the answer, not just mentioned."""
    pairs = PAIRS.findall(question)
    pairs.extend(re.findall(r"\(([^()/]+?)/([^()/]+?)\)\s*$", question))
    pairs.extend(re.findall(r"[,?]\s*([^?,]+?)\s+or\s+([^?,]+?)\?\s*$", question, re.I))
    hits = set()
    for pair in pairs:
        for label in pair:
            label = re.sub(r"(?i)^(?:the|an?) +", "", label.strip(" '\""))
            if not label:
                continue
            for m in re.finditer(r"(?<!\w)"+re.escape(label)+r"(?!\w)", sentence, re.I):
                before = sentence[:m.start()].strip().lower()
                after = sentence[m.end():].strip().lower()
                if HEDGE.search(before) or re.search(r"\b(?:no|not|never|neither|nor|without|or|cannot|can't)\b", before):
                    continue
                if re.match(r"(?:or|and)\b", after):
                    continue
                if (not before or before == "the" or
                        re.search(r"\b(?:is|are|were|was|appears?|show|shows|showed|reflects?|remains?|remained|reported|indicates?|suggests?|there is|there was|for|answer:)\s*(?:(?:a|an|broadly|generally|largely|broad|clear|some|in|the|substantial)\s*)*$", before)):
                    hits.add(m.span())
    if len(hits) == 1:
        return hits.pop()


def parse(question, text):
    def out(status, rule, start=None, end=None):
        row = dict(status=status, rule=rule, parse_rule_version=VERSION,
                   final_answer="", start=None, end=None)
        if status == "PARSED":
            row.update(start=start, end=end, final_answer=text[start:end])
        elif status == "ABSTAIN":
            row.update(abstention_text=text[start:end], abstention_start=start, abstention_end=end)
        return row

    clean = text.translate(FOLD)
    q = question.translate(FOLD)
    fields = list(HEADER.finditer(clean))
    strong = [m for m in fields if m[1].lower() in ("final answer", "conclusion", "in conclusion")]
    primary = [m for m in fields if m[1].lower() == "final answer"] or strong
    if len(primary) > 1:
        return out("UNPARSED", "multiple_final_sections")
    answer_fields = [m for m in fields if m[1].lower()=="answer"]
    if not primary and len(answer_fields)==1:
        primary = answer_fields
    start = primary[0].end() if primary else 0
    section = clean[start:]
    hits = list(POLAR.finditer(section))
    parts = re.split(r"\?\s*\n\s*\n", q.strip())
    if len(parts) > 1:
        if len(hits) == len(parts) == 2 and re.fullmatch(r"[\s,;./\d():-]+", section[hits[0].end(1):hits[-1].start(1)]):
            return out("PARSED", "ordered_contiguous_pair", start+hits[0].start(1), start+hits[-1].end(1))
        if not hits and re.search(r"(?i)(?:cannot|can't) determine (?:either|both)", section):
            return out("ABSTAIN", "compound_refusal", start, start+len(first_sentence(section)))
        return out("UNPARSED", "incomplete_or_noncontiguous_subanswers")
    if len({m[1].lower() for m in hits}) > 1:
        return out("UNPARSED", "conflicting_polarity")
    if hits:
        m = hits[0]
        return out("PARSED", "explicit_polarity", start+m.start(1), start+m.end(1))

    # Inspect only the opening sentence and marked conclusion / answer positions.
    positions = [start] if primary else [m.end() for m in fields] + [0]
    candidates = []
    refusals = []
    for pos in dict.fromkeys(positions):
        pos += len(clean[pos:])-len(clean[pos:].lstrip(" \n\t#"))
        sentence = first_sentence(clean[pos:])
        if not sentence:
            continue
        plain = " ".join(sentence.split())
        opening = re.split(r"(?i),\s+(?:but|though|although|however)\b", plain)[0]
        if REFUSE.search(opening) or re.fullmatch(r"(?i)unknown|unanswerable|not enough information", plain):
            refusals.append((pos,pos+len(sentence)))
            continue
        if ABSENT.search(plain) and not CLAIM.search(opening):
            continue
        label = choice(q, sentence)
        if label:
            candidates.append(("question_choice",pos+label[0],pos+label[1]))
            continue
        if re.search(r"(?i)\bwhich (?:news )?(?:source|outlet|publication)\b", q):
            m = re.match(r"(?i)(?:based on [^,]+,\s*)?(?:the\s+)?(.+?)\s*(?:, (?:in|on)\b|\s+(?:report of|article of|reported|provided|detailed|published|indicated)\b)",sentence)
            if m and (m[1].strip().lower() in q.lower() or
                      re.search(r"(?i)\bis the source\b", sentence)) and not HEDGE.search(m[1]):
                candidates.append(("explicit_source",pos+m.start(1),pos+m.end(1)))
                continue
        if re.search(r"(?i)\b(?:which|what|who)\b",q):
            m = re.search(r"(?i)\b(?:answer is|narrative is|choice is|title is)\s+(.+)$",sentence)
            if m and not HEDGE.search(sentence):
                candidates.append(("direct_name",pos+m.start(1),pos+m.end(1)))
                continue
        claim = CLAIM.search(plain)
        if claim and not HEDGE.search(plain[:claim.end()]) and not re.search(r"(?i)\b(?:cannot|can't|not enough|insufficient|does not establish|does not support|does not appear)\b",plain[:claim.end()]):
            clause = re.split(r"[:;]\s+|,\s+(?=because\b|according\b|(?:but|though)\s+(?:the |it |there ))",sentence,1,flags=re.I)[0].rstrip()
            if not CLAIM.search(" ".join(clause.split())):
                clause = sentence
            candidates.append(("direct_conclusion",pos,pos+len(clause)))
            continue
        if re.search(r"(?i)\b(?:reported|stated|said)\b", plain) and PAIRS.search(q):
            emphasis = list(re.finditer(r"\*\*([^*\n]+)\*\*",text[pos:pos+len(sentence)+2]))
            if len(emphasis)==1 and not HEDGE.search(plain) and not ABSENT.search(plain):
                # Do not translate inflections or substitute a question label.
                m = emphasis[0]
                if re.search(r"(?i)\b(?:won|lost|succeeded|failed|agreed|disagreed)\b",m[1]):
                    candidates.append(("asserted_outcome",pos+m.start(1),pos+m.end(1)))
                    continue
        if primary or clean.strip().rstrip(".!?")==sentence:
            value = CITE.sub("",sentence).rstrip()
            if value and not HEDGE.search(value) and not ABSENT.search(value) and not re.search(
                    r"(?i)\b(?:yes or no|no or yes|either|quoted|example|he said|she said)\b", value):
                candidates.append(("explicit_or_standalone",pos,pos+len(value)))
    if candidates:
        if len({clean[a:b].lower() for rule,a,b in candidates if rule=="question_choice"})>1:
            return out("UNPARSED","conflicting_choices")
        rule,a,b = next((row for row in candidates if row[0]=="question_choice"), candidates[0])
        # Retain closing markup when an internal marked phrase ends the span.
        for marker in ("**", "__", "*", "_"):
            if text[a:b].count(marker)%2 and text.startswith(marker,b):
                b += len(marker)
                break
        return out("PARSED",rule,a,b)
    closing = re.search(r"(?im)^so,\s*(?:based on [^,\n]+,\s*)?\*\*([^\n*]+)\*\*",text)
    if closing and not HEDGE.search(closing[1]) and not REFUSE.search(closing[1]):
        return out("PARSED","marked_conclusion",closing.start(1),closing.end(1))
    refusal = REFUSE.search(section)
    if refusals:
        return out("ABSTAIN","explicit_abstention",*refusals[0])
    if refusal:
        a = max(section.rfind(sep,0,refusal.start()) for sep in (". ","! ","? ","\n"))
        a = 0 if a<0 else a+1
        a += len(section[a:])-len(section[a:].lstrip())
        b = refusal.end()+len(first_sentence(section[refusal.end():]))
        return out("ABSTAIN","insufficient_evidence",start+a,start+b)
    return out("UNPARSED","no_unique_span")
