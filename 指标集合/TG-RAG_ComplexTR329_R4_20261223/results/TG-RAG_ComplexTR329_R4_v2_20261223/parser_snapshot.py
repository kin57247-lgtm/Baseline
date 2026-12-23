"""Deterministic R4 extractive parser. Input: question and visible text only."""
import re

VERSION = "r4-complex-open-span-v2"


def rx(pattern):
    return re.compile(pattern, re.I)


# Periods in initials and titles are internal, e.g. A. B. Smith.
STOP = re.compile(
    r"(?<!\b[A-Za-z])(?<!\bDr)(?<!\bSt)(?<!\bMr)(?<!\bMrs)(?<!\bProf)(?<!\bJr)[.!?](?=\s|$)|\n+"
)
MONTH = r"(?:January|February|March|April|May|June|July|August|September|October|November|December)"
DATE = rx(
    r"\b(?:before|after|earlier|later)\b.{0,180}\b(?:is|was|be|falls|places|gives)\b.{0,35}\b"
    + MONTH
    + r" \d{4}\b"
)
DECLINE = rx(
    r"\b(?:cannot|can't|could not|unable to|not possible to)\s+(?:(?:be|reliably|definitively|explicitly|directly|confidently|clearly|conclusively|precisely|independently)\s+){0,3}(?:determin|answer|identif|confirm|specif|establish|verif|match|infer|tell|say|ascertain|link|find|conclude|date|pinpoint)\w*"
    r"|\bno (?:[^\n.!?]{0,96} )?(?:can be (?:determined|identified|established|confirmed)|is identified|could be found)"
    r"|\b(?:(?:insufficient|not enough) |no (?:relevant |direct |explicit |clear )?)(?:information|evidence|data)\b"
    r"|\b(?:does not|do not|doesn't|don't|did not|nor does it|nor do they) (?:(?:explicitly|directly|clearly|specifically|independently|reliably|definitively|precisely)\s+){0,3}(?:give|include|mention|identify|list|record|show|contain|state|establish|specify|provide|confirm|indicate|have enough|name|document|say|link|cover)\b"
    r"|\b(?:no (?:[a-z-]+ ){0,4}(?:information|evidence|entry|entries|record|records|details|history|data|timeline|dates|mention|answer)|unknown|not (?:specified|given|provided|available|stated|mentioned|documented))\b"
)
HEDGE = rx(
    r"\b(?:if|possibly|perhaps|might|may have|could have|either|neither|nor|hypothetically|likely|probably|or|not|never|uncertain)\b"
)
TAIL = rx(
    r"\s+(?:(?:in|since|through|from|until|between|by|on|as of)\s+(?:(?:early|late|mid)[- ]|"
    + MONTH
    + r" )?\d{3,4}\b"
    r"|(?:for )?(?:the )?(?:approximately |roughly )?(?:\d+|[a-z]+(?:-[a-z]+)*)[- ](?:months?|years?)\b"
    r"|(?:at that time|when|while|during|because|according to|based on|as (?:a|an|the)|starting in|but not|for the relevant|before|after)\b"
    r"|\[(?:source|data|document|\d))|,\s+(?:which|where|to which|who|as|a|an|the|his|her|serving|but|and he|and she|according)\b"
    r"|[—:] *(?:(?:he|she|they|it|principally)\b)|\s+\((?:a position|now |also known|\d{4}[-–])"
)
FIELD = re.compile(r"(?im)^[ \t#*_]*(final answer|answer|conclusion)\b[ \t*_]*(?:[:：—–-]|(?=\r?$))[ \t*_]*")
ROLE = {
    "employer": r"(?:work(?:ed|ing|s) (?:for|at)|employed by|(?:employer|affiliation) (?:is|was)|(?:CEO|chief executive officer|chairman) of|consultant for|(?:was|professor|institute|group|officer|communications|researcher|engineer|director) at)",
    "education": r"(?:educated (?:at|in)|stud(?:ied|ying)(?: [^,;.!?]{1,55}?)? at|(?:degree|phd|candidate|season|school) at|attended school in|attended|went to|graduated from|institution was)",
    "party": r"(?:belonged to|joined|a member of|political party was|associated with)",
    "spouse": r"(?:spouse was|married(?: to)?|wife was|husband was)",
    "team": r"(?:played for|joined|team was)",
    "coach": r"(?:head coach(?: at that time| during that month)? was|coached by)",
    "owner": r"(?:owned by|owner was)",
    "chair": r"(?:chair(?:man)? was)",
    "position": r"(?:held the position of|served as|was|became|position was)",
    "award": r"(?:received|won|awarded)",
    "residence": r"(?:resided in|lived in|residence was)",
}


def role(question):
    for prefix, key in [
        ("where did", "employer"),
        ("where", "education"),
        ("which political", "party"),
        ("which team", "team"),
        ("which employer", "employer"),
        ("which position", "position"),
        ("which award", "award"),
        ("what was the residence", "residence"),
    ]:
        if question.lower().startswith(prefix):
            return key
    m = rx(r"^who (?:was|were) the (?:head )?(spouse|coach|chair|owner)").search(question)
    return m[1].lower() if m else None


def parse(question, text):
    def result(status, rule, left=0, right=0):
        while left < right and text[left] in " \n\r\t*_#>":
            left += 1
        while left < right and text[right - 1] in " \n\r\t*_.:;,!?":
            right -= 1
        if status == "PARSED" and left >= right:
            status, rule = "UNPARSED", "empty"
        out = dict(
            status=status, rule=rule, parse_rule_version=VERSION, final_answer="", start=None, end=None
        )
        if status == "PARSED":
            out.update(start=left, end=right, final_answer=text[left:right])
        elif status == "ABSTAIN":
            out.update(abstention_start=left, abstention_end=right, abstention_text=text[left:right])
        return out

    def clause(start, end, rule):
        chunk = text[start:end]
        tail = TAIL.search(chunk)
        if tail:
            end = start + tail.start()
        # Keep a parenthetical alias whole, never cut a name at a semicolon inside parentheses.
        rest = text[start:end]
        for m in re.finditer(";", rest):
            if rest[: m.start()].count("(") == rest[: m.start()].count(")"):
                end = start + m.start()
                break
        emph = re.fullmatch(r"\s*(?:the )?\*\*(.+?)\*\*\s*", text[start:end], re.I)
        if emph:
            start, end = start + emph.start(1), start + emph.end(1)
        if HEDGE.search(text[start:end]) or DECLINE.search(text[start:end]):
            return result("UNPARSED", "uncertain_claim")
        return result("PARSED", rule, start, end)

    def spans(start):
        pos = start
        for cut in STOP.finditer(text, start):
            if text[pos : cut.start()].strip():
                yield pos, cut.start()
            pos = cut.end()
        if text[pos:].strip():
            yield pos, len(text)

    kind = role(question)
    fields = list(FIELD.finditer(text))
    for name in ("final answer", "answer", "conclusion"):
        marked = [m for m in fields if m[1].lower() == name]
        if marked:
            if len(marked) > 1:
                return result("UNPARSED", "multiple_fields")
            left, right = next(spans(marked[0].end()), (0, 0))
            if DECLINE.search(text[left:right]):
                return result("ABSTAIN", "marked_decline", left, right)
            if re.match(r"^\s*(?:[-•*]|\d+[.)])\s+", text[left:right]):
                end = re.search(r"\n\s*\n|\n(?![ \t]*(?:[-•*]|\d+[.)])\s+)", text[left:])
                right = left + end.start() if end else len(text)
            return clause(left, right, "explicit_field")

    parts = list(spans(0))
    if not parts:
        return result("UNPARSED", "empty")
    denials = [(lo, hi) for lo, hi in parts if DECLINE.search(text[lo:hi])]

    def deny():
        lo, hi = next(
            ((l, h) for l, h in denials if rx(r"cannot|not possible|no .*can be").search(text[l:h])),
            denials[0],
        )
        return result("ABSTAIN", "explicit_inability_or_absence", lo, hi)

    # Non-answer leads, date arithmetic, and an immediately following target-time assertion.
    i = 0
    lo, hi = parts[0]
    lead = text[lo:hi]
    if DECLINE.search(lead):
        # A source disclaimer can be followed by the model's own asserted answer.
        # Do not accept a conditional alternative, another period, or a negated claim.
        candidates = []
        for low, high in parts[1:]:
            part = text[low:high]
            intro = rx(
                r"^\s*(?:based on (?:historical|external|public|general) [^,]+|independently of [^,]+|outside [^,]+|historically|nevertheless|however),\s*"
            ).match(part)
            if not intro:
                continue
            claim = part[intro.end() :].split(";")[0]
            if (
                HEDGE.search(claim)
                or DECLINE.search(claim)
                or rx(r"\b(?:later|earlier|subsequently|previously|instead|unrelated)\b").search(claim)
            ):
                continue
            candidate = parse(question, claim)
            if candidate["status"] == "PARSED" and candidate["rule"] != "single_answer":
                start = low + intro.end()
                candidates.append(
                    result(
                        "PARSED",
                        "asserted_after_source_disclaimer",
                        start + candidate["start"],
                        start + candidate["end"],
                    )
                )
        if len(candidates) > 1:
            return result("UNPARSED", "contradictory_alternatives")
        return candidates[0] if candidates else deny()
    if len(parts) > 1 and DATE.search(lead):
        i = 1
    if (
        len(parts) > 1
        and rx(r"^\s*(?:during (?:and after )?that period|at that time|in that month),").search(
            text[parts[1][0] : parts[1][1]]
        )
        and kind
        and rx(r"\b" + ROLE[kind] + r"\s+").search(text[parts[1][0] : parts[1][1]])
    ):
        i = 1
    if i < len(parts) - 1 and DATE.search(text[parts[i][0] : parts[i][1]]):
        i += 1
    lo, hi = parts[i]
    sentence = text[lo:hi]
    if DECLINE.search(sentence):
        return deny()
    if denials and rx(
        r"\b(?:no [^.!?]{1,42} is identified|does not identify (?:an? |the )?(?:employer|spouse|position|party) for (?:him|her)|(?:specific role|employer|spouse|requested \w+) (?:at that time |at that point )?cannot be determined)"
    ).search(text):
        return deny()
    if (
        rx(
            r"^\s*(?:the (?:provided|supplied|available) (?:tables?|data|material|excerpt|records?)|there (?:is|are) no)\b"
        ).search(sentence)
        and denials
    ):
        return deny()

    # Multi-value answers need a single, explicit list or summary, not scattered mentions.
    if rx(r"^(?:Which (?:employers|political parties|positions|teams)|Who were|Where were)").search(question):
        m = rx(
            r"\b(?:progression|in summary|the (?:employers|positions|teams|parties) were):\s*([^\n]+)"
        ).search(text)
        if m and not HEDGE.search(m[1]):
            return result("PARSED", "explicit_summary", *m.span(1))
        m = rx(r"\b(?:changeover|transition) [^\n.]*?\bwas from ([^.\n]+)").search(text)
        if m:
            return result("PARSED", "explicit_transition", *m.span(1))
        if kind == "position":
            m = rx(r"\bposition [^.\n]*? was \*\*(.+?)\*\*").search(text)
            if m:
                return result("PARSED", "explicit_role", *m.span(1))
        if lead.rstrip().endswith(":") or re.search(r":\s*\n", lead):
            # A run of labelled list entries, excluding any trailing caveat paragraph.
            labels = list(re.finditer(r"(?m)^(?:[•*-] )?[^:\n.!?]{2,70}:", text[hi:]))
            if len(labels) >= 2:
                first = hi + labels[0].start()
                last = hi + labels[-1].end() - 1
                if not DECLINE.search(text[first:last]):
                    return result("PARSED", "labelled_list", first, last)
            return result("UNPARSED", "dispersed_list")
    if kind:
        # Remove a leading temporal premise without taking its institution as the answer.
        premise = rx(
            r"^\s*(?:(?:immediately )?(?:before|after|in|from|during|at that time|as of) [^,\n]*,|(?:at that time|during (?:and after )?that period),)\s*"
        ).match(sentence)
        offset = premise.end() if premise else 0
        if premise and "—" in premise[0] and premise[0].count("—") == 2:
            offset = premise[0].rindex("—") + 1
        base = lo + offset
        main = sentence[offset:]
        if kind in ("coach", "chair", "owner", "spouse"):
            reverse = rx(
                r"^(.+?) (?:is|was|became|served as) (?:the |his |her |[^,]{1,60}['’]s )?(?:head coach|chair(?:man)?|owner|spouse)\b"
            ).match(main)
            if reverse and not DECLINE.search(main):
                return clause(base, base + reverse.end(1), "subject")
        if (
            kind == "position"
            and rx(r"^(?:about )?.*? (?:years?|months?) (?:after|before) ").match(main)
            and denials
        ):
            return deny()
        m = rx(r"\b" + ROLE[kind] + r"\s+").search(main)
        if m and not HEDGE.search(main[: m.start()]):
            if len(parts) > i + 1:
                a, b = parts[i + 1]
                if rx(r"^\s*(?:he|she|they|it)\s+" + ROLE[kind] + r"\s+").match(text[a:b]) and not rx(
                    r"\b(?:later|then|previously|earlier|subsequently|also|him|her|\d{4})\b"
                ).search(text[a:b]):
                    return result("UNPARSED", "competing_claims")
            return clause(base + m.end(), hi, kind + ("_target_time" if i else "_lead"))
    if denials:
        return deny()
    if (
        len(parts) == 1
        and not HEDGE.search(text)
        and not rx(
            r"\b(?:was|were|did|is|are|table|information|provided|available|evidence|became|worked|after|before|during|served|married)\b"
        ).search(text)
        and "?" not in text
    ):
        return result("PARSED", "single_answer", lo, hi)
    return result("UNPARSED", "no_unique_claim")


def answer(raw):
    if raw["status"] == "SUCCESS":
        span = parse(raw["question"], raw["raw_response"])
    else:
        span = dict(
            status="NOT_SENT" if raw["status"] == "NOT_SENT" else "FAILED",
            rule=raw.get("failure_reason") or raw["status"],
            parse_rule_version=VERSION,
            final_answer="",
            start=None,
            end=None,
        )
    return dict(
        query_id=raw["query_id"],
        raw_response_id=raw["raw_response_id"],
        raw_response=raw["raw_response"],
        **span
    )
