"""R4 extractive answer spans. Only the question and visible response are inputs."""
import re

VERSION = "r4-open-span-v1"
FIELD = re.compile(
    r"(?im)(?:^|(?<=[.!?])[ \t]+)[ \t#*_]*(final answer|answer|conclusion|in conclusion|therefore|thus|in short|in summary)\b[ \t*_]*(?:[:：,.—–-]|(?=\r?$))[ \t*_]*"
)
REFUSAL = re.compile(
    r"(?i)\b(?:no (?:explicit |direct |clear |reliable |relevant )?(?:evidence|information|answer)|unknown|"
    r"(?:do not|don['’]t|does not|doesn['’]t) have (?:enough|sufficient|the necessary) (?:information|evidence|context)|"
    r"insufficient (?:data|evidence|information|context)|not enough (?:evidence|information|context)|"
    r"(?:cannot|can['’]t|could not|unable to|not possible to|does not|doesn['’]t|do not|don['’]t|did not)\s+"
    r"(?:(?:be|reliably|definitively|explicitly|directly|confidently|clearly)\s+){0,3}"
    r"(?:determin\w*|answer\w*|identif\w*|confirm\w*|specif\w*|establish\w*|verif\w*|mention\w*|state|provide|contain|include|list|say|tell)|"
    r"(?:is|was|are|were) (?:unclear|unknown|not (?:given|stated|mentioned|specified|provided|available)))\b"
)
HEDGE = re.compile(
    r"(?i)\b(?:if|might|may have|possible|possibly|perhaps|either|neither|nor|uncertain|cannot rule out|or|likely|hypothetically)\b"
)
BULLET = re.compile(r"(?m)^[ \t]*(?:[-+*•]|\d+[.)])\s+")
CITE = re.compile(r"(?i)(?:\s*\[(?:\d+(?:,\s*\d+)*|(?:source|data|doc|document|chunk)[^\]]*)\])+\s*\.?$")
# Indicators are generic relation phrases. No corpus entities or answer aliases.
REL = re.compile(
    r"(?i)\b(?:the (?:correct |final |short )?answer (?:is|was)|"
    r"(?:employers?|spouses?|wives|wife|husband|head coach|coaches|residence|political part(?:y|ies)|"
    r"institutions?|universit(?:y|ies)|schools?|teams?|clubs?|memberships?|organizations?)"
    r"(?:\s+(?:of|for|in|during|at|from|on)\s+[^.!?\n]*?)?\s+(?:is|are|was|were)|"
    r"(?:worked|working|works)\s+(?:for|at)|(?:employed|hired)\s+(?:by|at)|"
    r"(?:educated|studied|studying|trained)\s+(?:at|in)|graduated from|attended|"
    r"(?:married to|coached by|a member of|belonged to|played for|lived in|resided in|"
    r"served as (?:the )?(?:head coach|coach) (?:of|for)))\s+"
)
END = re.compile(
    r"(?i)(?:\s+(?:because|according to|as (?:shown|stated|reported)|based on|"
    r"where (?:he|she)|during (?:the|his|her)|(?:in|from|until|since|between|through|as of|by)\s+"
    r"(?:(?:[A-Za-z]+\s+)?\d{3,4}\b))|,\s+(?:which|where|who|as|according|because|but)\b|"
    r"\s+[—–]\s+|\s+\[(?:source|doc|data|chunk|\d))"
)
SENT = re.compile(r"(?<!\b[A-Za-z])(?<!\bDr)(?<!\bMr)(?<!\bSt)[.!?](?=[ \t]*(?:\r?\n|\s+[A-Z]|$))|\r?\n")


def parse(question, text):
    def result(status, rule, lo=None, hi=None):
        row = dict(
            status=status, rule=rule, parse_rule_version=VERSION, final_answer="", start=None, end=None
        )
        if status == "PARSED":
            row.update(start=lo, end=hi, final_answer=text[lo:hi])
        if status == "ABSTAIN":
            row.update(abstention_text=text[lo:hi], abstention_start=lo, abstention_end=hi)
        return row

    def clean(lo, hi):
        while lo < hi and text[lo] in " \t\r\n*_#>":
            lo += 1
        while hi > lo and text[hi - 1] in " \t\r\n":
            hi -= 1
        citation = CITE.search(text[lo:hi])
        if citation:
            hi = lo + citation.start()
        while hi > lo and text[hi - 1] in " \t\r\n*_.:;":
            hi -= 1
        return lo, hi

    def paragraph(pos):
        first = pos + len(text[pos:]) - len(text[pos:].lstrip())
        stop = re.search(
            r"(?im)\r?\n[ \t]*\r?\n|\r?\n[ \t#*_]*(?:sources?|explanation|reasoning|evidence|context|references?)\b\s*[:：]",
            text[first:],
        )
        return first, first + stop.start() if stop else len(text)

    def extract(pos, marked):
        lo, hi = paragraph(pos)
        part = text[lo:hi]
        bullet = list(BULLET.finditer(part))
        if bullet and (
            not part[: bullet[0].start()].strip() or part[: bullet[0].start()].rstrip().endswith(":")
        ):
            end = lo + bullet[0].start()
            for line in text[end:hi].splitlines(keepends=True):
                if not BULLET.match(line):
                    break
                end += len(line)
            begin = lo + bullet[0].end()
            if HEDGE.search(text[lo:end]):
                return None
            if begin < end and not REFUSAL.search(text[lo:end]):
                return result("PARSED", "contiguous_list", begin, len(text[:end].rstrip()))
        stop = SENT.search(part)
        end = lo + stop.start() if stop else hi
        start, end = clean(lo, end)
        sentence = text[start:end]
        if not sentence:
            return None
        if REFUSAL.search(sentence):
            return result("ABSTAIN", "insufficient_evidence", start, end)
        matches = list(REL.finditer(sentence))
        if len(matches) > 1:
            return None
        if matches:
            before = sentence[: matches[0].start()]
            if HEDGE.search(before) or re.search(r"(?i)\b(?:not|never|neither|nor)\b", before):
                return None
            left = start + matches[0].end()
            tail = END.search(text[left:end])
            if tail:
                end = left + tail.start()
            left, end = clean(left, end)
            if left < end and not HEDGE.search(text[left:end]):
                return result("PARSED", "relation_conclusion", left, end)
            return None
        # Reversed copula ("X was the head coach ...") or an emphasized lead.
        reverse = re.search(
            r"(?i)\s+(?:is|was|were|served as|became)\s+(?:(?:the|his|her)\s+)?(?:head coach|coach|spouse|wife|husband|employer|residence)\b",
            sentence,
        )
        if reverse:
            prefix = re.match(r"(?i)^(?:in|during|as of|by|on|from)\s+[^,\n]*\d{3,4},\s+", sentence)
            if prefix:
                start += prefix.end()
            start, end = clean(start, start + reverse.start() - (prefix.end() if prefix else 0))
            if start < end and not HEDGE.search(text[start:end]):
                return result("PARSED", "subject_conclusion", start, end)
        if HEDGE.search(sentence) or re.search(
            r"(?i)\b(?:did not|was not|is not|not listed|the document|the excerpt|provided material|according to)\b",
            sentence,
        ):
            return None
        only = not text[end:].strip(" \r\n\t*_.!;")
        bold = text[:start].endswith("**") and text[end : end + 2] == "**"
        if not marked and re.search(
            r"(?i)\b(?:the (?:provided|supplied|available)|according to|it (?:is|was)|information suggests|was born|was founded)\b",
            sentence,
        ):
            return None
        if marked or only or bold:
            return result(
                "PARSED", "marked" if marked else "standalone" if only else "emphasized_lead", start, end
            )
        return None

    fields = list(FIELD.finditer(text))
    for group in (
        {"final answer"},
        {"answer"},
        {"conclusion", "in conclusion", "therefore", "thus", "in short", "in summary"},
    ):
        active = [x for x in fields if x[1].lower() in group]
        if active:
            answers = [extract(x.end(), True) for x in active]
            if all(answers) and len({(x["status"], x["final_answer"].casefold()) for x in answers}) == 1:
                return answers[0]
            return result("UNPARSED", "conflicting_or_ambiguous_conclusions")
    first = extract(0, False)
    if (
        first
        and first["status"] == "PARSED"
        and first["final_answer"].strip().casefold() == question.strip().rstrip("?").casefold()
    ):
        return result("UNPARSED", "echoed_question")
    if first and first["status"] == "PARSED":
        # A second direct, different answer without a final marker is ambiguous.
        for m in re.finditer(r"(?:\n\s*\n|[.!?]\s+)(?=\S)", text):
            other = extract(m.end(), False)
            if (
                other
                and other["rule"] == first["rule"] == "relation_conclusion"
                and other["final_answer"].casefold() != first["final_answer"].casefold()
            ):
                return result("UNPARSED", "conflicting_claims")
    if first:
        return first
    return result("UNPARSED", "no_unique_span")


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
