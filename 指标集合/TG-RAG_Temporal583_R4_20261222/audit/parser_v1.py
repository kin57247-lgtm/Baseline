"""Gold-free extraction. Every non-empty answer is one contiguous visible span."""
import re

VERSION = "tg-local-r4-v1"
FIELD = re.compile(r"(?im)^[ \t#*_]*(final answer|answer|conclusion|in conclusion|overall|therefore|thus|in summary|to summarize)\b[ \t*_]*(?:[:,.：–—-]|(?=\r?$))[ \t*_]*\s*")
BINARY = re.compile(
    r"(?im)(?:^|(?<=[.!?;])\s+)[ \t#>*_–—-]*(?:\(?\d+[.)]\s*[*_]*|(?:first|second)(?: question)?\s*:\s*)?"
    r"(?:(?:so|therefore|thus|overall|accordingly|in conclusion|in short|based on [^,\n]+),?\s+[*_]*)?"
    r"(?:(?:the\s+)?(?:short\s+|final\s+|direct\s+)?answer(?:\s+to\s+[^.\n:]+?)?\s+(?:is|would be)\s*[:,]?\s*[*_]*)?"
    r"(yes|no)\b(?=[*_ \t]*(?:[,.;:!–—-]|\r?$))")
REFUSAL = re.compile(r"(?i)^(?:no explicit evidence|unknown|insufficient (?:information|evidence)|"
                     r"(?:i |we )?(?:cannot|can't|could not) (?:determine|answer|confirm)|"
                     r"(?:there is |there's )?(?:not enough|no (?:clear |direct )?evidence)\b|"
                     r"(?:it |this )?(?:cannot be determined|is unclear)\b)")
CITE = re.compile(r"(?:\s*\[(?:\d+(?:,\s*\d+)*|(?:source|data|document)s?:[^\]]+)\])+\s*[.]?$", re.I)


def parse(question, text):
    def result(status, rule, a=None, b=None):
        return dict(status=status, parse_rule_version=VERSION, rule=rule,
                    start=a, end=b, final_answer=text[a:b] if a is not None else "")

    fields = list(FIELD.finditer(text))
    finals = [m for m in fields if m[1].lower() in ("final answer", "conclusion", "in conclusion")]
    focus = finals or fields
    start = focus[0].end() if len(focus) == 1 else 0
    part = text[start:]
    compound = bool(re.search(r"\?\s*\n\s*\n", question))
    hits = list(BINARY.finditer(part))
    if compound:
        if len(hits) == 2:
            # Include intervening text so neither subanswer is fabricated or lost.
            return result("PARSED", "ordered_pair", start+hits[0].start(1), start+hits[-1].end(1))
        return result("UNPARSED", "ambiguous_or_incomplete_pair")
    if len(finals) > 1 or len({h[1].lower() for h in hits}) > 1:
        return result("UNPARSED", "conflict")
    if hits:
        h = hits[0]
        return result("PARSED", "explicit_binary" if start else "conclusion_binary",
                      start+h.start(1), start+h.end(1))

    # Only accept the literal choices supplied by the question in an answer position.
    choices = re.search(r"\?\s*([^?\n]+?) or ([^?\n]+)\?\s*$", question, re.I)
    if choices:
        labels = "|".join(re.escape(v.strip()) for v in choices.groups())
        match = re.match(r"(?i)[\s#*_]*(?:(?:the )?(?:answer|source) is\s+[*_]*)?("+labels+
                         r")(?=[*_ \t]*(?:[.,:!–—-]|$|(?:indicates|reports|is)\b))", part)
        if match:
            return result("PARSED", "explicit_choice", start+match.start(1), start+match.end(1))

    stripped = part.lstrip(" \n\r\t#*_")
    a = len(text)-len(stripped)
    if REFUSAL.match(stripped):
        return result("ABSTAIN", "native_abstention", a, a+len(stripped.splitlines()[0].rstrip()))
    if len(focus) > 1 or not stripped:
        return result("UNPARSED", "no_unique_answer")
    candidate = re.split(r"\n\s*\n|\n(?:[*_# ]*)(?:reasoning|explanation|sources?)\s*:", stripped,
                         maxsplit=1, flags=re.I)[0]
    candidate = CITE.sub("", candidate.rstrip()).rstrip(" \t\r\n*_")
    if candidate and (start or (candidate == stripped.rstrip(" \t\r\n*_") and
                                not re.search(r"[.!?]\s+\S|\n", candidate))):
        return result("PARSED", "explicit_section" if start else "standalone", a, a+len(candidate))
    return result("UNPARSED", "no_unique_conclusion")
