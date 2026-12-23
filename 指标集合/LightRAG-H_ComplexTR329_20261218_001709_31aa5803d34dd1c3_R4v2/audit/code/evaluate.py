"""Offline R4 extraction and scoring. No client imports, generation, or editing of old scores."""
from collections import Counter
import csv
import importlib.util
import hashlib
import io
import json
import math
from pathlib import Path
import re
import statistics

from . import dataset as data
from . import ledger as log

VERSION = "ComplexTR329-R4-span-v2"
SOURCES = [
    "raw_predictions.jsonl",
    "native_ranking.jsonl",
    "delivered_evidence.jsonl",
    "capacity_drops.jsonl",
]
FINAL = "final_answers_with_spans.jsonl"
LABELS = "evaluation/complextr329_labels.jsonl"


def jsonl(path):
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8-sig").splitlines()
        if line.strip()
    ]


def indexed(rows, ids):
    result = {}
    for row in rows:
        qid = str(row["query_id"])
        if qid not in ids or qid in result:
            raise ValueError("Unknown or duplicate query_id: " + qid)
        result[qid] = row
    return result


def _rx(pattern: str) -> re.Pattern:
    return re.compile(pattern, re.I | re.M)


_REFERENCES = _rx(r"^[ \t#*_]*(?:references?|sources?|citations?|参考文献|来源)[ \t*_]*(?:[:：]|$)")
_FIELD = _rx(
    r"^[ \t#*_]*(?:the )?(final answer|final conclusion|answer|conclusion|答案|结论)\b[ \t*_]*(?:[:：]|is\b|$)[ \t*_]*"
)
_BULLET = _rx(r"^[ \t]*(?:[-•*]|\d+[.)])[ \t]+\S.*")
_DECLINE = _rx(
    r"\b(?:cannot|can't|could not|unable to|not possible to|can not)\s+(?:(?:be|reliably|definitively|explicitly|directly|confidently|clearly|conclusively|precisely|independently|uniquely|accurately)\s+){0,4}(?:determin|answer|identif|confirm|specif|establish|verif|match|infer|tell|say|ascertain|link|find|conclude|date|pinpoint|provid|name|state)\w*"
    r"|\b(?:insufficient|not enough|no (?:relevant|direct|explicit|clear|specific|available|further)|no) (?:information|evidence|data|record|details|mention|answer)\b"
    r"|\b(?:does not|do not|doesn't|don't|did not|nor does it|nor do they) (?:(?:explicitly|directly|clearly|specifically|independently|reliably|definitively|precisely)\s+){0,3}(?:give|include|mention|identify|list|record|show|contain|state|establish|specify|provide|confirm|indicate|have enough|name|document|say|link|cover|know)\b"
    r"|\b(?:unknown|not (?:specified|given|provided|available|stated|mentioned|documented|identified|listed|named|known|recorded)|no .{1,80} (?:is|was|can be) (?:identified|established|confirmed|found|named|listed))\b"
)
_UNCERTAIN = _rx(
    r"\b(?:if|possibly|perhaps|maybe|might|may have|could have|either|neither|nor|hypothetically|likely|probably|or|not|never|uncertain|unclear|presumably|inaccurate)\b"
)
_STOP = re.compile(
    r"(?<!\b[A-Za-z])(?<!\bDr)(?<!\bSt)(?<!\bMt)(?<!\bMr)(?<!\bMrs)(?<!\bProf)(?<!\bJr)[.!?](?=\s|$)|\n+"
)
_MONTH = (
    r"(?:January|February|March|April|May|June|July|August|September|October|November|December)"
)
_TAIL = _rx(
    r"\s+(?:(?:in|since|through|from|until|between|by|on|as of|beginning in|starting in|throughout)\s+(?:(?:early|late|mid)[- ]|"
    + _MONTH
    + r" )?\d{3,4}\b"
    r"|(?:for )?(?:the )?(?:approximately |roughly )?(?:\d+|[a-z]+(?:-[a-z]+)*)[- ](?:months?|years?)\b"
    r"|(?:at that time|at that point|when|while|during|because|according to|based on|as (?:a|an|the)|starting in|but not|for the relevant|before|after)\b"
    r"|\[(?:source|data|document|\d))|,\s+(?:which|where|to which|who|as|a|an|the|his|her|serving|but|and he|and she|according|from|beginning|in)\b"
    r"|[—:] *(?:(?:he|she|they|it|principally|\d+)\b)|\s+\((?:a position|now |also known|\d{4}[-–]|\d+ (?:years|months))"
)
_RELATIONS = {
    "employer": r"work(?:ed|ing|s) (?:for|at|with)|employed by|(?:employer(?:/organization)?|affiliation) (?:is|was)|(?:CEO|chief executive officer|chairman|director|commissioner|president) of|consultant (?:for|to)|(?:was|professor|institute|group|officer|communications|researcher|engineer|director|appointment|position|fellow|lecturer|scholar|role) at|joined|moved to|taught at",
    "education": r"educated (?:at|in [^,;.!?]{1,35}? at|in)|stud(?:ied|ying) at|stud(?:ied|ying) [^,;.!?]{1,65}? at|(?:degree|phd|candidate|season|school|student|enrolled) at|attended school in|attended|attending|went to|graduated(?: in [^,;.!?]{1,45}?)? from|(?:ph\.?d\.?|degrees?|b\.?a\.?) from|schooling at|institution was|transferred to",
    "party": r"belonged to|joined|(?:a |long-time )?member of|political (?:party|affiliation) was|associated with|affiliated with|represented|elected with|deputy of",
    "spouse": r"spouse(?:.{0,85}?)\b(?:is|was)|married(?: to)?|wife was|husband was",
    "team": r"played(?: [^,;.!?]{1,30}?)? for|playing for|was with|joined|team was|represented",
    "coach": r"head coach(?: .{1,90}?)? (?:is|was)|coached by",
    "owner": r"owned by|owner was",
    "chair": r"chair(?:man)?(?: .{1,90}?)? was",
    "position": r"held the position of|served as|initially as(?: an?)?|held|was(?: serving as| appointed)?|became|position was",
    "award": r"received|won|awarded",
    "residence": r"resided in|lived in|residence was",
}
_ROLE = {k: _rx(r"\b(?:" + v + r")\s+(?:the\s+)?") for k, v in _RELATIONS.items()}


def extract(question: str, raw: str) -> dict:
    """Copy one contiguous answer span. Never use labels, document links or hidden text."""

    def empty(rule: str, status: str = "UNPARSED") -> dict:
        return dict(status=status, final_answer="", start=None, end=None, rule=rule)

    def span(a: int, b: int, rule: str) -> dict:
        while a < b and raw[a].isspace():
            a += 1
        while a < b and raw[b - 1].isspace():
            b -= 1
        if b <= a:
            return empty("empty")
        return dict(status="PARSED", final_answer=raw[a:b], start=a, end=b, rule=rule)

    ref = _REFERENCES.search(raw)
    body = raw[: ref.start()] if ref else raw
    fields = list(_FIELD.finditer(body))
    marked = [m for m in fields if m[1].lower().startswith("final")] or fields
    if len(marked) > 1:
        return empty("multiple_fields")
    start = marked[0].end() if marked else 0
    if marked:
        stop = _rx(
            r"^[ \t#*_]*(?:explanation|reasoning|rationale|evidence|justification)\b"
        ).search(body, start)
        if stop:
            body = body[: stop.start()]
    if question.count("?") > 1:
        return empty("compound")
    q = question.lower()
    role = next((k for k in _ROLE if k in q[:24]), None)
    if q.startswith("which political"):
        role = "party"
    if q.startswith("where"):
        role = "employer" if q.startswith("where did") else "education"
    plural = bool(
        re.match(r"which (?:employers|positions|teams|political parties)|where were|who were", q)
    )
    # Ignore layout marks for matching, map back to untouched character offsets.
    offsets = [i for i in range(start, len(body)) if body[i] not in "*_#\x60"]
    text = "".join(body[i] for i in offsets)

    def copy(lo: int, hi: int, rule: str) -> dict:
        while lo < hi and text[lo] in " \r\n\t:;,-":
            lo += 1
        while hi > lo and text[hi - 1] in " \r\n\t:;,!?":
            hi -= 1
        if hi <= lo:
            return empty("empty")
        a, b = offsets[lo], offsets[hi - 1] + 1
        # Keep paired emphasis marks inside lists, never synthesize a joined answer.
        if "**" in raw[a:b] and (
            raw[a:b].count("**") % 2 or (raw[max(0, a - 2) : a] == "**" and raw[b : b + 2] == "**")
        ):
            if raw[max(0, a - 2) : a] == "**":
                a -= 2
            if raw[b : b + 2] == "**" and raw[a:b].count("**") % 2:
                b += 2
        if raw[a:b].count("**") % 2:
            return empty("incomplete_formatting")
        return span(a, b, rule)

    parts = []
    pos = 0
    for end, next_pos in [
        *((m.start(), m.end()) for m in _STOP.finditer(text)),
        (len(text), len(text)),
    ]:
        lo = pos
        pos = next_pos
        while lo < end and text[lo].isspace():
            lo += 1
        if lo >= end:
            continue
        prefix = body[body.rfind("\n", 0, offsets[lo]) + 1 : offsets[lo]]
        if "#" in prefix and not _DECLINE.search(text[lo:end]):
            continue
        parts.append((lo, end, text[lo:end]))
    if not parts:
        return empty("empty")
    lead = parts[0][2]
    denied = [s for _, _, s in parts if _DECLINE.search(s)]
    refusal = empty("explicit_inability", "REFUSAL")
    bullets = list(_BULLET.finditer(body, start))
    if (
        len(bullets) > 1
        and (plural or marked or ":" in body[start : bullets[0].start()])
        and not _rx(
            r"\b(?:cannot determine|cannot identify|not enough information|insufficient information|cannot be determined|cannot be identified)\b"
        ).search(text)
    ):
        block = body[bullets[0].start() : bullets[-1].end()]
        if not _rx(r"^\s*(?:[-•*]|\d+[.)])\s+(?:maybe|possibly|either|if|or)\b").search(
            block
        ) and not re.search(r"\n\s*\n(?![ \t]*(?:[-•*]|\d+[.)])\s)", block):
            return span(bullets[0].start(), bullets[-1].end(), "answer_list")
    if _DECLINE.search(lead) or any(
        _rx(
            r"^(?:therefore|thus|so|consequently|in conclusion)\b|cannot (?:be )?(?:determin|identif)|not enough information"
        ).search(s)
        for s in denied
    ):
        return refusal
    if _rx(r"\b(?:possibly|perhaps|either|maybe)\b").search(lead) and not _rx(
        r"\b(?:therefore|thus|final answer)\b"
    ).search(text):
        return empty("uncertain")
    if len(parts) == 1 or marked:
        lo, hi, s = parts[0]
        s = re.sub(
            r"\s*(?:\[.*?\]|\((?:see )?(?:event|chunk|source)[^)]*\))\s*$", "", s, flags=re.I
        )
        if (
            not _UNCERTAIN.search(s)
            and not _rx(
                r"\b(?:was|were|did|is|are|had|has|have|table|information|provided|available|evidence|became|worked|after|before|during|served|married|attended|studied|belonged|joined|held|played|received|context|states|says|found|indicates|based|according)\b"
            ).search(s)
            and not s.endswith(":")
            and not _rx(
                r"\b(?:serves|serving|serviced|describes|went|earned|represents|received|holds|worked|works|plays|teaches|teaching|had|studies|reported|claims|appears|dates|began)\b"
            ).search(s)
        ):
            return copy(lo, lo + len(s), "explicit_field" if marked else "unique_answer")
    # Prefer an explicit concluding assertion. Restrict ordinary narrative to the lead.
    claims = []
    for index, (lo, hi, s) in enumerate(parts):
        conclusion = bool(
            _rx(
                r"^(?:therefore|thus|so|consequently|in conclusion|the (?:final )?answer is)\b"
            ).search(s)
        )
        if (
            index > 1
            and not conclusion
            and (
                claims
                or index > 3
                or not _rx(r"^(?:at that time|he |she |in |during |that |then |by )").search(s)
            )
        ):
            continue
        if (
            index
            and claims
            and not conclusion
            and re.search(r"\b(?:before|after)\b", q)
            and re.search(r"\b(?:before|after)\b", lead, re.I)
            and not _rx(r"^(?:however|but|instead)").search(s)
        ):
            continue
        if index and claims and not conclusion:
            if _rx(
                r"\b(?:then|formerly|after|before|earlier|later|had|also|previously|subsequently|following|enrolled|remained|appointed|elected|received|graduated|rejoined|moved|joined|explains|indicates|states|notes|says|this|that|these|their|its|there|they married|represented|managed|likewise)\b"
            ).search(s):
                continue
        if _DECLINE.search(s) or _UNCERTAIN.search(s):
            continue
        intro = _rx(
            r"^(?:before|after|following|prior to|when|while|upon|since|having)\b[^,]+,\s*"
        ).match(s)
        base = intro.end() if intro else 0
        matches = list(_ROLE[role].finditer(s, base)) if role else []
        a = None
        field = _rx(
            r"\b(?:the (?:final )?answer is|(?:only|specific) [^,]{1,85} is)\s+(?:the )?"
        ).search(s)
        if field:
            a = field.end()
        elif role in ("chair", "spouse", "coach", "owner") and (
            m := _rx(
                r"^(?:(?:in|by|as of) [^,]+,\s*)?([^,;:]{1,75}?) (?:was|is|served as|became) (?:the |[^,;]{0,65}?[’']s )?(?:head coach|chair|spouse|owner)\b"
            ).search(s)
        ):
            claims.append((conclusion, lo + m.start(1), lo + m.end(1), "subject"))
            continue
        elif matches:
            a = matches[0].end()
        elif (
            role in ("employer", "education")
            and (m := _rx(r"\b(?:at|for)\s+(?:the )?").search(s, base))
            and _rx(
                r"\b(?:"
                + (
                    r"work|professor|career|appoint|position|employ|fellow|director|research|serve|officer|succeeded|post|faculty|intern|teach|lectur"
                    if role == "employer"
                    else r"educat|stud|degree|school|enroll"
                )
                + r")\w*"
            ).search(s[base : m.start()])
        ):
            a = m.end()
        if a is None or a >= len(s):
            continue
        if (
            index
            and claims
            and not conclusion
            and _rx(
                r"^(?:he|she|it|they) (?:then|later|also|had|previously|subsequently)\b"
            ).search(s)
        ):
            continue
        if (
            _rx(
                r"\b(?:before|after|following|prior to|before later|instead of) (?:later )?(?:studying|attending|working|joining|transferring|he|she|serving|becoming|marrying)\b"
            ).search(s[base:a])
            and not conclusion
        ):
            continue
        if (
            s[max(a - 4, 0) : a].lower() == "the "
            and body[max(0, offsets[lo + a - 4] - 2) : offsets[lo + a - 4]] == "**"
        ):
            a -= 4
        end = len(s)
        for cut in _TAIL.finditer(s, a):
            if s[a : cut.start()].count("(") == s[a : cut.start()].count(")"):
                end = cut.start()
                break
        candidate = s[a:end]
        for cut in re.finditer(
            r";|\s+\[(?:\d|data|source|event|chunk)|\s+\((?:see |event|chunk|source)",
            candidate,
            re.I,
        ):
            if candidate[: cut.start()].count("(") == candidate[: cut.start()].count(")"):
                end = a + cut.start()
                break
        # A single highlighted object directly after the predicate has clear boundaries.
        left = offsets[lo + a]
        if body[:left].count("**") % 2:
            close = body.find("**", left)
            if close > left and close <= offsets[hi - 1] + 1:
                tail = body[close + 2 : offsets[hi - 1] + 1]
                if not _rx(r"^\s*,?\s*(?:and|&|\*\*|,\s*\*\*)").search(tail):
                    end = min(end, a + len(re.sub(r"[*_#\x60]", "", body[left:close])))
        val = s[a:end].strip(" ,:;-")
        if (
            not val
            or not re.search(r"[^\W\d_]", val)
            or _rx(
                r"^(?:there|here|him|her|that|this|these|those|it|both|on|in|after|before|at|to|as|a member|the following|as |working |studying |an? (?:employee|professor|student)|in |from |no |none|to |at |under |(?:the )?(?:same|provided|available) )\b"
            ).search(val)
        ):
            continue
        if (
            role == "party"
            and _rx(r"\b(?:parliament|assembly|senate|council|legislature|congress)\b").search(val)
            and not _rx(r"\bparty\b").search(val)
        ):
            continue
        if _rx(r"^(?:" + _MONTH + r"\s+\d{4}|\d+ (?:years?|months?))$").search(val):
            continue
        if _rx(
            r"\b(?:was|were|is|are) (?:approximately|about|roughly)|\b(?:and|then|to) (?:began|had|was|started|served)\b"
        ).search(val):
            continue
        if (
            (val.lower() in q or val.lower().removeprefix("the ") in q)
            and re.search(r"\b(?:after|before)\b", q)
            and not conclusion
        ):
            continue
        claims.append((conclusion, lo + a, lo + end, "relation"))
    finals = [v for v in claims if v[0]]
    if finals:
        claims = finals
    if (
        claims
        and not finals
        and _rx(
            r"(?:preceded.{0,10}not followed|followed.{0,10}not preceded|instead of|actually the opposite|contradicts|conflicting answers)"
        ).search(text)
    ):
        return empty("conflict")
    if claims:
        _, a, b, rule = claims[0]
        if len(claims) > 1:
            for _, c, d, _ in claims[1:]:
                if (
                    text[c:d].lower() not in text[a:b].lower()
                    and text[a:b].lower() not in text[c:d].lower()
                ):
                    return empty("competing_claims")
        if denied and _rx(
            r"\b(?:matching|exactly|specifically|specific (?:employer|party|school)|for (?:that|this) (?:time|date|month|period)|immediately (?:before|after))\b"
        ).search(" ".join(denied)):
            return refusal
        return copy(a, b, "conclusion" if finals else rule)
    return refusal if denied else empty("no_unique_claim")


def freeze(folder, *, partial=False):
    with log.FileLock(folder / "batch.lock", timeout=0):
        return freeze_snapshot(folder, partial)


def freeze_snapshot(folder, partial):
    questions = data.load_queries(data.DATA / "queries.jsonl")
    ids = {str(q["query_id"]) for q in questions}
    if not (folder / SOURCES[0]).exists():
        raise ValueError("No raw_predictions.jsonl yet. Run query before scoring.")
    raw = indexed(jsonl(folder / SOURCES[0]), ids)
    if not partial and (len(raw) != 329 or any(not (folder / n).is_file() for n in SOURCES)):
        raise ValueError(
            "Expected 329 predictions. Use --partial only for a fixed-denominator diagnostic."
        )
    final = []
    for q in questions:
        qid = q["query_id"]
        r = raw.get(str(qid), {})
        if r.get("question", q["query"]) != q["query"]:
            raise ValueError("Changed question: " + str(qid))
        visible = r.get("raw_response") or ""
        status = r.get("status", "MISSING")
        fields = (
            extract(q["query"], visible)
            if status == "OK"
            else dict(
                status=status
                if status in ("UNKNOWN", "NOT_SENT", "MISSING", "REFUSED")
                else "FAILED",
                final_answer="",
                start=None,
                end=None,
                rule=status,
            )
        )
        final.append(
            dict(
                query_id=qid,
                question=q["query"],
                raw_response=visible,
                raw_response_id=r.get("raw_response_id"),
                parse_rule_version=VERSION,
                **fields,
            )
        )
    # Snapshot the exact source bytes before opening the evaluation directory.
    sources = {name: (folder / name).read_bytes() for name in SOURCES if (folder / name).is_file()}
    if (
        indexed(
            [
                json.loads(s)
                for s in sources[SOURCES[0]].decode("utf-8-sig").splitlines()
                if s.strip()
            ],
            ids,
        )
        != raw
    ):
        raise RuntimeError("Predictions changed during freeze")
    parser = Path(__file__)
    tag = log.digest(
        [log.checksum(parser), {k: hashlib.sha256(v).hexdigest() for k, v in sources.items()}]
    )
    dest = folder / "evaluation" / tag[:16]
    if (dest / "freeze.json").exists():
        verify(dest)
        return dest
    dest.mkdir(exist_ok=True, parents=True)
    for name, b in sources.items():
        (dest / name).write_bytes(b)
    (dest / "parser.py").write_bytes(parser.read_bytes())
    log.write(dest / FINAL, final, lines=True)
    log.write(
        dest / "freeze.json",
        dict(
            version=VERSION,
            dataset=data.DATASET,
            supplied=len(raw),
            hashes={name: log.checksum(dest / name) for name in [*sources, FINAL, "parser.py"]},
        ),
    )
    return dest


def verify(dest):
    frozen = log.read(dest / "freeze.json")
    if not {SOURCES[0], FINAL, "parser.py"} <= set(frozen["hashes"]):
        raise ValueError("Incomplete freeze")
    for name, digest in frozen["hashes"].items():
        if log.checksum(dest / name) != digest:
            raise ValueError("Modified frozen file: " + name)
    if log.checksum(Path(__file__)) != frozen["hashes"]["parser.py"]:
        raise ValueError("Changed parser. Create a new snapshot.")
    return frozen


def context_metrics(rank, refs):
    if rank is None or not refs:
        return None
    ids = list(dict.fromkeys(rank))
    hit = [int(doc in refs) for doc in ids]
    p, r = sum(hit) / max(1, len(ids)), sum(hit) / len(refs)
    result = dict(
        P=p,
        R=r,
        F1=2 * p * r / (p + r) if p + r else 0,
        MRR=1 / (hit.index(1) + 1) if 1 in hit else 0,
        AllDoc=int(sum(hit) == len(refs)),
    )
    for k in (5, 10, 20):
        count = sum(hit[:k])
        ideal = sum(1 / math.log2(i + 2) for i in range(min(k, len(refs))))
        result[f"P@{k}"] = count / k
        result[f"R@{k}"] = count / len(refs)
        result[f"nDCG@{k}"] = sum(v / math.log2(i + 2) for i, v in enumerate(hit[:k])) / ideal
    return result


def module(path):
    spec = importlib.util.spec_from_file_location(path.stem, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def score(dest, handoff=data.HANDOFF):
    frozen = verify(dest)
    manifest = log.read(handoff / "manifest.json")["files"]
    hashes = {
        k: log.checksum(handoff / k) for k in ["score_answers.py", "native_dyg_evaluate.py", LABELS]
    }
    if any(manifest[k]["sha256"] != v for k, v in hashes.items()):
        raise ValueError("Modified scoring source or labels")
    if (dest / "scores.json").exists():
        previous = log.read(dest / "scores.json")
        if previous["scoring_sources"] != hashes:
            raise ValueError("Existing scores use different inputs")
        return previous
    import pandas as pd

    scoring = module(handoff / "score_answers.py")
    report = scoring.score(handoff, data.DATASET, dest / FINAL)
    report["scoring_sources"] = hashes
    labels = jsonl(handoff / LABELS)
    ids = {str(row["query_id"]) for row in labels}
    final = indexed(jsonl(dest / FINAL), ids)
    ordered = [final[str(x["query_id"])] for x in labels]
    if len(ordered) != 329 or len(ids) != 329:
        raise ValueError("Invalid denominator")
    # Keep the full visible-response diagnostic independent of the parsed primary score.
    full = [dict(query_id=r["query_id"], final_answer=r["raw_response"]) for r in ordered]
    log.write(dest / "full_response.jsonl", full, lines=True)
    diag = scoring.score(handoff, data.DATASET, dest / "full_response.jsonl")
    report["full_response_diagnostic"] = {k: v for k, v in diag.items() if k != "per_question"}
    _, dyg = (
        module(handoff / "native_dyg_evaluate.py")
        .Evaluator()
        .short_eval(
            pd.DataFrame(
                dict(
                    answer=[x["answer"] for x in labels],
                    output=[x["final_answer"] for x in ordered],
                )
            )
        )
    )
    rows = report["per_question"]
    for i, row in enumerate(rows):
        for key in ("accuracy", "precision", "recall", "f1", "em"):
            row["DyG_native_" + key] = float(dyg.iloc[i][key])
        row["full_response_contains"] = diag["per_question"][i]["Accuracy_contains_gold"]
    retrieval = dict(
        denominator=329,
        unit="unique context document",
        note="Context-document diagnostics only. Sentence, reasoning-chain and temporal constraint scores are NA.",
    )
    docs = {v["document_id"] for v in jsonl(data.DATA / "documents.jsonl")}
    for kind, name in [("Native", SOURCES[1]), ("Delivered", SOURCES[2])]:
        ranking = indexed(jsonl(dest / name), ids) if name in frozen["hashes"] else {}
        valid = []
        for row, label in zip(rows, labels, strict=True):
            rank = ranking.get(str(row["query_id"]), {}).get("document_ids")
            if rank is not None and (not isinstance(rank, list) or not set(rank) <= docs):
                raise ValueError("Invalid ranked documents")
            values = context_metrics(rank, set(label["reference_document_ids"]))
            row[kind + "_known"] = values is not None
            if values is not None:
                valid.append(values)
                row.update({kind + "_" + k: v for k, v in values.items()})
        means = {k: statistics.mean(row[k] for row in valid) for k in valid[0]} if valid else None
        retrieval[kind] = dict(
            valid=len(valid),
            unknown=329 - len(valid),
            valid_macro=means,
            full_macro=means if len(valid) == 329 else None,
        )
    report["status_percent"] = {k: 100 * v / 329 for k, v in report["statuses"].items()}
    report["parse_rules"] = Counter(r["rule"] for r in ordered)
    report["supplied"] = frozen["supplied"]
    log.write(dest / "retrieval_metrics.json", retrieval)
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
    writer.writeheader()
    writer.writerows(rows)
    log.write(dest / "per_question_scores.csv", stream.getvalue(), text=True)
    log.write(dest / "scores.json", report)
    return report
