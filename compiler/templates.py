"""
Deterministic template compiler for the desk's standard sentence forms.

Fallback when Gemini fails.  Handles: if/when introductions, outcome-first
or outcome-last clauses (decision / reason / freeze / stop), grouping
phrases ("both ... and ...", "either ... or ...", "all of these: ...",
"any one of these: ...", "three things: ..."), boundary words, in/not_in
lists (including empty lists), contains_any, is_missing, neq, quoted open
text values, "the number N" / "the string ..." typing, and the common
fact/feature names by meaning (amount, SIM-swap minutes, failed logins,
outgoing-payment counts, new payee, ...).  Anything it cannot recognise
returns None rather than guessing.
"""

import re
from typing import Any, Optional

_NOVALUE = object()

# Defined {N} windows per parameterized feature family, for reference.
FEATURE_WINDOWS = {
    "f.failed_logins_": {20, 30, 45, 60},
    "f.out_count_": {10, 15, 20, 25, 30},
    "f.out_sum_": {15, 30, 60, 90},
}

_EVENT_TYPE_PLAIN = [
    ("incoming remittance", "REMITTANCE_IN"),
    ("remittance", "REMITTANCE_IN"),
    ("mfs cash-out", "MFS_CASHOUT"),
    ("mfs cashout", "MFS_CASHOUT"),
    ("card payment", "CARD_TXN"),
    ("bill payment", "BILL_PAY"),
    ("salary credit", "SALARY_CREDIT"),
    ("analyst verdict", "ANALYST_VERDICT"),
    ("device change", "DEVICE_CHANGE"),
    ("sim swap", "SIM_SWAP"),
    ("password reset", "PASSWORD_RESET"),
    ("beneficiary add", "BENEFICIARY_ADD"),
    ("transfer", "TRANSFER"),
    ("login", "LOGIN"),
]


def compile_with_templates(text: str, rule_meta: dict) -> Optional[dict]:
    """Compile *text* deterministically, or return None. Never raises."""
    try:
        if not isinstance(text, str) or not text.strip():
            return None
        rule_id = (rule_meta or {}).get("id", "unknown")
        outcome = _parse_outcome(text)
        if not outcome:
            return None
        condition_text = _strip_outcome(text)
        condition = _parse_condition(condition_text)
        if condition is None:
            return None
        return {
            "id": rule_id,
            "when": condition,
            "then": outcome["then"],
            "stop": outcome["stop"],
        }
    except Exception:
        return None


# ------------------------------------------------------------------ outcome

def _norm(s: str) -> str:
    return s.replace("\u2019", "'").replace("\u2018", "'").replace("`", "'")


def _parse_outcome(text: str) -> Optional[dict]:
    lower = _norm(text).lower()
    decision = None
    m = re.search(r"\b(approve|hold|decline)\s+it\b", lower)
    if m:
        decision = {"approve": "APPROVE", "hold": "HOLD", "decline": "DECLINE"}[m.group(1)]
    if not decision:
        return None

    reason = "NONE"
    if "no fraud reason" in lower:
        reason = "NONE"
    else:
        for phrase, code in [
            ("account takeover", "ACCOUNT_TAKEOVER"),
            ("mule activity", "MULE_ACTIVITY"),
            ("social engineering scam", "SOCIAL_ENGINEERING_SCAM"),
            ("card testing", "CARD_TESTING"),
            ("dormant reactivation", "DORMANT_REACTIVATION"),
        ]:
            if phrase in lower:
                reason = code
                break

    freeze = "freeze the account" in lower
    if freeze and decision != "DECLINE":
        return None

    if re.search(r"\bdo(?:n't| not)\s+check\s+any\s+further\s+rules\b", lower):
        stop = True
    elif "keep checking the rest" in lower:
        stop = False
    else:
        return None

    return {"then": {"decision": decision, "reason": reason, "freeze": freeze}, "stop": stop}


def _strip_outcome(text: str) -> str:
    s = _norm(text)
    patterns = [
        r"\bonce\s+that\s+matches\b,?",
        r"\b(?:approve|hold|decline)\s+it(?:\s+for\s+the\s+analysts)?",
        r"\bwith\s+no\s+fraud\s+reason\b",
        r"\bas\s+(?:an?\s+|the\s+)?(?:account\s+takeover|mule\s+activity|social\s+engineering\s+scam|card\s+testing|dormant\s+reactivation)\b",
        r"\bfreeze\s+the\s+account\b",
        r"\bdo(?:n't| not)\s+check\s+any\s+further\s+rules\b",
        r"\bkeep\s+checking\s+the\s+rest\b",
    ]
    for pat in patterns:
        s = re.sub(pat, " ", s, flags=re.IGNORECASE)
    return s


# --------------------------------------------------------------- splitting

def _top_level_indices(text: str, needle: str) -> list:
    """Indices where *needle* (lowercase) occurs outside quotes/parens/brackets."""
    lower = text.lower()
    out = []
    in_quote = False
    paren = 0
    bracket = 0
    i = 0
    n = len(text)
    while i < n:
        ch = text[i]
        if ch == '"':
            in_quote = not in_quote
            i += 1
            continue
        if not in_quote:
            if ch == "(":
                paren += 1
            elif ch == ")":
                paren = max(0, paren - 1)
            elif ch == "[":
                bracket += 1
            elif ch == "]":
                bracket = max(0, bracket - 1)
            elif paren == 0 and bracket == 0 and lower.startswith(needle, i):
                out.append(i)
                i += len(needle)
                continue
        i += 1
    return out


def _split_on_char(text: str, chars: str) -> list:
    parts = []
    last = 0
    idxs = []
    for ch in set(chars):
        idxs.extend(_top_level_indices(text, ch))
    for idx in sorted(idxs):
        parts.append(text[last:idx])
        last = idx + 1
    parts.append(text[last:])
    return parts


def _split_on_word(text: str, word: str) -> list:
    """Split on top-level ' word ' (word boundaries)."""
    pat = re.compile(rf"\s+{re.escape(word)}\s+", re.IGNORECASE)
    # Find candidate matches, keep only top-level ones.
    starts = []
    for m in pat.finditer(text):
        # Determine depth at the word itself.
        word_start = text.lower().find(word, m.start(), m.end())
        if not word_start:
            continue
        prefix = text[:word_start]
        if prefix.count('"') % 2 == 1:
            continue
        if prefix.count("(") - prefix.count(")") != 0:
            continue
        if prefix.count("[") - prefix.count("]") != 0:
            continue
        if word == "or":
            # "X or more" / "X or less" / "missing or null" are boundary /
            # operator phrases, not clause separators.
            following = text[m.end():].lower()
            if re.match(r"(?:more|less|null)\b", following):
                continue
        starts.append((m.start(), m.end()))
    parts = []
    last = 0
    for s, e in starts:
        parts.append(text[last:s])
        last = e
    parts.append(text[last:])
    return parts


def _is_list_continuation(segment: str, previous: str) -> bool:
    p = segment.strip()
    prev_lower = previous.lower()
    if not any(ph in prev_lower for ph in ("is one of", "is none of", "contains any of these")):
        return False
    if not p:
        return True
    if p.startswith('"'):
        return True
    if p.lower().startswith("ignoring case"):
        return True
    # Bare value token (numbers, enums, booleans, age bands).
    if re.fullmatch(r"[\w.\-+]+", p, flags=re.UNICODE):
        return True
    if re.match(r"(or|and)\s+", p, flags=re.IGNORECASE):
        return True
    return False


def _split_list_segments(text: str) -> list:
    raw = _split_on_char(text, ",;")
    out: list[str] = []
    for part in raw:
        p = part.strip()
        if not p:
            continue
        # Drop pure outcome-remnant fragments ("then", "and .", ...).
        if _clean(_strip_leading_connectors(p)) == "":
            continue
        if out and (p.lower().startswith("which is ") or p.lower().startswith("which are ")):
            out[-1] = out[-1] + ", " + p
            continue
        if out and _is_list_continuation(p, out[-1]):
            out[-1] = out[-1] + ", " + p
            continue
        out.append(p)
    return out


# NOTE: "all of these" / "any one of these" / "three things ..." are NOT
# stripped here: they carry group meaning and are consumed by
# _explicit_group.  Only pure anaphora fillers are stripped.
_LEADING_FILLERS = [
    r"^\s*on\s+top\s+of\s+both\s+of\s+those\b[\s:,]*",
    r"^\s*both\s+of\s+those\b[\s:,]*",
    r"^\s*both\s+of\s+these\b[\s:,]*",
]


def _strip_leading_connectors(s: str) -> str:
    """Strip leading and/then/when/if and 'on top of both of those' etc.

    Deliberately does NOT strip a leading either/both: those carry group
    meaning for the recursive parse.
    """
    prev = None
    cur = s.strip()
    while prev != cur:
        prev = cur
        cur = re.sub(r"^\s*(?:and|then|when|if)\b[\s:,]*", "", cur, flags=re.IGNORECASE)
        for pat in _LEADING_FILLERS:
            stripped = re.sub(pat, "", cur, flags=re.IGNORECASE)
            # 'both of those either ...' -> keep 'either ...'
            cur = stripped
            if cur != prev:
                break
    return cur.strip(" \t\r\n,;:")


def _clean(s: str) -> str:
    s = s.strip()
    # Trailing sentence full stop (a segment ending '.' after a closing
    # quote still loses the full stop).
    if s.endswith("."):
        s = s[:-1].rstrip()
    return s.strip(" \t\r\n,;:")


# ------------------------------------------------------------ condition parse

def _parse_empty_group(segment: str):
    lower = segment.lower()
    if "empty list of conditions" not in lower:
        return None
    if "all of" in lower:
        return {"all": []}
    if "any of" in lower:
        return {"any": []}
    return None


def _parse_condition(text: str) -> Optional[dict]:
    if text is None:
        return None
    text = _clean(_strip_leading_connectors(text))
    if not text:
        return None

    empty = _parse_empty_group(text)
    if empty is not None:
        return empty

    lower = text.lower()

    # "it is not the case that ..." over what follows.
    phrase = "it is not the case that"
    idx = lower.find(phrase)
    if idx >= 0:
        prefix = text[:idx].strip(" ,:")
        inner_text = text[idx + len(phrase):].strip()
        inner = _parse_condition(inner_text) if inner_text else None
        if inner is None:
            return None
        prefix = _strip_leading_connectors(prefix)
        if prefix:
            first = _parse_condition(prefix)
            if first is not None:
                return {"all": [first, {"not": inner}]}
        return {"not": inner}

    # Explicit group markers at the start.
    explicit, body = _explicit_group(text)
    if explicit:
        children = _parse_list_body(body, explicit)
        if children:
            return {explicit: children}
        # Single-leaf group only when the body really is one clause;
        # never guess one leaf out of several clauses.
        if (
            len(_split_list_segments(body)) == 1
            and len(_split_on_word(body, "or")) == 1
            and len(_split_on_word(body, "and")) == 1
        ):
            leaf = _parse_leaf(body)
            if leaf is not None:
                return {explicit: [leaf]}
        return None

    # Comma/semicolon list with no explicit marker reads as "all".
    segments = _split_list_segments(text)
    if len(segments) > 1:
        children = []
        for seg in segments:
            child = _parse_condition(seg)
            if child is None:
                return None
            children.append(child)
        return {"all": children}

    seg = _strip_leading_connectors(text)

    # "either A or B" (possibly after a leading clause in the same segment).
    m = re.search(r"\beither\b", seg, flags=re.IGNORECASE)
    if m:
        prefix = seg[: m.start()].strip(" ,:")
        rest = seg[m.end():]
        parts = [p for p in _split_on_word(rest, "or") if p.strip()]
        if len(parts) >= 2:
            children = []
            ok = True
            for p in parts:
                child = _parse_condition(p)
                if child is None:
                    ok = False
                    break
                children.append(child)
            if ok:
                node = {"any": children}
                prefix = _strip_leading_connectors(prefix)
                if prefix:
                    first = _parse_condition(prefix)
                    if first is not None:
                        return {"all": [first, node]}
                return node

    # "A and B" with no comma: split first when *every* part parses as its
    # own condition (a single leaf mentioning "and" simply falls through).
    if "missing or null" not in seg.lower():
        and_parts = [p for p in _split_on_word(seg, "and") if p.strip()]
        if len(and_parts) >= 2:
            children = []
            for p in and_parts:
                child = _parse_condition(p)
                if child is None:
                    children = []
                    break
                children.append(child)
            if children:
                return {"all": children}

    leaf = _parse_leaf(seg)
    if leaf is not None:
        return leaf

    # Single segment joined by "and" -> all.
    if "missing or null" not in seg.lower():
        and_parts = [p for p in _split_on_word(seg, "and") if p.strip()]
        if len(and_parts) >= 2:
            children = []
            for p in and_parts:
                child = _parse_condition(p)
                if child is None:
                    children = []
                    break
                children.append(child)
            if children:
                return {"all": children}

    # Single segment joined by "or" -> any (only reached if leaf parsing failed,
    # so boundary phrases such as "5 or more" have already been consumed).
    if "missing or null" not in seg.lower():
        or_parts = [p for p in _split_on_word(seg, "or") if p.strip()]
        if len(or_parts) >= 2:
            children = []
            for p in or_parts:
                child = _parse_leaf(p.strip())
                if child is None:
                    children = []
                    break
                children.append(child)
            if children:
                return {"any": children}

    return None


def _explicit_group(text: str):
    """Return (kind, body) if *text* starts with a grouping phrase."""
    patterns = [
        ("any", r"^\s*any\s+one\s+of\s+these\b[\s:,]*"),
        ("any", r"^\s*any\s+of\s+these\b[\s:,]*"),
        ("any", r"^\s*either\b[\s:,]*"),
        ("all", r"^\s*all\s+of\s+these\b[\s:,]*"),
        ("all", r"^\s*(?:two|three|four|five|six|seven|eight|nine|\d+)\s+things(?:\s+come\s+together)?\b[\s:,]*"),
        ("all", r"^\s*both\b[\s:,]*"),
    ]
    for kind, pat in patterns:
        m = re.match(pat, text, flags=re.IGNORECASE)
        if m:
            return kind, text[m.end():].strip()
    return None, text


def _parse_list_body(body: str, kind: str) -> Optional[list]:
    body = body.strip()
    if not body:
        return None
    if kind == "any":
        segments: list[str] = []
        or_parts = [body] if "missing or null" in body.lower() else _split_on_word(body, "or")
        for part in or_parts:
            segments.extend(_split_list_segments(part))
        children = []
        for seg in segments:
            child = _parse_condition(seg)
            if child is None:
                return None
            children.append(child)
        return children or None
    # all
    segments = _split_list_segments(body)
    if len(segments) == 1:
        and_parts = [p for p in _split_on_word(body, "and") if p.strip()]
        if len(and_parts) >= 2:
            segments = and_parts
    children = []
    for seg in segments:
        child = _parse_condition(seg)
        if child is None:
            return None
        children.append(child)
    return children or None


# ---------------------------------------------------------------- leaf parse

def _window_minutes(lower: str) -> Optional[int]:
    m = re.search(r"(-?\d+)\s+minutes?\b", lower)
    return int(m.group(1)) if m else None


def _parse_leaf(raw: str) -> Optional[dict]:
    s = _clean(_strip_leading_connectors(raw))
    if not s:
        return None
    lower = s.lower()

    # Empty value lists.
    if "empty list of values" in lower:
        fact = _map_fact_phrase(s)
        if fact:
            if "none of" in lower:
                return {"fact": fact, "op": "not_in", "value": []}
            if "one of" in lower:
                return {"fact": fact, "op": "in", "value": []}
        return None

    # is_missing
    if "is missing or null" in lower:
        before = s[: lower.find("is missing or null")]
        fact = _map_fact_phrase(before) or _map_fact_phrase(s)
        if fact:
            return {"fact": fact, "op": "is_missing", "value": None}
        return None

    # contains_any
    if "contains any of these" in lower:
        idx = lower.find("contains any of these")
        fact = _map_fact_phrase(s[:idx]) or _map_fact_phrase(s)
        after = s[idx + len("contains any of these"):]
        if fact:
            quoted = re.findall(r'"([^"]*)"', after)
            if quoted:
                return {"fact": fact, "op": "contains_any", "value": quoted}
            if "empty" in after.lower():
                return {"fact": fact, "op": "contains_any", "value": []}
            values = _parse_list_values(after, fact)
            if values is not None:
                return {"fact": fact, "op": "contains_any", "value": values}
        return None

    # in / not_in
    for phrase, op in (("is one of", "in"), ("is none of", "not_in")):
        if phrase in lower:
            idx = lower.find(phrase)
            fact = _map_fact_phrase(s[:idx]) or _map_fact_phrase(s)
            after = s[idx + len(phrase):]
            if fact:
                values = _parse_list_values(after, fact)
                if values is not None:
                    return {"fact": fact, "op": op, "value": values}
            return None

    # New-payee boolean (said without any operator word).
    is_new = _is_new_value(lower)
    if is_new is not None:
        return {"fact": "counterparty.is_new", "op": "eq", "value": is_new}

    # Confirmed-fraud boolean.
    if "confirmed" in lower and "fraud" in lower and "payee" in lower:
        val = False if ("not confirmed" in lower or "never confirmed" in lower) else True
        return {"fact": "counterparty.confirmed_fraud", "op": "eq", "value": val}

    # neq
    for phrase in ("is not equal to", "is something other than"):
        if phrase in lower:
            idx = lower.find(phrase)
            fact = _map_fact_phrase(s[:idx]) or _map_fact_phrase(s)
            value = _parse_value_after(s[idx + len(phrase):], fact, s)
            if fact and value is not _NOVALUE:
                return {"fact": fact, "op": "neq", "value": value}
            return None

    # Boundaries (before generic eq: "is 50000 Taka or more" contains "is").
    boundary = _match_boundary(lower)
    if boundary is not None:
        op, value = boundary
        fact = _map_fact_phrase(s)
        if fact:
            # Published age bands: "aged 60 or more" is the string "60+".
            if fact == "event.customer.age_band" and op == "gte":
                return {"fact": fact, "op": "eq", "value": f"{value}+"}
            return {"fact": fact, "op": op, "value": value}
        return None

    # Equality phrases.
    for phrase in ("is equal to", "equals", "equal to", "is exactly"):
        if re.search(rf"\b{re.escape(phrase)}\b", lower):
            m = re.search(rf"\b{re.escape(phrase)}\b", lower)
            idx = m.start()  # type: ignore[union-attr]
            fact = _map_fact_phrase(s[:idx]) or _map_fact_phrase(s)
            value = _parse_value_after(s[idx + len(phrase):], fact, s)
            if fact and value is not _NOVALUE:
                return {"fact": fact, "op": "eq", "value": value}
            return None

    # Implicit booleans for a successful/failed current login.
    if "login" in lower and ("succeeded" in lower or "was successful" in lower or "did succeed" in lower):
        if "not succeed" in lower or "unsuccessful" in lower or "did not succeed" in lower:
            return {"fact": "event.success", "op": "eq", "value": False}
        return {"fact": "event.success", "op": "eq", "value": True}
    if "login" in lower and "did not succeed" in lower:
        return {"fact": "event.success", "op": "eq", "value": False}

    # Generic "is/was <value>" / "is a <event type>".
    m = re.search(r"\b(is|was)\b", lower)
    if m:
        idx = m.start()
        fact = _map_fact_phrase(s[:idx]) or _map_fact_phrase(s)
        if fact:
            value = _parse_value_after(s[m.end():], fact, s)
            if value is not _NOVALUE:
                return {"fact": fact, "op": "eq", "value": value}
    return None


def _is_new_value(lower: str) -> Optional[bool]:
    never = (
        "never paid" in lower
        or "has never paid" in lower
        or "have never paid" in lower
        or "never paid before" in lower
        or "first_seen is null" in lower
        or "first seen is null" in lower
        or "no prior payment" in lower
    )
    if never and "payee" in lower:
        return True
    if ("has paid" in lower or "paid this payee before" in lower or "paid before" in lower) and "never" not in lower:
        if "payee" in lower:
            return False
    return None


_BOUNDARY_PATTERNS = [
    (r"(-?\d+)(?:\s+(?:taka|days?|times?|hours?))?(?:\s+minutes?\s+ago)?\s+or\s+more\b", "gte"),
    (r"\bat\s+least\s+(-?\d+)\b", "gte"),
    (r"(-?\d+)(?:\s+(?:taka|days?|times?|hours?))?(?:\s+minutes?\s+ago)?\s+or\s+less\b", "lte"),
    (r"\bno\s+more\s+than\s+(-?\d+)\b", "lte"),
    (r"\bmore\s+than\s+(-?\d+)\b", "gt"),
    (r"\bless\s+than\s+(-?\d+)\b", "lt"),
]


def _match_boundary(lower: str) -> Optional[tuple]:
    outside = re.sub(r'"[^"]*"', " ", lower)
    for pat, op in _BOUNDARY_PATTERNS:
        m = re.search(pat, outside)
        if m:
            return op, int(m.group(1))
    return None


# ------------------------------------------------------------- value parsing

def _parse_list_values(after: str, fact: Optional[str]):
    a = after.strip()
    if "empty" in a.lower() and "list" in a.lower():
        return []
    quoted = re.findall(r'"([^"]*)"', a)
    if quoted:
        return quoted
    a = re.sub(r"^\s*(?:these|following|values?)\s*:\s*", "", a, flags=re.IGNORECASE)
    a = re.sub(r",?\s*ignoring\s+case\s*:?\s*$", "", a.strip(), flags=re.IGNORECASE)
    a = _clean(a)
    if not a:
        return None
    tokens = [t.strip() for t in a.split(",") if t.strip()]
    values = []
    for tok in tokens:
        tok = re.sub(r"^(?:or|and)\s+", "", tok, flags=re.IGNORECASE).strip().strip('"')
        if not tok:
            continue
        values.append(_token_value(tok, fact))
    return values or None


def _token_value(tok: str, fact: Optional[str]):
    low = tok.lower()
    if re.fullmatch(r"-?\d+", tok):
        return int(tok)
    if low == "true":
        return True
    if low == "false":
        return False
    if low == "null":
        return None
    # Published enums said in plain words.
    if fact == "event.customer.age_band":
        m = re.fullmatch(r"(\d+)\s*or\s+more", low)
        if m:
            return f"{m.group(1)}+"
        m = re.fullmatch(r"(\d+)\s*(?:-|to)\s*(\d+)", low)
        if m:
            return f"{m.group(1)}-{m.group(2)}"
    return tok


def _parse_value_after(after: str, fact: Optional[str], clause: str):
    a = after.strip()
    a_clean = _clean(a)
    low = a_clean.lower()

    # "the string \"...\"" or a leading quoted value.
    if "the string" in low:
        quoted = re.findall(r'"([^"]*)"', a_clean)
        if quoted:
            return quoted[0]
    if a_clean.startswith('"'):
        quoted = re.findall(r'"([^"]*)"', a_clean)
        if quoted:
            return quoted[0]

    # "the number N"
    m = re.search(r"the\s+number\s+(-?\d+)", low)
    if m:
        return int(m.group(1))

    # Age band said in plain words: "aged 60 or more" -> "60+"; "18 to 25".
    if fact == "event.customer.age_band":
        m = re.search(r"(\d+)\s*or\s+more", low)
        if m:
            return f"{m.group(1)}+"
        m = re.search(r"(\d+)\s*(?:-|to)\s*(\d+)[+]?", low)
        if m and "+" in low[m.start():m.end() + 1]:
            return f"{m.group(1)}-{(m.group(2))}"
        m = re.search(r"(\d+)\s*(?:-|to)\s*(\d+)", low)
        if m:
            return f"{m.group(1)}-{m.group(2)}"
        quoted = re.findall(r'"([^"]*)"', a_clean)
        if quoted:
            return quoted[0]

    # Booleans / null as the named type.
    if re.search(r"\btrue\b", low) and ("is" in low or low.strip().startswith("true")):
        # Only treat as boolean when the value itself is true/false, not when
        # trailing prose happens to contain the word.
        if re.fullmatch(r"(?:is\s+)?true\.?", low.strip()):
            return True
    if re.fullmatch(r"(?:is\s+)?true\.?", low.strip()):
        return True
    if re.fullmatch(r"(?:is\s+)?false\.?", low.strip()):
        return False
    if re.fullmatch(r"(?:is\s+)?null\.?", low.strip()):
        return None

    # Published enum values by plain words, per fact.
    enum_value = _enum_value_for_fact(fact, a_clean, clause)
    if enum_value is not _NOVALUE:
        return enum_value

    # A quoted value anywhere in the remainder (e.g.  is "Dhaka").
    quoted = re.findall(r'"([^"]*)"', a_clean)
    if quoted:
        return quoted[0]

    # Numeric token.
    string_facts = {
        "event.rail", "event.customer.segment", "event.customer.age_band",
        "event.entry_mode", "event.type", "event.method", "event.verdict",
        "event.memo", "event.geo", "event.customer.home_geo",
        "event.merchant.category", "event.merchant.country",
        "event.biller_category", "event.counterparty.bank",
        "event.counterparty.name", "event.beneficiary.bank",
        "event.beneficiary.name", "event.source", "event.source_country",
        "event.device_id", "event.card_id", "event.agent_id",
        "event.account_id", "event.customer.id", "event.merchant.id",
        "event.counterparty.account_id", "event.beneficiary.account_id",
        "event.old_device_id", "event.new_device_id", "event.counterparty.first_seen",
    }
    if fact not in string_facts:
        m = re.search(r"-?\d+", a_clean)
        if m and fact is not None:
            return int(m.group(0))

    # Bare single token.
    if re.fullmatch(r"[^\s,;:]+", a_clean):
        return a_clean.strip('"')
    return _NOVALUE


def _enum_value_for_fact(fact, after: str, clause: str):
    low_after = after.lower()
    low_clause = clause.lower()
    if fact == "event.type":
        for plain, code in _EVENT_TYPE_PLAIN:
            if plain in low_after or plain in low_clause:
                return code
        return _NOVALUE
    if fact == "event.rail":
        for word in ("npsb", "beftn", "rtgs", "internal"):
            if re.search(rf"\b{word}\b", low_after) or re.search(rf"\b{word}\b", low_clause):
                return word.upper()
        return _NOVALUE
    if fact == "event.customer.segment":
        for plain, code in [
            ("expat family", "EXPAT_FAMILY"), ("expat", "EXPAT_FAMILY"),
            ("elderly", "ELDERLY"), ("student", "STUDENT"),
            ("salaried", "SALARIED"), ("business", "BUSINESS"),
            ("general", "GENERAL"),
        ]:
            if plain in low_after or plain in low_clause:
                return code
        return _NOVALUE
    if fact == "event.entry_mode":
        if "point of sale" in low_clause or re.search(r"\bpos\b", low_clause):
            return "POS"
        if "online" in low_clause:
            return "ONLINE"
        return _NOVALUE
    if fact == "event.verdict":
        if "legit" in low_after or "legit" in low_clause:
            return "LEGIT"
        if "fraud" in low_after or "fraud" in low_clause:
            return "FRAUD"
        return _NOVALUE
    if fact == "event.method":
        m = re.search(r"SMS_OTP|CALL_CENTER", after)
        if m:
            return m.group(0)
        return _NOVALUE
    return _NOVALUE


# -------------------------------------------------------------- fact mapping

def _map_fact_phrase(phrase: str) -> Optional[str]:
    if not phrase:
        return None
    p = phrase.lower()
    w = _window_minutes(p)

    # Built-in facts first (they shadow event-field nouns).
    if "beneficiary" in p and ("minutes" in p or "since" in p) and "added" in p:
        return "counterparty.mins_since_beneficiary_add"
    if "confirmed" in p and "fraud" in p and "payee" in p:
        return "counterparty.confirmed_fraud"
    if "first paid" in p and "days" in p:
        return "counterparty.first_seen_days"
    if "never paid" in p or "first_seen is null" in p or "first seen is null" in p:
        return "counterparty.is_new"
    if "percentage" in p or "percent" in p or "pct" in p:
        if "monthly" in p or "average" in p or "avg" in p:
            return "txn.amount_pct_of_monthly_avg"
    if "balance" in p or "could still spend" in p or "still spend" in p:
        return "account.balance"
    if "home" in p and ("geo" in p or "home city" in p or "home district" in p or "usual city" in p or "usual district" in p):
        if "exactly" in p or "same" in p or "is home" in p or "in the customer" in p:
            return "txn.geo_is_home"
    if "hour" in p and ("dhaka" in p or "clock" in p or "time of day" in p):
        return "txn.hour"

    # "Minutes since" features.
    if "sim" in p and "swap" in p:
        return "f.mins_since_sim_swap"
    if "device" in p and "change" in p and ("latest" in p or "last" in p or "most recent" in p) and "minutes since" in p:
        return "f.mins_since_device_change"
    if "password" in p and "reset" in p and "method" not in p and ("minutes" in p or "since" in p or "ago" in p):
        if "latest" in p or "last" in p or "since" in p or "minutes ago" in p:
            return "f.mins_since_reset"
    if "device" in p and "change" in p and ("minutes ago" in p or "minutes since" in p):
        return "f.mins_since_device_change"

    # Latest-earlier-value features.
    if "memo" in p and ("latest" in p or "last" in p or "most recent" in p) and "earlier" in p:
        if "cash" in p or "mfs" in p:
            return "f.last_out_memo"
        return "f.last_memo"
    if "reset" in p and "method" in p and ("latest" in p or "last" in p or "most recent" in p):
        return "f.last_reset_method"
    if "new device" in p and "device change" in p and ("latest" in p or "last" in p):
        return "f.new_device"

    # Distinct-agent count.
    if "agent" in p and ("different" in p or "distinct" in p or "number of" in p) and w:
        return f"f.agents_{w}m" if w == 90 else f"f.agents_{w}m"

    # Failed logins on the same device (before the customer-level count).
    if "same device" in p and "fail" in p and "log" in p and w:
        return f"f.dev_fail_{w}m"

    # Minutes since a failed / successful login.
    if "fail" in p and "log" in p and "times" not in p:
        if "since" in p or "latest failed" in p or "last failed" in p or "most recent failed" in p or "minutes ago" in p:
            return "f.mins_since_fail"
    if "login" in p and ("successful" in p or "succeeded" in p) and ("since" in p or "latest" in p or "last" in p or "minutes ago" in p):
        return "f.mins_since_login"

    # Failed-login count in a window.
    if "fail" in p and "log" in p and w:
        if w == 25:
            return "f.failed_25m"
        return f"f.failed_logins_{w}m"

    # Minutes since the last outgoing payment.
    if re.search(r"minutes?\s+(?:ago|since)", p) and ("outgoing" in p or "last payment" in p or "last transfer" in p):
        if "outgoing" in p or "last payment" in p:
            return "f.mins_since_out"

    # Outgoing sums (before the count: a sum clause also says "outgoing
    # payments", but a count clause says "number of ... payments", never
    # "sum" / "total amount").
    if ("outgoing" in p or "transfers" in p) and w and (
        "sum" in p or "total amount" in p or ("total" in p and "amount" in p)
    ):
        if "never paid" in p or "new payee" in p or "first_seen" in p or "first seen" in p:
            return "f.out_new_sum_90m" if w == 90 else f"f.out_new_sum_{w}m"
        if w == 30 and ("including this" in p or "including the current" in p or "current event also counts" in p):
            return "f.out_sum_30m_inc"
        return f"f.out_sum_{w}m"

    # Outgoing-payment count in a window.
    if "outgoing payment" in p and w:
        if w == 60:
            return "f.out_cnt_60m"
        return f"f.out_count_{w}m"

    # Card-payment maxima / counts.
    if "card payment" in p and w and ("largest" in p or "maximum" in p or "biggest" in p or "max" in p):
        if w == 120:
            return "f.card_max_120m"
        if w == 30:
            return "f.card_max_30m"
        return f"f.card_max_{w}m"
    if "card payment" in p and w and ("in the" in p or "number" in p or "times" in p):
        return {5: "f.card_cnt_5m", 10: "f.card_count_10m", 15: "f.card_txn_15m", 30: "f.card_30m"}.get(
            w, f"f.card_count_{w}m"
        )

    # Cash-out maxima / counts.
    if ("cash-out" in p or "cash out" in p) and w and ("largest" in p or "maximum" in p or "biggest" in p):
        return "f.cash_max_45m" if w == 45 else f"f.cash_max_{w}m"
    if ("cash-out" in p or "cash out" in p) and w and ("in the" in p or "number" in p or "times" in p):
        if w == 60:
            return "f.cash_count_60m"
        if w == 10:
            return "f.cashouts_10m"
        return f"f.cashouts_{w}m"

    # Bill-payment count.
    if "bill payment" in p and w:
        return "f.bills_20m" if w == 20 else f"f.bills_{w}m"

    # Distinct senders to the same payee.
    if "payee" in p and ("different" in p or "distinct" in p) and ("sender" in p or "payer" in p or "account" in p) and w:
        if w == 15:
            return "f.senders_15m"
        if w == 30:
            return "f.cp_senders_30m"
        if w == 60:
            if "including" in p or "this one" in p or "also counts" in p:
                return "f.senders_to_cp_60m"
            return "f.payers_60m"
        return f"f.payers_{w}m"

    # Transfer maximum.
    if "transfer" in p and w and ("largest" in p or "maximum" in p or "biggest" in p or re.search(r"\bmax\b", p)):
        return "f.tr_max_60m" if w == 60 else f"f.tr_max_{w}m"

    # Distinct devices for a customer.
    if "device" in p and ("different" in p or "distinct" in p) and "login" in p and w:
        return "f.devices_60m" if w == 60 else f"f.devices_{w}m"

    # "the payee is new" as a subject phrase (e.g. "... equals the number 1").
    if "payee" in p and ("is new" in p or "new payee" in p):
        return "counterparty.is_new"

    # Event fields by meaning.
    if "remittance" in p and "country" in p:
        return "event.source_country"
    if "seq" in p and ("verdict" in p or "earlier event" in p):
        return "event.ref_seq"
    if "verdict" in p:
        return "event.verdict"
    if "salary" in p or "source" in p.split(" is ")[0]:
        if "salary" in p or "source" in p:
            return "event.source"
    if "memo" in p:
        return "event.memo"
    if "method" in p or "password was reset by" in p or "how the password" in p:
        return "event.method"
    if "merchant" in p and "country" in p:
        return "event.merchant.country"
    if "merchant" in p and ("category" in p or "sells" in p or "kind" in p):
        return "event.merchant.category"
    if "merchant" in p and ("id" in p or "which merchant" in p or "merchant is" in p):
        return "event.merchant.id"
    if "biller" in p or ("bill" in p and "category" in p):
        return "event.biller_category"
    if "entry mode" in p or "used online" in p or "was online" in p or "point of sale" in p:
        return "event.entry_mode"
    if "rail" in p or re.search(r"\b(sent|via|through|by)\s+(npsb|beftn|rtgs|internal)\b", p):
        return "event.rail"
    if "beneficiary" in p and "bank" in p:
        return "event.beneficiary.bank"
    if "beneficiary" in p and "name" in p:
        return "event.beneficiary.name"
    if "beneficiary" in p and "account" in p:
        return "event.beneficiary.account_id"
    if "payee" in p and "bank" in p:
        return "event.counterparty.bank"
    if "payee" in p and "name" in p:
        return "event.counterparty.name"
    if "first paid" in p and "date" in p:
        return "event.counterparty.first_seen"
    if "payee" in p and "account" in p:
        return "event.counterparty.account_id"
    if "account" in p and "opened" in p:
        return "event.customer.account_age_days"
    if "last active" in p:
        return "event.customer.last_active_days"
    if "average monthly" in p or "avg monthly" in p or "monthly outgoing" in p:
        return "event.customer.avg_monthly_out"
    if "segment" in p or re.search(r"\b(elderly|student|salaried|business|expat(?:\s+family)?|general)\b[^.]*\bcustomers?\b", p):
        return "event.customer.segment"
    if "age band" in p or "aged" in p or re.search(r"\bage\b", p):
        return "event.customer.age_band"
    if "usual city" in p or "usual district" in p or "home city" in p or "home district" in p or "home_geo" in p:
        return "event.customer.home_geo"
    if "agent" in p:
        return "event.agent_id"
    if "card" in p and ("card id" in p or "card is" in p or "card used" in p or "used card" in p):
        return "event.card_id"
    if "success" in p or "login worked" in p or "login succeeded" in p:
        return "event.success"
    if "device" in p:
        return "event.device_id"
    if "geo" in p or "where this event was made" in p:
        return "event.geo"
    if "amount" in p:
        return "event.amount"
    if "event type" in p or re.search(r"\bis\s+(?:a\s+|an\s+)?(transfer|login|device change|sim swap|password reset|beneficiary add|mfs cash-out|card payment|bill payment|salary credit|incoming remittance|analyst verdict)\b", p):
        return "event.type"
    if "account id" in p or re.search(r"\baccount\s+is\b", p):
        return "event.account_id"
    return None
