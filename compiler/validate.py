"""
Deterministic validation of a compiled rule against its English text.

Two layers:
1. Structural: exact keys at every level, depth <= 5, known operators,
   decision/reason enums, real booleans for freeze/stop, freeze only on
   DECLINE, value types per operator (booleans are not integers).
2. Text cross-checks (rule_language.txt section 1.7 conventions):
   - boundary phrases ("X or more" / "at least X" = gte, "X or less" /
     "no more than X" = lte, "more than X" = gt, "less than X" = lt) must
     appear as a leaf op+value, and vice versa;
   - every number in the text outside quoted segments must appear in the
     compiled JSON (integer value, digits in a fact name such as
     f.out_count_10m, or digits in a string value), and every integer in
     the compiled JSON must appear in the text;
   - every "quoted" string in the text must appear exactly (case, spacing,
     Bangla preserved) as some string value;
   - "it is not the case that" -> a not node; "is none of" -> not_in;
     "is one of" -> in; "contains any of these" -> contains_any;
     "is missing or null" -> is_missing; empty-list phrases -> empty groups;
   - "the number N" -> integer N (not a string);
   - decision word, reason phrase, freeze and stop phrases must match;
   - a leaf f.<family>_{N}m requires "{N} minutes" in the text.  An
     undefined window is NOT rejected and must never be snapped: it stays
     undefined and reads as missing, exactly as the text says.
"""

import re
from typing import Any

OPERATORS = {"eq", "neq", "gt", "gte", "lt", "lte", "in", "not_in", "contains_any", "is_missing"}
BOUNDARY_OPS = {"gte", "lte", "gt", "lt"}
DECISIONS = {"APPROVE", "HOLD", "DECLINE"}
REASONS = {
    "ACCOUNT_TAKEOVER",
    "MULE_ACTIVITY",
    "SOCIAL_ENGINEERING_SCAM",
    "CARD_TESTING",
    "DORMANT_REACTIVATION",
    "NONE",
}

# Fact prefixes used by defined keywords (undefined names are still allowed
# by the validator: they stay undefined and read as missing).
FACT_PREFIXES = ("event.", "account.", "txn.", "counterparty.", "f.")
# Defined {N} windows per parameterized feature family, for reference.
# A window outside these sets is undefined -- allowed, never snapped.
FEATURE_WINDOWS = {
    "f.failed_logins_": {20, 30, 45, 60},
    "f.out_count_": {10, 15, 20, 25, 30},
    "f.out_sum_": {15, 30, 60, 90},
}


def validate_compiled_rule(rule: dict, text: str, rule_meta: dict) -> list[str]:
    errors: list[str] = []
    if not isinstance(rule, dict):
        return ["rule must be an object"]
    if not isinstance(text, str):
        text = "" if text is None else str(text)
    if not isinstance(rule_meta, dict):
        rule_meta = {}

    _validate_structure(rule, rule_meta, errors)
    if errors:
        return errors

    if _max_depth(rule["when"]) > 5:
        errors.append("condition nesting depth exceeds 5")

    _validate_conditions(rule["when"], errors)

    then = rule["then"]
    if then.get("decision") not in DECISIONS:
        errors.append(f"invalid decision: {then.get('decision')}")
    if then.get("reason") not in REASONS:
        errors.append(f"invalid reason: {then.get('reason')}")
    if not isinstance(then.get("freeze"), bool):
        errors.append("freeze must be boolean")
    elif then["freeze"] and then.get("decision") != "DECLINE":
        errors.append("freeze only allowed on DECLINE")
    if not isinstance(rule.get("stop"), bool):
        errors.append("stop must be boolean")

    _cross_check_text(rule, text, errors)
    return errors


# ---------------------------------------------------------------- structure

def _validate_structure(rule: dict, rule_meta: dict, errors: list[str]) -> None:
    required_keys = {"id", "when", "then", "stop"}
    if set(rule.keys()) != required_keys:
        errors.append(
            f"rule must have exactly keys {sorted(required_keys)}, got {sorted(rule.keys())}"
        )
        return
    if not isinstance(rule.get("id"), str) or not rule["id"]:
        errors.append("rule id must be a non-empty string")
    elif rule_meta.get("id") and rule["id"] != rule_meta["id"]:
        errors.append(f"rule id {rule['id']} does not match expected id {rule_meta['id']}")
    if not isinstance(rule.get("when"), dict):
        errors.append("when must be an object")
    then = rule.get("then")
    if not isinstance(then, dict) or set(then.keys()) != {"decision", "reason", "freeze"}:
        errors.append("then must have exactly keys decision, reason, freeze")


def _max_depth(node: Any, depth: int = 1) -> int:
    if not isinstance(node, dict):
        return depth
    if "all" in node and isinstance(node.get("all"), list):
        return max((_max_depth(c, depth + 1) for c in node["all"]), default=depth)
    if "any" in node and isinstance(node.get("any"), list):
        return max((_max_depth(c, depth + 1) for c in node["any"]), default=depth)
    if "not" in node:
        return _max_depth(node["not"], depth + 1)
    return depth


def _is_int(value: Any) -> bool:
    return type(value) is int  # booleans are not numbers


def _validate_conditions(node: Any, errors: list[str]) -> None:
    if not isinstance(node, dict):
        errors.append(f"condition node must be an object: {node!r}")
        return
    if "fact" in node:
        if set(node.keys()) != {"fact", "op", "value"}:
            errors.append(
                f"leaf condition must have exactly keys fact, op, value, got {sorted(node.keys())}"
            )
            return
        fact, op, value = node.get("fact"), node.get("op"), node.get("value")
        if not isinstance(fact, str) or not fact:
            errors.append("leaf fact must be non-empty string")
        # Note: an undefined fact name is allowed on purpose.  The desk may
        # mention names/windows the table does not define; they stay
        # undefined and read as missing (section 1.6 item 5).
        if op not in OPERATORS:
            errors.append(f"unknown operator: {op}")
        elif op == "is_missing":
            if value is not None:
                errors.append("is_missing must have null value")
        elif op in {"in", "not_in"}:
            if not isinstance(value, list):
                errors.append(f"{op} requires array value")
        elif op == "contains_any":
            if not isinstance(value, list) or not all(isinstance(v, str) for v in value):
                errors.append("contains_any requires array of strings")
        elif op in BOUNDARY_OPS:
            if not _is_int(value):
                errors.append(f"{op} requires integer value")
        elif op in {"eq", "neq"}:
            if value is not None and type(value) not in (str, int, bool):
                errors.append(f"{op} requires string, integer, boolean, or null value")
    elif "not" in node:
        if set(node.keys()) != {"not"}:
            errors.append(f"not condition must have exactly key not, got {sorted(node.keys())}")
            return
        _validate_conditions(node["not"], errors)
    elif "all" in node:
        if set(node.keys()) != {"all"}:
            errors.append(f"all condition must have exactly key all, got {sorted(node.keys())}")
            return
        if not isinstance(node["all"], list):
            errors.append("all requires array of conditions")
            return
        for child in node["all"]:
            _validate_conditions(child, errors)
    elif "any" in node:
        if set(node.keys()) != {"any"}:
            errors.append(f"any condition must have exactly key any, got {sorted(node.keys())}")
            return
        if not isinstance(node["any"], list):
            errors.append("any requires array of conditions")
            return
        for child in node["any"]:
            _validate_conditions(child, errors)
    else:
        errors.append(f"invalid condition node: {node}")


# ------------------------------------------------------------------ helpers

def _norm_apos(s: str) -> str:
    return s.replace("\u2019", "'").replace("\u2018", "'").replace("`", "'")


def _leaves(node: Any):
    """Yield (fact, op, value) for every leaf in a condition tree."""
    if not isinstance(node, dict):
        return
    if "fact" in node:
        yield node.get("fact"), node.get("op"), node.get("value")
        return
    if "not" in node:
        yield from _leaves(node["not"])
        return
    for key in ("all", "any"):
        children = node.get(key)
        if isinstance(children, list):
            for child in children:
                yield from _leaves(child)


def _walk_nodes(node: Any):
    if isinstance(node, dict):
        yield node
        for value in node.values():
            yield from _walk_nodes(value)
    elif isinstance(node, list):
        for item in node:
            yield from _walk_nodes(item)


def _int_values_in(node: Any) -> set:
    """All JSON integers (type is int, never bool) anywhere inside node."""
    out = set()
    if isinstance(node, dict):
        for value in node.values():
            out |= _int_values_in(value)
    elif isinstance(node, list):
        for item in node:
            out |= _int_values_in(item)
    elif _is_int(node):
        out.add(node)
    return out


def _leaf_string_values(rule: dict) -> list:
    strings = []
    for _fact, _op, value in _leaves(rule.get("when")):
        if isinstance(value, str):
            strings.append(value)
        elif isinstance(value, list):
            strings.extend(v for v in value if isinstance(v, str))
    return strings


def _digits_in_string(s: str) -> set:
    out = set()
    for m in re.finditer(r"-?\d+", s):
        token = m.group(0)
        # A '-' immediately after a digit is a range dash (18-25), not a sign.
        if token.startswith("-") and m.start() > 0 and s[m.start() - 1].isdigit():
            token = token[1:]
        try:
            out.add(int(token))
        except ValueError:
            pass
    return out


def _strip_quoted(text: str) -> str:
    return re.sub(r'"[^"]*"', " ", text)


def _extract_numbers_outside_quotes(text: str) -> set:
    outside = _strip_quoted(text)
    return _digits_in_string(outside)


# -------------------------------------------------------------- cross-checks

def _cross_check_text(rule: dict, text: str, errors: list[str]) -> None:
    # Phrase/convention checks run on the text outside quoted segments:
    # quoted open-text values are data, not outcome/grouping wording.
    lower = _strip_quoted(_norm_apos(text.lower()))
    leaves = list(_leaves(rule["when"]))

    # ---- numbers -------------------------------------------------------
    text_numbers = _extract_numbers_outside_quotes(text)

    rule_integers = _int_values_in(rule.get("when"))
    fact_numbers = set()
    for fact, _op, _value in leaves:
        if isinstance(fact, str):
            fact_numbers |= _digits_in_string(fact)
    string_numbers = set()
    for s in _leaf_string_values(rule):
        string_numbers |= _digits_in_string(s)

    rule_integer_pool = rule_integers | fact_numbers
    # Every text number must appear as an integer value, in a fact name, or
    # as digits inside a string value.
    pool_for_text = rule_integer_pool | string_numbers
    for n in sorted(text_numbers):
        if n not in pool_for_text:
            errors.append(f"number {n} from text not found in compiled rule")
    # Every integer in the compiled JSON (values incl. list elements, and
    # window digits in fact names) must appear in the text.
    for n in sorted(rule_integer_pool):
        if n not in text_numbers:
            errors.append(f"integer {n} in compiled rule not found in text")

    # ---- quoted strings -------------------------------------------------
    rule_strings = _leaf_string_values(rule)
    for qs in re.findall(r'"([^"]*)"', text):
        if qs not in rule_strings:
            errors.append(f'quoted string "{qs}" from text not found in compiled rule')

    # ---- boundaries ------------------------------------------------------
    _check_boundaries(rule, leaves, lower, errors)

    # ---- grouping / operator phrases -------------------------------------
    if "it is not the case that" in lower and not _has_not_node(rule["when"]):
        errors.append('text contains "it is not the case that" but no not node in condition')
    if "is none of" in lower and not _has_op(rule["when"], "not_in"):
        errors.append('text contains "is none of" but no not_in operator in condition')
    if "is one of" in lower and not _has_op(rule["when"], "in"):
        errors.append('text contains "is one of" but no in operator in condition')
    if "contains any of these" in lower and not _has_op(rule["when"], "contains_any"):
        errors.append(
            'text contains "contains any of these" but no contains_any operator in condition'
        )
    if "is missing or null" in lower and not _has_op(rule["when"], "is_missing"):
        errors.append('text contains "is missing or null" but no is_missing operator in condition')

    # Empty lists/groups are said with their truth value (section 1.7).
    if "empty list of values" in lower:
        if "one of" in lower and "never true" in lower and not _has_empty_list_leaf(leaves, "in"):
            errors.append('text describes an empty "one of" list but no in [] leaf in condition')
        if "none of" in lower and "always true" in lower and not _has_empty_list_leaf(leaves, "not_in"):
            errors.append('text describes an empty "none of" list but no not_in [] leaf in condition')
    if "empty list of conditions" in lower:
        if "all of" in lower and not _has_empty_group(rule["when"], "all"):
            errors.append('text describes an empty "all" group but no all [] node in condition')
        if "any of" in lower and not _has_empty_group(rule["when"], "any"):
            errors.append('text describes an empty "any" group but no any [] node in condition')

    # ---- "the number N" ----------------------------------------------------
    for m in re.finditer(r"the\s+number\s+(-?\d+)", lower):
        n = int(m.group(1))
        if n not in rule_integers:
            errors.append(f'text says "the number {n}" but rule has it as non-integer')

    # ---- outcome -----------------------------------------------------------
    decision_map = {"approve": "APPROVE", "hold": "HOLD", "decline": "DECLINE"}
    for word, expected in decision_map.items():
        if re.search(rf"\b{word}\b", lower) and rule["then"].get("decision") != expected:
            errors.append(f'text says "{word}" but decision is {rule["then"].get("decision")}')

    reason_map = {
        "account takeover": "ACCOUNT_TAKEOVER",
        "mule activity": "MULE_ACTIVITY",
        "social engineering scam": "SOCIAL_ENGINEERING_SCAM",
        "card testing": "CARD_TESTING",
        "dormant reactivation": "DORMANT_REACTIVATION",
        "no fraud reason": "NONE",
    }
    for phrase, expected in reason_map.items():
        if phrase in lower and rule["then"].get("reason") != expected:
            errors.append(f'text says "{phrase}" but reason is {rule["then"].get("reason")}')

    freeze_said = "freeze the account" in lower
    if freeze_said and not rule["then"].get("freeze"):
        errors.append('text says "freeze the account" but freeze is false')
    if not freeze_said and rule["then"].get("freeze"):
        errors.append('freeze is true but text does not say "freeze the account"')

    if "don't check any further rules" in lower or "do not check any further rules" in lower:
        if not rule.get("stop"):
            errors.append(
                "text says \"don't check any further rules\" but stop is false"
            )
    if "keep checking the rest" in lower and rule.get("stop"):
        errors.append('text says "keep checking the rest" but stop is true')

    # ---- feature windows ---------------------------------------------------
    outside_lower = _strip_quoted(lower)
    for fact, _op, _value in leaves:
        if not isinstance(fact, str):
            continue
        m = re.search(r"_(\d+)m(?:_|$)", fact)
        if m and (fact.startswith("f.") or fact.startswith("f_")):
            window = int(m.group(1))
            if f"{window} minutes" not in outside_lower and f"{window} minute" not in outside_lower:
                errors.append(
                    f'feature {fact} has window {window} but text does not mention "{window} minutes"'
                )
            # An undefined window stays undefined: it is not an error and
            # must never be snapped to a defined window.


def _check_boundaries(rule: dict, leaves: list, lower: str, errors: list[str]) -> None:
    outside = _strip_quoted(lower)
    unit = r"(?:\s+(?:taka|days?|times?|hours?))?(?:\s+minutes?\s+ago)?"
    patterns = [
        (rf"(-?\d+){unit}\s+or\s+more\b", "gte"),
        (rf"\bat\s+least\s+(-?\d+)\b", "gte"),
        (rf"(-?\d+){unit}\s+or\s+less\b", "lte"),
        (rf"\bno\s+more\s+than\s+(-?\d+)\b", "lte"),
        (rf"\bmore\s+than\s+(-?\d+)\b", "gt"),
        (rf"\bless\s+than\s+(-?\d+)\b", "lt"),
    ]
    occurrences: list[tuple[str, int]] = []
    claimed_spans: list[tuple[int, int]] = []
    for pattern, op in patterns:
        for m in re.finditer(pattern, outside):
            # "no more than X" must not also count as "more than X" (gt),
            # and vice versa for any overlapping boundary phrase.
            if any(m.start() < end and start < m.end() for start, end in claimed_spans):
                continue
            claimed_spans.append((m.start(), m.end()))
            occurrences.append((op, int(m.group(1))))

    leaf_boundaries: list[tuple[str, int]] = [
        (op, value)
        for _fact, op, value in leaves
        if op in BOUNDARY_OPS and _is_int(value)
    ]

    # Published-enum exception: age bands may be said as e.g. "aged 60 or
    # more" for the string "60+" (section 1.7).  That occurrence is matched
    # by an eq/in leaf on event.customer.age_band holding that string.
    def _age_band_matches(op: str, value: int) -> bool:
        if op != "gte":
            return False
        for fact, leaf_op, leaf_value in leaves:
            if fact != "event.customer.age_band" or leaf_op not in {"eq", "in", "not_in"}:
                continue
            values = leaf_value if isinstance(leaf_value, list) else [leaf_value]
            for v in values:
                if isinstance(v, str) and value in _digits_in_string(v):
                    return True
        return False

    # Every leaf boundary must have a corresponding phrase with same op+value.
    remaining_occurrences = list(occurrences)
    for op, value in leaf_boundaries:
        key = (op, value)
        if key in remaining_occurrences:
            remaining_occurrences.remove(key)
        else:
            errors.append(
                f"boundary op {op} with value {value} missing corresponding phrase in text"
            )
    # Every boundary phrase in the text must appear as a leaf op+value.
    remaining_leaves = list(leaf_boundaries)
    for op, value in occurrences:
        key = (op, value)
        if key in remaining_leaves:
            remaining_leaves.remove(key)
        elif _age_band_matches(op, value):
            continue
        else:
            errors.append(
                f'boundary phrase expects {op} {value} but no leaf with op+value {op} {value} in compiled rule'
            )


def _has_not_node(node: Any) -> bool:
    return any("not" in n for n in _walk_nodes(node) if isinstance(n, dict))


def _has_op(node: Any, target_op: str) -> bool:
    return any(
        n.get("op") == target_op for n in _walk_nodes(node) if isinstance(n, dict) and "fact" in n
    )


def _has_empty_list_leaf(leaves: list, target_op: str) -> bool:
    return any(op == target_op and isinstance(value, list) and len(value) == 0 for _f, op, value in leaves)


def _has_empty_group(node: Any, key: str) -> bool:
    return any(
        isinstance(n.get(key), list) and len(n[key]) == 0
        for n in _walk_nodes(node)
        if isinstance(n, dict)
    )
