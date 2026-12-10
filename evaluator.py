"""
Rule evaluation engine for the Night Watch fraud engine.

Implements leaf evaluation, condition evaluation, rule sorting,
result combination, and the main evaluate_ruleset entry point.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable

from facts import build_facts, collect_fact_names, get_event_fact
from features import MISSING, EvalContext, feature_specs


@dataclass
class EvalResult:
    """Result of evaluating a ruleset against an event."""
    decision: str
    reason_codes: list[str]
    matched_rules: list[str]
    facts: dict[str, Any]


def _type_aware_eq(a: Any, b: Any) -> bool:
    """Type-aware equality: values of different types are never equal."""
    if type(a) is not type(b):
        return False
    return a == b


def _is_int_not_bool(val: Any) -> bool:
    """Check if value is an int but not a bool (since bool is subclass of int in Python)."""
    return isinstance(val, int) and not isinstance(val, bool)


def eval_leaf(fact_value: Any, op: str, value: Any) -> bool:
    """
    Evaluate a leaf condition.

    STRICT JSON types: booleans are not numbers.
    Missing/null/type-mismatch -> False for every op except is_missing.
    neq and not_in are also False on missing (rule_language.txt §1.4 warning).
    """
    is_missing = fact_value is MISSING or fact_value is None

    if op == "is_missing":
        return is_missing

    # For all other ops, missing -> False
    if is_missing:
        return False

    if op == "eq":
        # same JSON type required
        if type(fact_value) is not type(value):
            return False
        # bools are not numbers but bool==bool is fine (same type)
        return fact_value == value

    if op == "neq":
        # same JSON type required; type mismatch -> False (per RL 1.4)
        if type(fact_value) is not type(value):
            return False
        return fact_value != value

    if op in ("gt", "gte", "lt", "lte"):
        # Both sides must be int (not bool)
        if not _is_int_not_bool(fact_value) or not _is_int_not_bool(value):
            return False
        if op == "gt":
            return fact_value > value
        if op == "gte":
            return fact_value >= value
        if op == "lt":
            return fact_value < value
        if op == "lte":
            return fact_value <= value
        return False

    if op in ("in", "not_in"):
        if not isinstance(value, list):
            return False
        # Empty array: in=False, not_in=True
        if not value:
            return op == "not_in"
        # Type-aware element comparison
        match = any(_type_aware_eq(fact_value, elem) for elem in value)
        return match if op == "in" else not match

    if op == "contains_any":
        # Only for string facts
        if not isinstance(fact_value, str):
            return False
        if not isinstance(value, list):
            return False
        if not value:
            return False
        import unicodedata
        fact_norm = unicodedata.normalize("NFC", fact_value).casefold()
        for elem in value:
            if not isinstance(elem, str):
                continue
            elem_norm = unicodedata.normalize("NFC", elem).casefold()
            # empty-string element matches any present string (RL §1.4)
            if elem_norm in fact_norm:
                return True
        return False

    return False


def eval_condition(cond: dict, resolve: Callable[[str], Any]) -> bool:
    """
    Recursively evaluate a condition tree.

    resolve(fact_name) -> fact_value (or MISSING/None).
    """
    if "fact" in cond:
        fact_val = resolve(cond["fact"])
        return eval_leaf(fact_val, cond["op"], cond["value"])

    if "all" in cond:
        # Empty all -> True
        return all(eval_condition(c, resolve) for c in cond["all"])

    if "any" in cond:
        # Empty any -> False
        return any(eval_condition(c, resolve) for c in cond["any"])

    if "not" in cond:
        return not eval_condition(cond["not"], resolve)

    return False


def sort_rules(rules: list[dict]) -> list[dict]:
    """
    Sort rules by (priority asc, id asc code point).
    """
    return sorted(rules, key=lambda r: (r["priority"], r["id"]))


def combine(matched: list[dict], default: dict) -> tuple[str, list[str]]:
    """
    Combine matched rules into final decision and reason codes.

    ISOLATED in this one function. Mode D default:
    - no match -> default
    - decision = max severity DECLINE > HOLD > APPROVE
    - reasons = matched reasons in evaluation order, de-duplicated, NONE dropped when more than one reason
    - else [default.reason]
    """
    if not matched:
        return default["decision"], [default["reason"]]

    # Severity order
    severity = {"DECLINE": 3, "HOLD": 2, "APPROVE": 1}

    # Max severity decision
    max_sev = max(severity.get(r["then"]["decision"], 0) for r in matched)
    decision = next(k for k, v in severity.items() if v == max_sev)

    # Reasons in evaluation order, de-duplicated
    reasons = []
    seen = set()
    for r in matched:
        reason = r["then"]["reason"]
        if reason not in seen:
            reasons.append(reason)
            seen.add(reason)

    # Drop NONE when more than one reason
    if len(reasons) > 1:
        reasons = [r for r in reasons if r != "NONE"]

    # If all reasons were NONE and dropped, fall back to default.reason?
    # Spec says: "NONE dropped when more than one reason, else [default.reason]"
    # If after dropping NONE we have empty list, what then?
    # "else [default.reason]" suggests if only one reason and it's NONE, keep it?
    # Actually: "reasons = matched reasons in evaluation order, de-duplicated, NONE dropped when more than one reason, else [default.reason]"
    # I think: if after dedup we have multiple reasons, drop NONE. If we have 0 or 1 reason, keep as is?
    # But "else [default.reason]" suggests if no reasons (or only NONE?), use default.reason.
    # Let's interpret: if len(reasons) == 0 after dropping, use [default.reason].
    if not reasons:
        reasons = [default["reason"]]

    return decision, reasons


def evaluate_ruleset(ruleset: dict, event: dict, ctx: EvalContext) -> EvalResult:
    """
    Evaluate a ruleset against an event.

    - Skip disabled rules
    - Evaluate sorted rules
    - Record matched rule ids in evaluation order
    - Honour stop flag
    - Build facts from ALL enabled rules (not just evaluated ones)
    """
    # Collect fact names from ALL enabled rules
    enabled_rules = [r for r in ruleset.get("rules", []) if r.get("enabled", True)]
    fact_names = collect_fact_names({"rules": enabled_rules})

    # Build facts (excludes event.* names)
    facts = build_facts(event, fact_names, ctx)

    # Resolver for event.* and computed facts
    def resolve(fact_name: str) -> Any:
        if fact_name.startswith("event."):
            path = fact_name[len("event."):]
            return get_event_fact(event, path)
        return facts.get(fact_name, MISSING)

    # Sort and evaluate
    sorted_rules = sort_rules(enabled_rules)
    matched = []
    matched_ids = []

    for rule in sorted_rules:
        if eval_condition(rule["when"], resolve):
            matched.append(rule)
            matched_ids.append(rule["id"])
            if rule.get("stop", False):
                break

    decision, reason_codes = combine(matched, ruleset["default"])

    return EvalResult(
        decision=decision,
        reason_codes=reason_codes,
        matched_rules=matched_ids,
        facts=facts,
    )