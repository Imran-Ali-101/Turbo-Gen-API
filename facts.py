"""
Fact retrieval and built-in fact computation for the Night Watch fraud engine.

Implements event field access, 8 built-in facts (rule_language.txt §1.5),
fact name collection from rulesets, and fact assembly.
"""

from __future__ import annotations

from datetime import datetime
from typing import Any
from zoneinfo import ZoneInfo

from features import MISSING, EvalContext, compute_feature, feature_specs

DHAKA_TZ = ZoneInfo("Asia/Dhaka")


def _get_nested(obj: dict, path: str) -> Any:
    """Get nested value by dotted path. Returns MISSING if any part absent or null.

    Accepts paths with or without a leading "event." prefix.
    """
    if not path:
        return MISSING
    if path.startswith("event."):
        path = path[len("event."):]
    cur: Any = obj
    for part in path.split("."):
        if not isinstance(cur, dict):
            return MISSING
        if part not in cur:
            return MISSING
        cur = cur[part]
        if cur is None:
            return MISSING
    return cur


def get_event_fact(event: dict, path: str) -> Any:
    """
    Get a fact from the current event by dotted path.

    Returns the value or MISSING if path absent or value is null.
    Empty string "" is present (not missing).
    """
    return _get_nested(event, path)


def _parse_ts(ts: str) -> datetime:
    """Parse ISO timestamp string to datetime (timezone-aware)."""
    return datetime.fromisoformat(ts)


def _dhaka_date(ts: str) -> datetime:
    """Get date in Dhaka timezone from timestamp."""
    dt = _parse_ts(ts)
    return dt.astimezone(DHAKA_TZ)


def compute_builtin(name: str, event: dict, ctx: EvalContext) -> Any:
    """
    Compute a built-in fact value.

    Returns the value or MISSING if not applicable to this event type
    or required fields are missing.

    Built-ins (rule_language.txt §1.5, Keyword Table):
    - account.balance
    - txn.hour
    - txn.geo_is_home
    - txn.amount_pct_of_monthly_avg
    - counterparty.is_new
    - counterparty.first_seen_days
    - counterparty.confirmed_fraud
    - counterparty.mins_since_beneficiary_add
    """
    event_type = event.get("type")

    # Money-out events: TRANSFER, MFS_CASHOUT, CARD_TXN, BILL_PAY
    money_out_types = {"TRANSFER", "MFS_CASHOUT", "CARD_TXN", "BILL_PAY"}

    if name == "account.balance":
        if event_type not in money_out_types:
            return MISSING
        if ctx.available_balance is None:
            return MISSING
        return ctx.available_balance

    if name == "txn.hour":
        if event_type not in money_out_types:
            return MISSING
        dt = _parse_ts(event["ts"]).astimezone(DHAKA_TZ)
        return dt.hour

    if name == "txn.geo_is_home":
        if event_type not in money_out_types:
            return MISSING
        # Only events that carry a geo: TRANSFER, MFS_CASHOUT, LOGIN
        # But built-in says "Money-out events that carry a geo; missing on the others"
        # TRANSFER and MFS_CASHOUT have geo. CARD_TXN and BILL_PAY do not.
        if event_type not in {"TRANSFER", "MFS_CASHOUT"}:
            return MISSING
        geo = _get_nested(event, "event.geo")
        home_geo = _get_nested(event, "event.customer.home_geo")
        if geo is MISSING or home_geo is MISSING:
            return MISSING
        return geo == home_geo

    if name == "txn.amount_pct_of_monthly_avg":
        if event_type not in money_out_types:
            return MISSING
        amount = _get_nested(event, "event.amount")
        avg_monthly = _get_nested(event, "event.customer.avg_monthly_out")
        if amount is MISSING or avg_monthly is MISSING:
            return MISSING
        if not isinstance(amount, int) or not isinstance(avg_monthly, int):
            return MISSING
        denom = max(1, avg_monthly)
        return (amount * 100) // denom

    if name == "counterparty.is_new":
        if event_type != "TRANSFER":
            return MISSING
        first_seen = _get_nested(event, "event.counterparty.first_seen")
        # Missing if first_seen is null or absent
        if first_seen is MISSING or first_seen is None:
            return True
        return False

    if name == "counterparty.first_seen_days":
        if event_type != "TRANSFER":
            return MISSING
        first_seen = _get_nested(event, "event.counterparty.first_seen")
        if first_seen is MISSING or first_seen is None:
            return MISSING
        # first_seen is a date string (YYYY-MM-DD). Count calendar days in Dhaka.
        try:
            first_date = datetime.fromisoformat(first_seen).date()
        except Exception:
            return MISSING
        event_date = _dhaka_date(event["ts"]).date()
        delta = (event_date - first_date).days
        return delta

    if name == "counterparty.confirmed_fraud":
        if event_type != "TRANSFER":
            return MISSING
        cp_account = _get_nested(event, "event.counterparty.account_id")
        if cp_account is MISSING:
            return MISSING
        return cp_account in ctx.confirmed_fraud

    if name == "counterparty.mins_since_beneficiary_add":
        if event_type != "TRANSFER":
            return MISSING
        cp_account = _get_nested(event, "event.counterparty.account_id")
        customer_id = _get_nested(event, "event.customer.id")
        if cp_account is MISSING or customer_id is MISSING:
            return MISSING
        # Find latest beneficiary add for this customer + payee
        current_ts = _parse_ts(event["ts"])
        latest_add_ts = None
        for add in ctx.beneficiary_adds:
            if add.get("customer_id") == customer_id and add.get("beneficiary_account_id") == cp_account:
                add_ts = _parse_ts(add["ts"])
                if latest_add_ts is None or add_ts > latest_add_ts:
                    latest_add_ts = add_ts
        if latest_add_ts is None:
            return MISSING
        delta_sec = (current_ts - latest_add_ts).total_seconds()
        if delta_sec < 0:
            return MISSING
        return int(delta_sec // 60)

    return MISSING


def collect_fact_names(ruleset: dict) -> set[str]:
    """
    Collect all leaf fact names from ENABLED rules in a ruleset.

    Walks all branches of conditions (all/any/not), ignores 'then' parts.
    Returns a set of fact keywords (e.g., "event.amount", "f.failed_logins_20m",
    "counterparty.is_new").
    """
    names: set[str] = set()

    def walk(cond: dict):
        if "fact" in cond:
            names.add(cond["fact"])
            return
        if "all" in cond:
            for c in cond["all"]:
                walk(c)
            return
        if "any" in cond:
            for c in cond["any"]:
                walk(c)
            return
        if "not" in cond:
            walk(cond["not"])
            return

    for rule in ruleset.get("rules", []):
        if rule.get("enabled", True):
            walk(rule["when"])

    return names


def build_facts(event: dict, names: set[str], ctx: EvalContext) -> dict[str, Any]:
    """
    Build a fact dictionary for the given fact names.

    For each name:
    - Skip "event.*" names (handled directly by evaluator via get_event_fact)
    - If name in feature_specs(), compute via compute_feature
    - Else compute via compute_builtin
    - MISSING -> None in output dict

    Returns dict mapping fact name -> value (with MISSING converted to None).
    """
    facts = {}
    feature_names = set(feature_specs().keys())

    for name in names:
        if name.startswith("event."):
            # Event fields are resolved at evaluation time, not precomputed
            continue
        if name in feature_names:
            val = compute_feature(name, event, ctx)
        else:
            val = compute_builtin(name, event, ctx)
        facts[name] = None if val is MISSING else val

    return facts