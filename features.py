"""
Feature computation for the Night Watch fraud engine.

Implements the 49 concrete features defined in rule_language.txt §2 (Keyword Table)
and the semantics from §1.6 (Features).
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from typing import Any
from zoneinfo import ZoneInfo

DHAKA_TZ = ZoneInfo("Asia/Dhaka")


class _Missing:
    """Singleton representing a missing feature/fact value."""
    def __repr__(self) -> str:
        return "MISSING"


MISSING = _Missing()


@dataclass
class EvalContext:
    """
    Evaluation context for feature computation.

    Attributes:
        history: List of processed events in seq order, NOT including the current event.
        available_balance: Available balance before this event (int or None).
        beneficiary_adds: List of {"customer_id", "beneficiary_account_id", "ts"} for beneficiary additions.
        confirmed_fraud: Set of payee account_ids with confirmed fraud (FRAUD verdict).
    """
    history: list[dict]
    available_balance: int | None
    beneficiary_adds: list[dict]
    confirmed_fraud: set[str]


@dataclass(frozen=True)
class FeatureSpec:
    """
    Specification for a computed feature.

    Attributes:
        name: Feature keyword (e.g., "f.failed_logins_20m").
        event_types: Tuple of event type keywords that qualify.
        measure: One of "count", "sum", "max", "distinct", "latest", "mins_since".
        value_path: Dotted path to the value for sum/max/latest (e.g., "event.amount").
        filter_kind: Filter type (None, "gte", "lte", "eq_false", "eq_true", "first_seen_missing").
        filter_value: Value for the filter (int for gte/lte, bool for eq_true/eq_false).
        key_path: Dotted path to the key that must match current event (e.g., "event.account_id").
        window_min: Window in minutes (None for unbounded/mins_since features).
        include_current: Whether to include current event if it qualifies.
        empty: Value when no candidates (0 or MISSING).
    """
    name: str
    event_types: tuple[str, ...]
    measure: str
    value_path: str | None
    filter_kind: str | None
    filter_value: Any
    key_path: str
    window_min: int | None
    include_current: bool
    empty: int | _Missing


def _parse_ts(ts: str) -> datetime:
    """Parse ISO timestamp string to datetime (timezone-aware)."""
    return datetime.fromisoformat(ts)


def _get_nested(obj: dict, path: str) -> Any:
    """Get nested value by dotted path. Returns MISSING if any part absent or null.

    Accepts paths with or without a leading "event." prefix (the keyword table
    uses "event.amount" style; the event dict stores fields at top level).
    """
    if not path:
        return MISSING
    # Normalize: strip leading "event." prefix since event fields are at top level.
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


def _type_aware_eq(a: Any, b: Any) -> bool:
    """Type-aware equality: values of different types are never equal."""
    if type(a) is not type(b):
        return False
    return a == b


def _passes_filter(event: dict, filter_kind: str | None, filter_value: Any) -> bool:
    """Check if an event passes the feature's filter."""
    if filter_kind is None:
        return True
    if filter_kind == "gte":
        val = _get_nested(event, "event.amount")
        if val is MISSING or not isinstance(val, int):
            return False
        return val >= filter_value
    if filter_kind == "lte":
        val = _get_nested(event, "event.amount")
        if val is MISSING or not isinstance(val, int):
            return False
        return val <= filter_value
    if filter_kind == "eq_false":
        val = _get_nested(event, "event.success")
        if val is MISSING:
            return False
        return val is False
    if filter_kind == "eq_true":
        val = _get_nested(event, "event.success")
        if val is MISSING:
            return False
        return val is True
    if filter_kind == "first_seen_missing":
        val = _get_nested(event, "event.counterparty.first_seen")
        return val is MISSING
    return False


def _get_key_value(event: dict, key_path: str) -> Any:
    """Get the key value from an event for grouping."""
    return _get_nested(event, key_path)


def _get_value(event: dict, value_path: str) -> Any:
    """Get the measured value from an event."""
    return _get_nested(event, value_path)


def _event_in_window(event_ts: datetime, current_ts: datetime, window_min: int | None) -> bool:
    """Check if event timestamp falls within [current - window_min*60, current]."""
    if window_min is None:
        return True  # Unbounded (for mins_since features)
    delta = (current_ts - event_ts).total_seconds()
    return 0 <= delta <= window_min * 60


def _candidates_for_feature(
    spec: FeatureSpec,
    current_event: dict,
    ctx: EvalContext,
) -> list[dict]:
    """
    Collect candidate history events for a feature.

    Returns events from history that:
    - Match event_types
    - Fall within the time window (if any)
    - Pass the filter
    - Have the same key value as current event (type-aware)
    """
    current_ts = _parse_ts(current_event["ts"])
    current_key = _get_key_value(current_event, spec.key_path)

    if current_key is MISSING:
        return []  # Key absent on current event -> feature is MISSING (handled by caller)

    candidates = []
    for hist_event in ctx.history:
        if hist_event.get("type") not in spec.event_types:
            continue
        if not _event_in_window(_parse_ts(hist_event["ts"]), current_ts, spec.window_min):
            continue
        if not _passes_filter(hist_event, spec.filter_kind, spec.filter_value):
            continue
        hist_key = _get_key_value(hist_event, spec.key_path)
        if hist_key is MISSING:
            continue
        if not _type_aware_eq(hist_key, current_key):
            continue
        candidates.append(hist_event)

    # Current event inclusion
    if spec.include_current and current_event.get("type") in spec.event_types:
        if _passes_filter(current_event, spec.filter_kind, spec.filter_value):
            # Key exists (checked above)
            candidates.append(current_event)

    return candidates


def _compute_measure(candidates: list[dict], spec: FeatureSpec) -> Any:
    """Compute the feature measure from candidates."""
    if not candidates:
        return spec.empty

    if spec.measure == "count":
        return len(candidates)

    if spec.measure == "sum":
        total = 0
        for ev in candidates:
            val = _get_value(ev, spec.value_path)
            if val is not MISSING and isinstance(val, int):
                total += val
        return total

    if spec.measure == "max":
        max_val = None
        for ev in candidates:
            val = _get_value(ev, spec.value_path)
            if val is not MISSING and isinstance(val, int):
                if max_val is None or val > max_val:
                    max_val = val
        return max_val if max_val is not None else MISSING

    if spec.measure == "distinct":
        seen = set()
        for ev in candidates:
            val = _get_key_value(ev, spec.value_path)  # value_path holds the distinct key path
            if val is not MISSING:
                # Use (type, value) tuple for type-aware distinctness
                seen.add((type(val), val))
        return len(seen)

    if spec.measure == "latest":
        # Latest *earlier* candidate (excluding current if it was added)
        # Candidates are in seq order (history order), so last is latest
        # But we need the latest *earlier* event, so if current was included, use second-to-last
        # Actually, the spec says "latest earlier candidate" - so we should exclude current
        # even if it was added to candidates. Let's filter.
        earlier = [c for c in candidates if c.get("seq", -1) < candidates[-1].get("seq", -1) or c is not candidates[-1]]
        # Simpler: candidates from history are already in order, current is appended last if included
        # So latest earlier = last of history candidates
        history_candidates = [c for c in candidates if c.get("seq", -1) < float('inf')]  # all but we need to identify current
        # Actually, current_event doesn't have seq in the same way. Let's check: current_event has "seq"
        # History events have "seq". Current event is passed separately.
        # In _candidates_for_feature, we append current_event (the dict passed in).
        # So we can identify it by object identity or by checking if it's the current_event.
        # But we don't have that reference here. Let's think...
        # The spec says: "latest -> value_path of the latest earlier candidate (MISSING if none or that event lacks the value - no fallback)"
        # "Earlier" means strictly before current event in time/seq.
        # So we should only consider history events, never current.
        # But candidates may include current. Let's filter by checking if candidate is from history.
        # Actually, history events all have been processed. Current event is the one being evaluated.
        # The candidates list passed here includes history events + possibly current.
        # We need the latest from history only.
        latest_ev = None
        for ev in candidates:
            # History events have been in ctx.history, current is the one being evaluated
            # We can't easily distinguish. But the spec for "latest" features says "latest earlier candidate"
            # So we should only look at history events.
            pass
        # Let's reconsider: the candidates_for_feature function returns history + maybe current.
        # For "latest" measure, we want the latest *earlier* (i.e., from history).
        # So we should compute this differently: collect history candidates separately.
        # But for now, let's assume the caller handles this by not including current for latest features.
        # Looking at the feature table: f.last_memo, f.last_out_memo, f.last_reset_method, f.new_device
        # These have include_current = False (they say "latest earlier event").
        # So for latest measure, include_current is always False. Good.
        # So candidates are all from history, in seq order. Last one is latest.
        latest_ev = candidates[-1]
        val = _get_value(latest_ev, spec.value_path)
        return val if val is not MISSING else MISSING

    if spec.measure == "mins_since":
        # Latest earlier candidate from history
        latest_ev = candidates[-1]
        current_ts = _parse_ts(candidates[-1].get("ts"))  # WRONG - need current event ts
        # This is a problem: we need current event timestamp but only have candidates here.
        # Let's restructure: pass current_ts to _compute_measure for mins_since.
        pass

    return spec.empty


def _compute_mins_since(candidates: list[dict], current_ts: datetime) -> int | _Missing:
    """Compute minutes since latest candidate (floor)."""
    if not candidates:
        return MISSING
    latest_ev = candidates[-1]  # Candidates in seq order
    latest_ts = _parse_ts(latest_ev["ts"])
    delta_sec = (current_ts - latest_ts).total_seconds()
    if delta_sec < 0:
        return MISSING
    return int(delta_sec // 60)


def feature_specs() -> dict[str, FeatureSpec]:
    """Return all 49 concrete feature specifications."""
    specs = {}

    # Helper to add a spec
    def add(name: str, **kwargs):
        specs[name] = FeatureSpec(name=name, **kwargs)

    # f.agents_90m: distinct agent_id from MFS_CASHOUT, same account, 90min, include_current
    add("f.agents_90m",
        event_types=("MFS_CASHOUT",),
        measure="distinct",
        value_path="event.agent_id",
        filter_kind=None,
        filter_value=None,
        key_path="event.account_id",
        window_min=90,
        include_current=True,
        empty=0)

    # f.bills_20m: count BILL_PAY, same account, 20min, no current
    add("f.bills_20m",
        event_types=("BILL_PAY",),
        measure="count",
        value_path=None,
        filter_kind=None,
        filter_value=None,
        key_path="event.account_id",
        window_min=20,
        include_current=False,
        empty=0)

    # f.card_30m: count CARD_TXN, same card, 30min, no current
    add("f.card_30m",
        event_types=("CARD_TXN",),
        measure="count",
        value_path=None,
        filter_kind=None,
        filter_value=None,
        key_path="event.card_id",
        window_min=30,
        include_current=False,
        empty=0)

    # f.card_cnt_5m: count CARD_TXN, same card, 5min, no current
    add("f.card_cnt_5m",
        event_types=("CARD_TXN",),
        measure="count",
        value_path=None,
        filter_kind=None,
        filter_value=None,
        key_path="event.card_id",
        window_min=5,
        include_current=False,
        empty=0)

    # f.card_count_10m: count CARD_TXN, same card, 10min, no current
    add("f.card_count_10m",
        event_types=("CARD_TXN",),
        measure="count",
        value_path=None,
        filter_kind=None,
        filter_value=None,
        key_path="event.card_id",
        window_min=10,
        include_current=False,
        empty=0)

    # f.card_max_120m: max amount CARD_TXN, same card, 120min, include_current
    add("f.card_max_120m",
        event_types=("CARD_TXN",),
        measure="max",
        value_path="event.amount",
        filter_kind=None,
        filter_value=None,
        key_path="event.card_id",
        window_min=120,
        include_current=True,
        empty=MISSING)

    # f.card_max_30m: max amount CARD_TXN, same card, 30min, no current
    add("f.card_max_30m",
        event_types=("CARD_TXN",),
        measure="max",
        value_path="event.amount",
        filter_kind=None,
        filter_value=None,
        key_path="event.card_id",
        window_min=30,
        include_current=False,
        empty=MISSING)

    # f.card_txn_15m: count CARD_TXN, same card, 15min, no current
    add("f.card_txn_15m",
        event_types=("CARD_TXN",),
        measure="count",
        value_path=None,
        filter_kind=None,
        filter_value=None,
        key_path="event.card_id",
        window_min=15,
        include_current=False,
        empty=0)

    # f.cash_count_60m: count MFS_CASHOUT, same customer, 60min, no current
    add("f.cash_count_60m",
        event_types=("MFS_CASHOUT",),
        measure="count",
        value_path=None,
        filter_kind=None,
        filter_value=None,
        key_path="event.customer.id",
        window_min=60,
        include_current=False,
        empty=0)

    # f.cash_max_45m: max amount MFS_CASHOUT, same account, 45min, no current
    add("f.cash_max_45m",
        event_types=("MFS_CASHOUT",),
        measure="max",
        value_path="event.amount",
        filter_kind=None,
        filter_value=None,
        key_path="event.account_id",
        window_min=45,
        include_current=False,
        empty=MISSING)

    # f.cashouts_10m: count MFS_CASHOUT, same account, 10min, no current
    add("f.cashouts_10m",
        event_types=("MFS_CASHOUT",),
        measure="count",
        value_path=None,
        filter_kind=None,
        filter_value=None,
        key_path="event.account_id",
        window_min=10,
        include_current=False,
        empty=0)

    # f.cp_senders_30m: distinct account_id from TRANSFER, same counterparty.account_id, 30min, include_current
    add("f.cp_senders_30m",
        event_types=("TRANSFER",),
        measure="distinct",
        value_path="event.account_id",
        filter_kind=None,
        filter_value=None,
        key_path="event.counterparty.account_id",
        window_min=30,
        include_current=True,
        empty=0)

    # f.cust_amt_60m: sum amount TRANSFER/LOGIN, same customer, 60min, no current, skip no amount
    add("f.cust_amt_60m",
        event_types=("TRANSFER", "LOGIN"),
        measure="sum",
        value_path="event.amount",
        filter_kind=None,
        filter_value=None,
        key_path="event.customer.id",
        window_min=60,
        include_current=False,
        empty=0)

    # f.dev_big_60m: count TRANSFER/MFS_CASHOUT, same device, amount >= 10000, 60min, no current
    add("f.dev_big_60m",
        event_types=("TRANSFER", "MFS_CASHOUT"),
        measure="count",
        value_path=None,
        filter_kind="gte",
        filter_value=10000,
        key_path="event.device_id",
        window_min=60,
        include_current=False,
        empty=0)

    # f.dev_fail_30m: count LOGIN, same device, success=false, 30min, no current
    add("f.dev_fail_30m",
        event_types=("LOGIN",),
        measure="count",
        value_path=None,
        filter_kind="eq_false",
        filter_value=None,
        key_path="event.device_id",
        window_min=30,
        include_current=False,
        empty=0)

    # f.dev_people_60m: distinct customer.id from LOGIN/TRANSFER, same device, 60min, no current
    add("f.dev_people_60m",
        event_types=("LOGIN", "TRANSFER"),
        measure="distinct",
        value_path="event.customer.id",
        filter_kind=None,
        filter_value=None,
        key_path="event.device_id",
        window_min=60,
        include_current=False,
        empty=0)

    # f.devices_60m: distinct device_id from LOGIN, same customer, 60min, no current
    add("f.devices_60m",
        event_types=("LOGIN",),
        measure="distinct",
        value_path="event.device_id",
        filter_kind=None,
        filter_value=None,
        key_path="event.customer.id",
        window_min=60,
        include_current=False,
        empty=0)

    # f.failed_25m: count LOGIN, same customer, success=false, 25min, no current
    add("f.failed_25m",
        event_types=("LOGIN",),
        measure="count",
        value_path=None,
        filter_kind="eq_false",
        filter_value=None,
        key_path="event.customer.id",
        window_min=25,
        include_current=False,
        empty=0)

    # f.failed_logins_{N}m for N=20,30,45,60
    for n in (20, 30, 45, 60):
        add(f"f.failed_logins_{n}m",
            event_types=("LOGIN",),
            measure="count",
            value_path=None,
            filter_kind="eq_false",
            filter_value=None,
            key_path="event.customer.id",
            window_min=n,
            include_current=False,
            empty=0)

    # f.last_memo: latest memo from TRANSFER, same account, unbounded, no current
    add("f.last_memo",
        event_types=("TRANSFER",),
        measure="latest",
        value_path="event.memo",
        filter_kind=None,
        filter_value=None,
        key_path="event.account_id",
        window_min=None,
        include_current=False,
        empty=MISSING)

    # f.last_out_memo: latest memo from TRANSFER/MFS_CASHOUT, same account, unbounded, no current
    add("f.last_out_memo",
        event_types=("TRANSFER", "MFS_CASHOUT"),
        measure="latest",
        value_path="event.memo",
        filter_kind=None,
        filter_value=None,
        key_path="event.account_id",
        window_min=None,
        include_current=False,
        empty=MISSING)

    # f.last_reset_method: latest method from PASSWORD_RESET, same customer, unbounded, no current
    add("f.last_reset_method",
        event_types=("PASSWORD_RESET",),
        measure="latest",
        value_path="event.method",
        filter_kind=None,
        filter_value=None,
        key_path="event.customer.id",
        window_min=None,
        include_current=False,
        empty=MISSING)

    # f.mins_since_device_change: mins since latest DEVICE_CHANGE, same customer, unbounded, no current
    add("f.mins_since_device_change",
        event_types=("DEVICE_CHANGE",),
        measure="mins_since",
        value_path=None,
        filter_kind=None,
        filter_value=None,
        key_path="event.customer.id",
        window_min=None,
        include_current=False,
        empty=MISSING)

    # f.mins_since_fail: mins since latest failed LOGIN, same customer, unbounded, no current
    add("f.mins_since_fail",
        event_types=("LOGIN",),
        measure="mins_since",
        value_path=None,
        filter_kind="eq_false",
        filter_value=None,
        key_path="event.customer.id",
        window_min=None,
        include_current=False,
        empty=MISSING)

    # f.mins_since_login: mins since latest successful LOGIN, same customer, unbounded, no current
    add("f.mins_since_login",
        event_types=("LOGIN",),
        measure="mins_since",
        value_path=None,
        filter_kind="eq_true",
        filter_value=None,
        key_path="event.customer.id",
        window_min=None,
        include_current=False,
        empty=MISSING)

    # f.mins_since_out: mins since latest TRANSFER/MFS_CASHOUT/CARD_TXN/BILL_PAY, same account, unbounded
    add("f.mins_since_out",
        event_types=("TRANSFER", "MFS_CASHOUT", "CARD_TXN", "BILL_PAY"),
        measure="mins_since",
        value_path=None,
        filter_kind=None,
        filter_value=None,
        key_path="event.account_id",
        window_min=None,
        include_current=False,
        empty=MISSING)

    # f.mins_since_reset: mins since latest PASSWORD_RESET, same customer, unbounded
    add("f.mins_since_reset",
        event_types=("PASSWORD_RESET",),
        measure="mins_since",
        value_path=None,
        filter_kind=None,
        filter_value=None,
        key_path="event.customer.id",
        window_min=None,
        include_current=False,
        empty=MISSING)

    # f.mins_since_sim_swap: mins since latest SIM_SWAP, same customer, unbounded
    add("f.mins_since_sim_swap",
        event_types=("SIM_SWAP",),
        measure="mins_since",
        value_path=None,
        filter_kind=None,
        filter_value=None,
        key_path="event.customer.id",
        window_min=None,
        include_current=False,
        empty=MISSING)

    # f.new_device: latest new_device_id from DEVICE_CHANGE, same customer, unbounded
    add("f.new_device",
        event_types=("DEVICE_CHANGE",),
        measure="latest",
        value_path="event.new_device_id",
        filter_kind=None,
        filter_value=None,
        key_path="event.customer.id",
        window_min=None,
        include_current=False,
        empty=MISSING)

    # f.out_cnt_60m: count TRANSFER/MFS_CASHOUT/CARD_TXN/BILL_PAY, same account, 60min, no current
    add("f.out_cnt_60m",
        event_types=("TRANSFER", "MFS_CASHOUT", "CARD_TXN", "BILL_PAY"),
        measure="count",
        value_path=None,
        filter_kind=None,
        filter_value=None,
        key_path="event.account_id",
        window_min=60,
        include_current=False,
        empty=0)

    # f.out_count_{N}m for N=10,15,20,25,30
    for n in (10, 15, 20, 25, 30):
        add(f"f.out_count_{n}m",
            event_types=("TRANSFER", "MFS_CASHOUT", "CARD_TXN", "BILL_PAY"),
            measure="count",
            value_path=None,
            filter_kind=None,
            filter_value=None,
            key_path="event.account_id",
            window_min=n,
            include_current=False,
            empty=0)

    # f.out_new_sum_90m: sum amount TRANSFER, same account, first_seen missing/null, 90min, no current
    add("f.out_new_sum_90m",
        event_types=("TRANSFER",),
        measure="sum",
        value_path="event.amount",
        filter_kind="first_seen_missing",
        filter_value=None,
        key_path="event.account_id",
        window_min=90,
        include_current=False,
        empty=0)

    # f.out_sum_30m_inc: sum amount TRANSFER/MFS_CASHOUT/CARD_TXN/BILL_PAY, same account, 30min, include_current
    add("f.out_sum_30m_inc",
        event_types=("TRANSFER", "MFS_CASHOUT", "CARD_TXN", "BILL_PAY"),
        measure="sum",
        value_path="event.amount",
        filter_kind=None,
        filter_value=None,
        key_path="event.account_id",
        window_min=30,
        include_current=True,
        empty=0)

    # f.out_sum_{N}m for N=15,30,60,90 (no current)
    for n in (15, 30, 60, 90):
        add(f"f.out_sum_{n}m",
            event_types=("TRANSFER", "MFS_CASHOUT", "CARD_TXN", "BILL_PAY"),
            measure="sum",
            value_path="event.amount",
            filter_kind=None,
            filter_value=None,
            key_path="event.account_id",
            window_min=n,
            include_current=False,
            empty=0)

    # f.payers_60m: distinct account_id from TRANSFER, same counterparty.account_id, 60min, no current
    add("f.payers_60m",
        event_types=("TRANSFER",),
        measure="distinct",
        value_path="event.account_id",
        filter_kind=None,
        filter_value=None,
        key_path="event.counterparty.account_id",
        window_min=60,
        include_current=False,
        empty=0)

    # f.senders_15m: distinct account_id from TRANSFER, same counterparty.account_id, 15min, include_current
    add("f.senders_15m",
        event_types=("TRANSFER",),
        measure="distinct",
        value_path="event.account_id",
        filter_kind=None,
        filter_value=None,
        key_path="event.counterparty.account_id",
        window_min=15,
        include_current=True,
        empty=0)

    # f.senders_to_cp_60m: distinct account_id from TRANSFER, same counterparty.account_id, 60min, include_current
    add("f.senders_to_cp_60m",
        event_types=("TRANSFER",),
        measure="distinct",
        value_path="event.account_id",
        filter_kind=None,
        filter_value=None,
        key_path="event.counterparty.account_id",
        window_min=60,
        include_current=True,
        empty=0)

    # f.small_card_10m: count CARD_TXN, same card, amount <= 100, 10min, no current
    add("f.small_card_10m",
        event_types=("CARD_TXN",),
        measure="count",
        value_path=None,
        filter_kind="lte",
        filter_value=100,
        key_path="event.card_id",
        window_min=10,
        include_current=False,
        empty=0)

    # f.tr_max_60m: max amount TRANSFER, same account, 60min, no current
    add("f.tr_max_60m",
        event_types=("TRANSFER",),
        measure="max",
        value_path="event.amount",
        filter_kind=None,
        filter_value=None,
        key_path="event.account_id",
        window_min=60,
        include_current=False,
        empty=MISSING)

    return specs


_FEATURE_SPECS = feature_specs()


def compute_feature(name: str, event: dict, ctx: EvalContext) -> Any:
    """
    Compute a feature value for the current event.

    Returns the feature value or MISSING if:
    - Feature name not defined (no FeatureSpec)
    - Current event has no value at the feature's key_path
    """
    spec = _FEATURE_SPECS.get(name)
    if spec is None:
        return MISSING

    current_key = _get_key_value(event, spec.key_path)
    if current_key is MISSING:
        return MISSING

    # Collect candidates
    current_ts = _parse_ts(event["ts"])
    candidates = []

    for hist_event in ctx.history:
        if hist_event.get("type") not in spec.event_types:
            continue
        if not _event_in_window(_parse_ts(hist_event["ts"]), current_ts, spec.window_min):
            continue
        if not _passes_filter(hist_event, spec.filter_kind, spec.filter_value):
            continue
        hist_key = _get_key_value(hist_event, spec.key_path)
        if hist_key is MISSING:
            continue
        if not _type_aware_eq(hist_key, current_key):
            continue
        candidates.append(hist_event)

    # Current event inclusion
    if spec.include_current and event.get("type") in spec.event_types:
        if _passes_filter(event, spec.filter_kind, spec.filter_value):
            candidates.append(event)

    # Compute measure
    if spec.measure == "count":
        return len(candidates) if candidates else spec.empty

    if spec.measure == "sum":
        total = 0
        for ev in candidates:
            val = _get_value(ev, spec.value_path)
            if val is not MISSING and isinstance(val, int):
                total += val
        return total if candidates else spec.empty

    if spec.measure == "max":
        max_val = None
        for ev in candidates:
            val = _get_value(ev, spec.value_path)
            if val is not MISSING and isinstance(val, int):
                if max_val is None or val > max_val:
                    max_val = val
        return max_val if max_val is not None else spec.empty

    if spec.measure == "distinct":
        seen = set()
        for ev in candidates:
            val = _get_key_value(ev, spec.value_path)  # value_path holds the distinct key path
            if val is not MISSING:
                seen.add((type(val), val))
        return len(seen) if candidates else spec.empty

    if spec.measure == "latest":
        if not candidates:
            return spec.empty
        # Latest earlier candidate (from history only, since include_current=False for all latest features)
        latest_ev = candidates[-1]
        val = _get_value(latest_ev, spec.value_path)
        return val if val is not MISSING else spec.empty

    if spec.measure == "mins_since":
        if not candidates:
            return spec.empty
        latest_ev = candidates[-1]
        latest_ts = _parse_ts(latest_ev["ts"])
        delta_sec = (current_ts - latest_ts).total_seconds()
        if delta_sec < 0:
            return spec.empty
        return int(delta_sec // 60)

    return spec.empty