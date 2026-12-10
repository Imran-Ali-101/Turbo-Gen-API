"""Stateless request validation (Problem Statement sections 7 and 8.4).

This module answers, for one decoded JSON event and nothing else,
whether the event may enter the night's pipeline at all.  It knows
nothing about sessions, balances or ordering -- those stateful checks
(``UNKNOWN_SESSION``, ``PAYLOAD_MISMATCH``, ``STALE_SEQ`` in section
8.4) belong to the session/ordering layer.  The one account check that
is stateless given the night's account list lives in
:func:`validate_accounts`.

Error model (section 8.4): every failure is ``(status, code)`` --
``(400, "MISSING_FIELD")`` when a required field is absent or null,
``(400, "INVALID_FIELD")`` when a field has the wrong type or an
impossible value, ``(400, "UNKNOWN_TYPE")`` when ``type`` is a string
but not one of the event types, and ``(400, "UNKNOWN_ACCOUNT")`` from
:func:`validate_accounts`.  A body that is not a JSON object at all is
``(400, "MALFORMED_JSON")``.

Check order in :func:`validate_event` (each invalid test event has
exactly one problem, section 8.4, but a fixed order keeps the answer
deterministic regardless):

1. envelope required fields (section 7.2),
2. envelope types/values,
3. ``type`` membership (``UNKNOWN_TYPE``),
4. type-specific required fields (section 7.3, plus the nested blocks
   of sections 7.5-7.7),
5. type-specific types/values.

``memo`` is the one optional field: it may be absent or null
(section 7.3).  ``counterparty.first_seen`` is the one nullable
required *key*: the key must be present, its value is a
``YYYY-MM-DD`` date or null (section 7.6).  The ruleset object is
never deep-validated -- rulesets from the grader are always
well-formed (Rule Language section 1.1); it is only required to be a
dict.  Fields not listed in the Problem Statement may appear on any
event and are ignored (section 7.2), so only the fields belonging to
the event's own type are validated.
"""

from __future__ import annotations

import re
from datetime import date, datetime
from typing import Any

__all__ = [
    "Error",
    "EVENT_TYPES",
    "MONEY_IN_TYPES",
    "MONEY_OUT_TYPES",
    "validate_event",
    "validate_accounts",
    "is_money_in",
    "is_money_out",
    "is_money_event",
]

#: An error answer: HTTP status plus the section 8.4 error code.
Error = tuple[int, str]

# ---------------------------------------------------------------------------
# Event-type and enum inventories (PS sections 7.3, 7.4, 7.5 and 10.1)
# ---------------------------------------------------------------------------

#: Every event type of section 7.3.
EVENT_TYPES: frozenset[str] = frozenset(
    {
        "ANALYST_VERDICT",
        "BENEFICIARY_ADD",
        "BILL_PAY",
        "CARD_TXN",
        "DEVICE_CHANGE",
        "LOGIN",
        "MFS_CASHOUT",
        "PASSWORD_RESET",
        "REMITTANCE_IN",
        "RULES_UPDATE",
        "SALARY_CREDIT",
        "SESSION_END",
        "SESSION_START",
        "SIM_SWAP",
        "TRANSFER",
    }
)

#: Money-in types: only these credit an account (PS section 10.1).
MONEY_IN_TYPES: frozenset[str] = frozenset({"SALARY_CREDIT", "REMITTANCE_IN"})

#: Money-out types: every other type that carries ``amount`` (PS 10.1).
MONEY_OUT_TYPES: frozenset[str] = frozenset(
    {"TRANSFER", "MFS_CASHOUT", "CARD_TXN", "BILL_PAY"}
)

_RAILS: frozenset[str] = frozenset({"NPSB", "BEFTN", "RTGS", "INTERNAL"})
_ENTRY_MODES: frozenset[str] = frozenset({"ONLINE", "POS"})
_VERDICTS: frozenset[str] = frozenset({"FRAUD", "LEGIT"})
_SEGMENTS: frozenset[str] = frozenset(
    {"STUDENT", "SALARIED", "BUSINESS", "ELDERLY", "EXPAT_FAMILY", "GENERAL"}
)
_AGE_BANDS: frozenset[str] = frozenset({"18-25", "26-35", "36-45", "46-59", "60+"})

_ENVELOPE_FIELDS: tuple[str, ...] = ("session_id", "seq", "type", "ts", "received_at")

#: Fields besides the envelope, per type (PS section 7.3).  ``memo`` is
#: deliberately absent for TRANSFER / MFS_CASHOUT: it is optional.
_TYPE_REQUIRED_FIELDS: dict[str, tuple[str, ...]] = {
    "ANALYST_VERDICT": ("ref_seq", "verdict"),
    "BENEFICIARY_ADD": ("customer", "beneficiary"),
    "BILL_PAY": ("customer", "account_id", "amount", "biller_category"),
    "CARD_TXN": ("customer", "account_id", "amount", "card_id", "merchant", "entry_mode"),
    "DEVICE_CHANGE": ("customer", "old_device_id", "new_device_id"),
    "LOGIN": ("customer", "device_id", "geo", "success"),
    "MFS_CASHOUT": ("customer", "account_id", "amount", "agent_id", "geo"),
    "PASSWORD_RESET": ("customer", "device_id", "method"),
    "REMITTANCE_IN": ("customer", "account_id", "amount", "source_country"),
    "RULES_UPDATE": ("rules",),
    "SALARY_CREDIT": ("customer", "account_id", "amount", "source"),
    "SESSION_END": (),
    "SESSION_START": ("config",),
    "SIM_SWAP": ("customer",),
    "TRANSFER": (
        "customer",
        "account_id",
        "amount",
        "rail",
        "device_id",
        "geo",
        "counterparty",
    ),
}

_CUSTOMER_FIELDS: tuple[str, ...] = (
    "id",
    "segment",
    "age_band",
    "account_age_days",
    "last_active_days",
    "avg_monthly_out",
    "home_geo",
)
_CONFIG_FIELDS: tuple[str, ...] = (
    "night_start",
    "night_end",
    "hold_capacity_per_hour",
    "gap_timeout_ms",
    "accounts",
    "rules",
)
_ACCOUNT_FIELDS: tuple[str, ...] = ("account_id", "customer_id", "balance")
_BENEFICIARY_FIELDS: tuple[str, ...] = ("account_id", "bank", "name")
_MERCHANT_FIELDS: tuple[str, ...] = ("id", "category", "country")
# counterparty.account_id/bank/name are required non-null; first_seen
# is handled separately because its key is required but null is allowed.

_MISSING: Error = (400, "MISSING_FIELD")
_INVALID: Error = (400, "INVALID_FIELD")
_MALFORMED: Error = (400, "MALFORMED_JSON")
_UNKNOWN_TYPE: Error = (400, "UNKNOWN_TYPE")
_UNKNOWN_ACCOUNT: Error = (400, "UNKNOWN_ACCOUNT")

_TS_RE = re.compile(
    r"^(\d{4})-(\d{2})-(\d{2})T(\d{2}):(\d{2}):(\d{2})\+06:00$"
)
_DATE_RE = re.compile(r"^(\d{4})-(\d{2})-(\d{2})$")


# ---------------------------------------------------------------------------
# Small typed predicates / checkers
# ---------------------------------------------------------------------------


def _is_int(value: Any) -> bool:
    """True for a JSON integer; booleans are not integers (RL 1.4)."""
    return isinstance(value, int) and not isinstance(value, bool)


def _is_valid_timestamp(value: Any) -> bool:
    """Strict PS 7.2 timestamp: ``YYYY-MM-DDTHH:MM:SS+06:00``, whole
    seconds, and a real calendar/clock value (no Feb 30, no hour 24)."""
    if not isinstance(value, str):
        return False
    match = _TS_RE.match(value)
    if match is None:
        return False
    try:
        datetime(*(int(part) for part in match.groups()))
    except ValueError:
        return False
    return True


def _is_valid_date(value: Any) -> bool:
    """Strict ``YYYY-MM-DD`` calendar date (used for first_seen, PS 7.6)."""
    if not isinstance(value, str):
        return False
    match = _DATE_RE.match(value)
    if match is None:
        return False
    try:
        date(*(int(part) for part in match.groups()))
    except ValueError:
        return False
    return True


def _check_str(value: Any) -> Error | None:
    return None if isinstance(value, str) else _INVALID


def _check_bool(value: Any) -> Error | None:
    return None if isinstance(value, bool) else _INVALID


def _check_positive_int(value: Any) -> Error | None:
    """Positive int, not bool (amount, PS 7.4; seq, PS 7.2)."""
    return None if _is_int(value) and value >= 1 else _INVALID


def _check_nonnegative_int(value: Any) -> Error | None:
    """Non-negative int, not bool (day counts, capacities, PS 7.5/7.7)."""
    return None if _is_int(value) and value >= 0 else _INVALID


def _check_enum(value: Any, allowed: frozenset[str]) -> Error | None:
    return None if isinstance(value, str) and value in allowed else _INVALID


def _required_present(mapping: dict[str, Any], fields: tuple[str, ...]) -> Error | None:
    """MISSING_FIELD if any of *fields* is absent or null in *mapping*."""
    for name in fields:
        if name not in mapping or mapping[name] is None:
            return _MISSING
    return None


def _first_error(*errors: Error | None) -> Error | None:
    for error in errors:
        if error is not None:
            return error
    return None


# ---------------------------------------------------------------------------
# Type predicates (PS section 10.1)
# ---------------------------------------------------------------------------


def is_money_in(event_type: Any) -> bool:
    """True only for SALARY_CREDIT / REMITTANCE_IN (PS 10.1)."""
    return isinstance(event_type, str) and event_type in MONEY_IN_TYPES


def is_money_out(event_type: Any) -> bool:
    """True only for TRANSFER / MFS_CASHOUT / CARD_TXN / BILL_PAY (PS 10.1)."""
    return isinstance(event_type, str) and event_type in MONEY_OUT_TYPES


def is_money_event(event_type: Any) -> bool:
    """True for money-in and money-out types together (PS 10.1)."""
    return is_money_in(event_type) or is_money_out(event_type)


# ---------------------------------------------------------------------------
# Nested-block validators (stage 5: types/values; required presence was
# already checked in stage 4 when the block is a mapping)
# ---------------------------------------------------------------------------


def _validate_customer(customer: Any) -> Error | None:
    """Customer block (PS 7.5): string ids/geos, enum segment/age_band,
    non-negative integer day/amount fields (avg_monthly_out may be 0)."""
    if not isinstance(customer, dict):
        return _INVALID
    return _first_error(
        _check_str(customer.get("id")),
        _check_enum(customer.get("segment"), _SEGMENTS),
        _check_enum(customer.get("age_band"), _AGE_BANDS),
        _check_nonnegative_int(customer.get("account_age_days")),
        _check_nonnegative_int(customer.get("last_active_days")),
        _check_nonnegative_int(customer.get("avg_monthly_out")),
        _check_str(customer.get("home_geo")),
    )


def _validate_counterparty(counterparty: Any) -> Error | None:
    """Counterparty block (PS 7.6).  ``first_seen`` key presence was
    checked in stage 4; here its value must be null or a YYYY-MM-DD date."""
    if not isinstance(counterparty, dict):
        return _INVALID
    first_seen = counterparty.get("first_seen")
    if first_seen is not None and not _is_valid_date(first_seen):
        return _INVALID
    return _first_error(
        _check_str(counterparty.get("account_id")),
        _check_str(counterparty.get("bank")),
        _check_str(counterparty.get("name")),
    )


def _validate_beneficiary(beneficiary: Any) -> Error | None:
    """Beneficiary block (PS 7.6): account_id, bank and name strings."""
    if not isinstance(beneficiary, dict):
        return _INVALID
    return _first_error(
        _check_str(beneficiary.get("account_id")),
        _check_str(beneficiary.get("bank")),
        _check_str(beneficiary.get("name")),
    )


def _validate_merchant(merchant: Any) -> Error | None:
    """Merchant block (PS 7.6): id, category and country strings."""
    if not isinstance(merchant, dict):
        return _INVALID
    return _first_error(
        _check_str(merchant.get("id")),
        _check_str(merchant.get("category")),
        _check_str(merchant.get("country")),
    )


def _validate_memo(event: dict[str, Any]) -> Error | None:
    """Memo (PS 7.3/7.4): optional; may be absent or null, else a string."""
    memo = event.get("memo")
    if memo is None:
        return None
    return _check_str(memo)


def _validate_config(config: Any) -> Error | None:
    """Session config (PS 7.7): timestamps, non-negative integer knobs,
    the accounts array of {account_id, customer_id, balance} objects,
    and a ruleset that is only required to be a dict (RL 1.1)."""
    if not isinstance(config, dict):
        return _INVALID
    if not _is_valid_timestamp(config.get("night_start")):
        return _INVALID
    if not _is_valid_timestamp(config.get("night_end")):
        return _INVALID
    err = _first_error(
        _check_nonnegative_int(config.get("hold_capacity_per_hour")),
        _check_nonnegative_int(config.get("gap_timeout_ms")),
    )
    if err is not None:
        return err
    accounts = config.get("accounts")
    if not isinstance(accounts, list):
        return _INVALID
    for entry in accounts:
        if not isinstance(entry, dict):
            return _INVALID
        err = _first_error(
            _check_str(entry.get("account_id")),
            _check_str(entry.get("customer_id")),
            _check_nonnegative_int(entry.get("balance")),
        )
        if err is not None:
            return err
    # Ruleset: well-formed by guarantee (Rule Language 1.1); only its
    # presence (stage 4) and dict-ness are checked here.
    if not isinstance(config.get("rules"), dict):
        return _INVALID
    return None


def _validate_type_values(event: dict[str, Any], event_type: str) -> Error | None:
    """Stage 5: per-type field types/values, in PS 7.3 listing order."""
    if event_type == "SESSION_START":
        return _validate_config(event.get("config"))
    if event_type == "SESSION_END":
        return None
    if event_type == "RULES_UPDATE":
        # Only dict-ness; never deep-validate a ruleset (RL 1.1).
        return None if isinstance(event.get("rules"), dict) else _INVALID
    if event_type == "ANALYST_VERDICT":
        # ref_seq: seq of an earlier event (PS 7.4) -- an int >= 1.
        return _first_error(
            _check_positive_int(event.get("ref_seq")),
            _check_enum(event.get("verdict"), _VERDICTS),
        )

    # Every remaining type carries a customer block, listed first (7.3).
    err = _validate_customer(event.get("customer"))
    if err is not None:
        return err

    if event_type == "SIM_SWAP":
        return None
    if event_type == "LOGIN":
        return _first_error(
            _check_str(event.get("device_id")),
            _check_str(event.get("geo")),
            _check_bool(event.get("success")),
        )
    if event_type == "DEVICE_CHANGE":
        return _first_error(
            _check_str(event.get("old_device_id")),
            _check_str(event.get("new_device_id")),
        )
    if event_type == "PASSWORD_RESET":
        return _first_error(
            _check_str(event.get("device_id")),
            _check_str(event.get("method")),
        )
    if event_type == "BENEFICIARY_ADD":
        return _validate_beneficiary(event.get("beneficiary"))
    if event_type == "BILL_PAY":
        return _first_error(
            _check_str(event.get("account_id")),
            _check_positive_int(event.get("amount")),
            _check_str(event.get("biller_category")),
        )
    if event_type == "CARD_TXN":
        err = _first_error(
            _check_str(event.get("account_id")),
            _check_positive_int(event.get("amount")),
            _check_str(event.get("card_id")),
        )
        if err is not None:
            return err
        err = _validate_merchant(event.get("merchant"))
        if err is not None:
            return err
        return _check_enum(event.get("entry_mode"), _ENTRY_MODES)
    if event_type == "MFS_CASHOUT":
        err = _first_error(
            _check_str(event.get("account_id")),
            _check_positive_int(event.get("amount")),
            _check_str(event.get("agent_id")),
            _check_str(event.get("geo")),
        )
        if err is not None:
            return err
        return _validate_memo(event)
    if event_type == "REMITTANCE_IN":
        return _first_error(
            _check_str(event.get("account_id")),
            _check_positive_int(event.get("amount")),
            _check_str(event.get("source_country")),
        )
    if event_type == "SALARY_CREDIT":
        return _first_error(
            _check_str(event.get("account_id")),
            _check_positive_int(event.get("amount")),
            _check_str(event.get("source")),
        )
    if event_type == "TRANSFER":
        err = _first_error(
            _check_str(event.get("account_id")),
            _check_positive_int(event.get("amount")),
            _check_enum(event.get("rail"), _RAILS),
            _check_str(event.get("device_id")),
            _check_str(event.get("geo")),
        )
        if err is not None:
            return err
        err = _validate_counterparty(event.get("counterparty"))
        if err is not None:
            return err
        return _validate_memo(event)

    # Unreachable: membership in EVENT_TYPES was checked in stage 3.
    return _UNKNOWN_TYPE


# ---------------------------------------------------------------------------
# Public validators
# ---------------------------------------------------------------------------


def validate_event(event: Any) -> Error | None:
    """Stateless validation of one event (PS sections 7 and 8.4).

    Returns ``None`` when the event is acceptable, else the first
    ``(status, code)`` error in the fixed order described in the module
    docstring: envelope required -> envelope types -> UNKNOWN_TYPE ->
    type-specific required -> type-specific types/values.  Stateful
    checks (session existence, duplicates, stale seqs) are deliberately
    not done here.
    """
    # A non-object body cannot carry any envelope field (PS 8.4).
    if not isinstance(event, dict):
        return _MALFORMED

    # 1. Envelope required fields (PS 7.2): absent or null -> MISSING.
    err = _required_present(event, _ENVELOPE_FIELDS)
    if err is not None:
        return err

    # 2. Envelope types/values (PS 7.2, 7.4): session_id string,
    #    seq int >= 1 and not bool, type string, strict timestamps.
    if not isinstance(event["session_id"], str):
        return _INVALID
    if not _is_int(event["seq"]) or event["seq"] < 1:
        return _INVALID
    if not isinstance(event["type"], str):
        return _INVALID
    if not _is_valid_timestamp(event["ts"]):
        return _INVALID
    if not _is_valid_timestamp(event["received_at"]):
        return _INVALID

    # 3. Type membership (PS 7.3/8.4): unknown string -> UNKNOWN_TYPE.
    #    A non-string type already returned INVALID_FIELD above.
    event_type = event["type"]
    if event_type not in EVENT_TYPES:
        return _UNKNOWN_TYPE

    # 4. Type-specific required fields (PS 7.3): absent or null ->
    #    MISSING_FIELD.  memo is optional and is not in these lists.
    required = _TYPE_REQUIRED_FIELDS[event_type]
    err = _required_present(event, required)
    if err is not None:
        return err

    # 4b. Nested required fields (PS 7.5-7.7), checked only when the
    #     parent block is present as a mapping; a non-mapping block is
    #     a stage-5 INVALID_FIELD, handled below.
    if "customer" in required and isinstance(event.get("customer"), dict):
        err = _required_present(event["customer"], _CUSTOMER_FIELDS)
        if err is not None:
            return err
    if event_type == "TRANSFER" and isinstance(event.get("counterparty"), dict):
        counterparty = event["counterparty"]
        err = _required_present(counterparty, ("account_id", "bank", "name"))
        if err is not None:
            return err
        # first_seen: the KEY is required, the value may be null (7.6).
        if "first_seen" not in counterparty:
            return _MISSING
    if event_type == "BENEFICIARY_ADD" and isinstance(event.get("beneficiary"), dict):
        err = _required_present(event["beneficiary"], _BENEFICIARY_FIELDS)
        if err is not None:
            return err
    if event_type == "CARD_TXN" and isinstance(event.get("merchant"), dict):
        err = _required_present(event["merchant"], _MERCHANT_FIELDS)
        if err is not None:
            return err
    if event_type == "SESSION_START" and isinstance(event.get("config"), dict):
        config = event["config"]
        err = _required_present(config, _CONFIG_FIELDS)
        if err is not None:
            return err
        accounts = config.get("accounts")
        if isinstance(accounts, list):
            for entry in accounts:
                if isinstance(entry, dict):
                    err = _required_present(entry, _ACCOUNT_FIELDS)
                    if err is not None:
                        return err

    # 5. Type-specific types/values (PS 7.4-7.7).
    return _validate_type_values(event, event_type)


def validate_accounts(event: Any, account_ids: Any) -> Error | None:
    """Account-membership check (PS 8.4 ``UNKNOWN_ACCOUNT``).

    For a money event, its ``account_id`` must be one of the night's
    accounts; for an INTERNAL transfer, ``counterparty.account_id``
    must be one too.  Non-INTERNAL payee accounts (``X-`` accounts at
    other banks) are *not* checked.  Assumes the event passed
    :func:`validate_event`; anything missing or malformed is left to
    that check and yields ``None`` here.  *account_ids* is normally a
    ``set[str]`` (the keys of ``Session.accounts`` work too).
    """
    if not isinstance(event, dict):
        return None
    event_type = event.get("type")
    if not is_money_event(event_type):
        return None

    account_id = event.get("account_id")
    if account_id is not None:
        try:
            known = account_id in account_ids
        except TypeError:
            known = False
        if not known:
            return _UNKNOWN_ACCOUNT

    if event_type == "TRANSFER" and event.get("rail") == "INTERNAL":
        counterparty = event.get("counterparty")
        if isinstance(counterparty, dict):
            payee = counterparty.get("account_id")
            if payee is not None:
                try:
                    known = payee in account_ids
                except TypeError:
                    known = False
                if not known:
                    return _UNKNOWN_ACCOUNT
    return None
