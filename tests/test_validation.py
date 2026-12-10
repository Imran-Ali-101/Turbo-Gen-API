"""Tests for models.py, sessions.py and validation.py.

Covers, per Problem Statement sections 7 and 8.4: one valid event of
every type; every error code reachable statelessly (MALFORMED_JSON,
MISSING_FIELD, INVALID_FIELD, UNKNOWN_TYPE, UNKNOWN_ACCOUNT); null
required fields; bad timestamps; bool-as-int; negative / zero / float
amounts; unknown rail; a missing ``counterparty.first_seen`` key;
INTERNAL vs non-INTERNAL account checks; and ``raw_path`` vs
``fact_path`` for null vs absent vs ``""`` (Rule Language section 1.5).
"""

from __future__ import annotations

import asyncio
import copy
import sys
from pathlib import Path

import pytest

# Allow `python -m pytest` / plain `pytest` from any working directory:
# the flat modules under test live in the repository root.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from models import (  # noqa: E402
    MISSING,
    AccountState,
    HoldMeta,
    OrderingState,
    StoredResponse,
    ack_body,
    error_body,
    fact_path,
    is_missing,
    raw_path,
)
from sessions import Session, SessionRegistry  # noqa: E402
from validation import (  # noqa: E402
    EVENT_TYPES,
    MONEY_IN_TYPES,
    MONEY_OUT_TYPES,
    is_money_event,
    is_money_in,
    is_money_out,
    validate_accounts,
    validate_event,
)

MISSING_FIELD = (400, "MISSING_FIELD")
INVALID_FIELD = (400, "INVALID_FIELD")
UNKNOWN_TYPE = (400, "UNKNOWN_TYPE")
UNKNOWN_ACCOUNT = (400, "UNKNOWN_ACCOUNT")
MALFORMED_JSON = (400, "MALFORMED_JSON")

TS = "2026-12-10T23:20:00+06:00"
RECEIVED = "2026-12-10T23:20:03+06:00"

CUSTOMER = {
    "id": "C-113",
    "segment": "SALARIED",
    "age_band": "26-35",
    "account_age_days": 1460,
    "last_active_days": 1,
    "avg_monthly_out": 30000,
    "home_geo": "Rajshahi",
}

RULESET = {
    "version": "R-1",
    "default": {"decision": "APPROVE", "reason": "NONE"},
    "rules": [],
}

CONFIG = {
    "night_start": "2026-12-10T22:30:00+06:00",
    "night_end": "2026-12-11T04:00:00+06:00",
    "hold_capacity_per_hour": 5,
    "gap_timeout_ms": 1500,
    "accounts": [
        {"account_id": "A-113", "customer_id": "C-113", "balance": 80000},
        {"account_id": "A-200", "customer_id": "C-200", "balance": 5000},
    ],
    "rules": copy.deepcopy(RULESET),
}

ACCOUNT_IDS = {"A-113", "A-200"}


def envelope(event_type: str) -> dict:
    return {
        "session_id": "S-014",
        "seq": 6,
        "type": event_type,
        "ts": TS,
        "received_at": RECEIVED,
    }


def valid_event(event_type: str) -> dict:
    """One valid event of the given type (PS 7.3), fresh objects."""
    event = envelope(event_type)
    customer = copy.deepcopy(CUSTOMER)
    if event_type == "SESSION_START":
        event["config"] = copy.deepcopy(CONFIG)
    elif event_type == "SESSION_END":
        pass
    elif event_type == "RULES_UPDATE":
        event["rules"] = copy.deepcopy(RULESET)
    elif event_type == "ANALYST_VERDICT":
        event.update({"ref_seq": 3, "verdict": "FRAUD"})
    elif event_type == "SIM_SWAP":
        event["customer"] = customer
    elif event_type == "LOGIN":
        event.update(
            {"customer": customer, "device_id": "D-ff02", "geo": "Dhaka", "success": True}
        )
    elif event_type == "DEVICE_CHANGE":
        event.update(
            {"customer": customer, "old_device_id": "D-old", "new_device_id": "D-new"}
        )
    elif event_type == "PASSWORD_RESET":
        event.update(
            {"customer": customer, "device_id": "D-ff02", "method": "SMS_OTP"}
        )
    elif event_type == "BENEFICIARY_ADD":
        event.update(
            {
                "customer": customer,
                "beneficiary": {
                    "account_id": "X-771",
                    "bank": "Eastern Bank",
                    "name": "Rakib Traders",
                },
            }
        )
    elif event_type == "BILL_PAY":
        event.update(
            {
                "customer": customer,
                "account_id": "A-113",
                "amount": 2500,
                "biller_category": "ELECTRICITY",
            }
        )
    elif event_type == "CARD_TXN":
        event.update(
            {
                "customer": customer,
                "account_id": "A-113",
                "amount": 1200,
                "card_id": "CARD-1",
                "merchant": {"id": "M-1", "category": "GROCERY", "country": "BD"},
                "entry_mode": "POS",
            }
        )
    elif event_type == "MFS_CASHOUT":
        event.update(
            {
                "customer": customer,
                "account_id": "A-113",
                "amount": 5000,
                "agent_id": "AG-9",
                "geo": "Dhaka",
                "memo": "cash out",
            }
        )
    elif event_type == "REMITTANCE_IN":
        event.update(
            {
                "customer": customer,
                "account_id": "A-113",
                "amount": 40000,
                "source_country": "SA",
            }
        )
    elif event_type == "SALARY_CREDIT":
        event.update(
            {
                "customer": customer,
                "account_id": "A-113",
                "amount": 60000,
                "source": "Byte City Ltd",
            }
        )
    elif event_type == "TRANSFER":
        event.update(
            {
                "customer": customer,
                "account_id": "A-113",
                "amount": 15000,
                "rail": "NPSB",
                "device_id": "D-ff02",
                "geo": "Dhaka",
                "counterparty": {
                    "account_id": "X-771",
                    "bank": "Eastern Bank",
                    "name": "Rakib Traders",
                    "first_seen": None,
                },
                "memo": "invest bonus",
            }
        )
    else:  # pragma: no cover - guards the fixture table itself
        raise AssertionError(f"no fixture for {event_type}")
    return event


ALL_TYPES = sorted(EVENT_TYPES)


# ---------------------------------------------------------------------------
# Valid events: one of every type, type inventories, predicates
# ---------------------------------------------------------------------------


def test_event_type_inventories():
    assert set(ALL_TYPES) == {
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
    assert MONEY_IN_TYPES == {"SALARY_CREDIT", "REMITTANCE_IN"}
    assert MONEY_OUT_TYPES == {"TRANSFER", "MFS_CASHOUT", "CARD_TXN", "BILL_PAY"}
    assert not (MONEY_IN_TYPES & MONEY_OUT_TYPES)


@pytest.mark.parametrize("event_type", ALL_TYPES)
def test_one_valid_event_of_every_type(event_type):
    assert validate_event(valid_event(event_type)) is None


@pytest.mark.parametrize(
    "event_type,money_in,money_out",
    [
        ("SALARY_CREDIT", True, False),
        ("REMITTANCE_IN", True, False),
        ("TRANSFER", False, True),
        ("MFS_CASHOUT", False, True),
        ("CARD_TXN", False, True),
        ("BILL_PAY", False, True),
        ("LOGIN", False, False),
        ("SESSION_START", False, False),
        ("SESSION_END", False, False),
        ("ANALYST_VERDICT", False, False),
        ("NOPE", False, False),
        (None, False, False),
        (123, False, False),
        (["TRANSFER"], False, False),
    ],
)
def test_money_predicates(event_type, money_in, money_out):
    assert is_money_in(event_type) is money_in
    assert is_money_out(event_type) is money_out
    assert is_money_event(event_type) is (money_in or money_out)


@pytest.mark.parametrize(
    "rail", ["NPSB", "BEFTN", "RTGS", "INTERNAL"]
)
def test_every_rail_is_valid(rail):
    event = valid_event("TRANSFER")
    event["rail"] = rail
    assert validate_event(event) is None


@pytest.mark.parametrize(
    "segment", ["STUDENT", "SALARIED", "BUSINESS", "ELDERLY", "EXPAT_FAMILY", "GENERAL"]
)
@pytest.mark.parametrize("age_band", ["18-25", "26-35", "36-45", "46-59", "60+"])
def test_every_segment_and_age_band_is_valid(segment, age_band):
    event = valid_event("LOGIN")
    event["customer"]["segment"] = segment
    event["customer"]["age_band"] = age_band
    assert validate_event(event) is None


def test_memo_absent_or_null_or_empty_is_valid():
    for mutate in (
        lambda e: e.pop("memo"),
        lambda e: e.update(memo=None),
        lambda e: e.update(memo=""),
    ):
        for event_type in ("TRANSFER", "MFS_CASHOUT"):
            event = valid_event(event_type)
            mutate(event)
            assert validate_event(event) is None


def test_first_seen_null_and_valid_date_are_valid():
    event = valid_event("TRANSFER")
    assert event["counterparty"]["first_seen"] is None
    assert validate_event(event) is None
    event["counterparty"]["first_seen"] = "2026-01-15"
    assert validate_event(event) is None


def test_ruleset_is_not_deep_validated():
    # Only dict-ness is required (Rule Language 1.1).
    for rules in ({}, {"nonsense": [1, 2, {"x": None}]}, {"version": 123}):
        event = valid_event("RULES_UPDATE")
        event["rules"] = rules
        assert validate_event(event) is None
        started = valid_event("SESSION_START")
        started["config"]["rules"] = rules
        assert validate_event(started) is None


def test_extra_fields_are_ignored():
    event = valid_event("SESSION_END")
    event["unexpected"] = {"anything": [1, 2, 3]}
    assert validate_event(event) is None
    event = valid_event("TRANSFER")
    event["surprise"] = 12345
    assert validate_event(event) is None


def test_zero_customer_counters_are_valid():
    event = valid_event("LOGIN")
    event["customer"].update(
        {"account_age_days": 0, "last_active_days": 0, "avg_monthly_out": 0}
    )
    assert validate_event(event) is None


# ---------------------------------------------------------------------------
# MALFORMED_JSON / envelope stage
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("body", [[], "text", 123, None, True, ["x"]])
def test_non_object_body_is_malformed(body):
    assert validate_event(body) == MALFORMED_JSON


@pytest.mark.parametrize(
    "field", ["session_id", "seq", "type", "ts", "received_at"]
)
def test_missing_envelope_field(field):
    event = valid_event("LOGIN")
    del event[field]
    assert validate_event(event) == MISSING_FIELD


@pytest.mark.parametrize(
    "field", ["session_id", "seq", "type", "ts", "received_at"]
)
def test_null_envelope_field(field):
    event = valid_event("LOGIN")
    event[field] = None
    assert validate_event(event) == MISSING_FIELD


@pytest.mark.parametrize(
    "field,value",
    [
        ("session_id", 123),
        ("session_id", ["S-1"]),
        ("session_id", True),
        ("seq", "6"),
        ("seq", 6.0),
        ("seq", 0),
        ("seq", -3),
        ("ts", 1700000000),
        ("received_at", ["2026-12-10T23:20:03+06:00"]),
    ],
)
def test_bad_envelope_types(field, value):
    event = valid_event("LOGIN")
    event[field] = value
    assert validate_event(event) == INVALID_FIELD


# ---------------------------------------------------------------------------
# Timestamps: exactly YYYY-MM-DDTHH:MM:SS+06:00, whole seconds (PS 7.2)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "bad_ts",
    [
        "2026-12-10 23:20:00+06:00",      # space instead of T
        "2026-12-10t23:20:00+06:00",      # lowercase t
        "2026-12-10T23:20:00Z",           # Zulu, wrong offset form
        "2026-12-10T23:20:00+05:00",      # wrong offset
        "2026-12-10T23:20:00+0600",       # offset without colon
        "2026-12-10T23:20:00.123+06:00",  # fractional seconds
        "2026-12-10T23:20:00",            # no offset
        "2026-12-10T23:20+06:00",         # no seconds
        "2026-12-10",                     # date only
        "2026-13-10T23:20:00+06:00",      # month 13
        "2026-12-32T23:20:00+06:00",      # day 32
        "2026-02-30T23:20:00+06:00",      # Feb 30
        "2026-02-29T23:20:00+06:00",      # 2026 is not a leap year
        "2026-12-10T24:00:00+06:00",      # hour 24
        "2026-12-10T23:60:00+06:00",      # minute 60
        "2026-12-10T23:20:60+06:00",      # second 60
        "2026-12-10T23:20:61+06:00",      # second 61
        " 2026-12-10T23:20:00+06:00",     # leading space
        "2026-12-10T23:20:00+06:00 ",     # trailing space
        "",
    ],
)
@pytest.mark.parametrize("field", ["ts", "received_at"])
def test_bad_timestamps(field, bad_ts):
    event = valid_event("LOGIN")
    event[field] = bad_ts
    assert validate_event(event) == INVALID_FIELD


def test_leap_day_timestamp_is_valid_in_leap_year():
    event = valid_event("LOGIN")
    event["ts"] = "2028-02-29T12:00:00+06:00"
    assert validate_event(event) is None


def test_bad_config_timestamps():
    event = valid_event("SESSION_START")
    event["config"]["night_start"] = "2026-12-10T22:30:00Z"
    assert validate_event(event) == INVALID_FIELD
    event = valid_event("SESSION_START")
    event["config"]["night_end"] = None
    assert validate_event(event) == MISSING_FIELD


# ---------------------------------------------------------------------------
# UNKNOWN_TYPE vs INVALID_FIELD for `type`, and check order
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("bad_type", ["FOO", "", "transfer", "TRANSFER ", "LOGINS"])
def test_unknown_type_string(bad_type):
    event = valid_event("LOGIN")
    event["type"] = bad_type
    assert validate_event(event) == UNKNOWN_TYPE


@pytest.mark.parametrize("bad_type", [123, 1.5, True, ["LOGIN"], {"t": "LOGIN"}])
def test_non_string_type_is_invalid_not_unknown(bad_type):
    event = valid_event("LOGIN")
    event["type"] = bad_type
    assert validate_event(event) == INVALID_FIELD


def test_unknown_type_wins_over_type_specific_missing_fields():
    # Membership (stage 3) precedes type-specific required (stage 4).
    event = envelope("WAT")
    assert validate_event(event) == UNKNOWN_TYPE


# ---------------------------------------------------------------------------
# MISSING_FIELD: type-specific and nested required fields (PS 7.3-7.7)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "event_type,field",
    [
        ("TRANSFER", "amount"),
        ("TRANSFER", "rail"),
        ("TRANSFER", "counterparty"),
        ("TRANSFER", "device_id"),
        ("TRANSFER", "geo"),
        ("MFS_CASHOUT", "agent_id"),
        ("CARD_TXN", "entry_mode"),
        ("CARD_TXN", "merchant"),
        ("CARD_TXN", "card_id"),
        ("BILL_PAY", "biller_category"),
        ("SALARY_CREDIT", "source"),
        ("REMITTANCE_IN", "source_country"),
        ("LOGIN", "success"),
        ("LOGIN", "device_id"),
        ("DEVICE_CHANGE", "new_device_id"),
        ("DEVICE_CHANGE", "old_device_id"),
        ("PASSWORD_RESET", "method"),
        ("BENEFICIARY_ADD", "beneficiary"),
        ("ANALYST_VERDICT", "ref_seq"),
        ("ANALYST_VERDICT", "verdict"),
        ("RULES_UPDATE", "rules"),
        ("SESSION_START", "config"),
        ("SIM_SWAP", "customer"),
    ],
)
def test_missing_type_specific_field(event_type, field):
    event = valid_event(event_type)
    del event[field]
    assert validate_event(event) == MISSING_FIELD


@pytest.mark.parametrize(
    "event_type,field",
    [
        ("TRANSFER", "amount"),
        ("TRANSFER", "customer"),
        ("MFS_CASHOUT", "account_id"),
        ("LOGIN", "success"),
        ("ANALYST_VERDICT", "verdict"),
        ("BENEFICIARY_ADD", "beneficiary"),
        ("CARD_TXN", "merchant"),
        ("SESSION_START", "config"),
        ("RULES_UPDATE", "rules"),
    ],
)
def test_null_required_field(event_type, field):
    event = valid_event(event_type)
    event[field] = None
    assert validate_event(event) == MISSING_FIELD


@pytest.mark.parametrize(
    "field",
    [
        "id",
        "segment",
        "age_band",
        "account_age_days",
        "last_active_days",
        "avg_monthly_out",
        "home_geo",
    ],
)
def test_missing_customer_field(field):
    event = valid_event("TRANSFER")
    del event["customer"][field]
    assert validate_event(event) == MISSING_FIELD


def test_null_customer_field():
    event = valid_event("LOGIN")
    event["customer"]["segment"] = None
    assert validate_event(event) == MISSING_FIELD


def test_missing_counterparty_first_seen_key():
    # The KEY is required even though null is an allowed value (PS 7.6).
    event = valid_event("TRANSFER")
    del event["counterparty"]["first_seen"]
    assert validate_event(event) == MISSING_FIELD


@pytest.mark.parametrize("field", ["account_id", "bank", "name"])
def test_missing_counterparty_field(field):
    event = valid_event("TRANSFER")
    del event["counterparty"][field]
    assert validate_event(event) == MISSING_FIELD
    event = valid_event("TRANSFER")
    event["counterparty"][field] = None
    assert validate_event(event) == MISSING_FIELD


@pytest.mark.parametrize("field", ["account_id", "bank", "name"])
def test_missing_beneficiary_field(field):
    event = valid_event("BENEFICIARY_ADD")
    del event["beneficiary"][field]
    assert validate_event(event) == MISSING_FIELD


@pytest.mark.parametrize("field", ["id", "category", "country"])
def test_missing_merchant_field(field):
    event = valid_event("CARD_TXN")
    del event["merchant"][field]
    assert validate_event(event) == MISSING_FIELD


@pytest.mark.parametrize(
    "field",
    ["night_start", "night_end", "hold_capacity_per_hour", "gap_timeout_ms", "accounts", "rules"],
)
def test_missing_config_field(field):
    event = valid_event("SESSION_START")
    del event["config"][field]
    assert validate_event(event) == MISSING_FIELD


@pytest.mark.parametrize("field", ["account_id", "customer_id", "balance"])
def test_missing_account_entry_field(field):
    event = valid_event("SESSION_START")
    del event["config"]["accounts"][0][field]
    assert validate_event(event) == MISSING_FIELD


def test_null_account_entry_field():
    event = valid_event("SESSION_START")
    event["config"]["accounts"][0]["customer_id"] = None
    assert validate_event(event) == MISSING_FIELD


# ---------------------------------------------------------------------------
# INVALID_FIELD: bool-as-int, amounts, ints, enums, block types (PS 7.4)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("value", [True, False])
def test_bool_as_seq_is_invalid(value):
    event = valid_event("LOGIN")
    event["seq"] = value
    assert validate_event(event) == INVALID_FIELD


@pytest.mark.parametrize("event_type", ["TRANSFER", "BILL_PAY", "CARD_TXN", "MFS_CASHOUT"])
@pytest.mark.parametrize("value", [True, False, 0, -1, -50000, 10.5, 100.0, "100", [100]])
def test_bad_amounts(event_type, value):
    event = valid_event(event_type)
    event["amount"] = value
    assert validate_event(event) == INVALID_FIELD


@pytest.mark.parametrize(
    "where,value",
    [
        (("customer", "account_age_days"), True),
        (("customer", "account_age_days"), -1),
        (("customer", "account_age_days"), 1.5),
        (("customer", "last_active_days"), False),
        (("customer", "last_active_days"), -2),
        (("customer", "avg_monthly_out"), True),
        (("customer", "avg_monthly_out"), -5),
        (("customer", "avg_monthly_out"), 9.99),
    ],
)
def test_bad_customer_ints(where, value):
    event = valid_event("LOGIN")
    event[where[0]][where[1]] = value
    assert validate_event(event) == INVALID_FIELD


@pytest.mark.parametrize("value", [True, 0, "3", 0.0, -1])
def test_bad_ref_seq(value):
    event = valid_event("ANALYST_VERDICT")
    event["ref_seq"] = value
    assert validate_event(event) == INVALID_FIELD


@pytest.mark.parametrize("value", [1, 0, "true", "yes", [True]])
def test_bad_success_type(value):
    event = valid_event("LOGIN")
    event["success"] = value
    assert validate_event(event) == INVALID_FIELD


@pytest.mark.parametrize("value", ["SWIFT", "npsb", "", 123, True, ["NPSB"]])
def test_unknown_rail(value):
    event = valid_event("TRANSFER")
    event["rail"] = value
    assert validate_event(event) == INVALID_FIELD


@pytest.mark.parametrize("value", ["CHIP", "online", "", 7, False])
def test_unknown_entry_mode(value):
    event = valid_event("CARD_TXN")
    event["entry_mode"] = value
    assert validate_event(event) == INVALID_FIELD


@pytest.mark.parametrize("value", ["MAYBE", "fraud", "", 1])
def test_unknown_verdict(value):
    event = valid_event("ANALYST_VERDICT")
    event["verdict"] = value
    assert validate_event(event) == INVALID_FIELD


@pytest.mark.parametrize("value", ["VIP", "salaried", "", 2])
def test_unknown_segment(value):
    event = valid_event("LOGIN")
    event["customer"]["segment"] = value
    assert validate_event(event) == INVALID_FIELD


@pytest.mark.parametrize("value", ["70+", "60", "18_25", "", 60])
def test_unknown_age_band(value):
    event = valid_event("LOGIN")
    event["customer"]["age_band"] = value
    assert validate_event(event) == INVALID_FIELD


@pytest.mark.parametrize(
    "event_type,field",
    [
        ("TRANSFER", "account_id"),
        ("TRANSFER", "device_id"),
        ("TRANSFER", "geo"),
        ("CARD_TXN", "card_id"),
        ("MFS_CASHOUT", "agent_id"),
        ("BILL_PAY", "biller_category"),
        ("SALARY_CREDIT", "source"),
        ("REMITTANCE_IN", "source_country"),
        ("DEVICE_CHANGE", "old_device_id"),
        ("PASSWORD_RESET", "method"),
    ],
)
@pytest.mark.parametrize("value", [123, 1.5, True, ["x"], {"x": 1}])
def test_non_string_string_fields(event_type, field, value):
    event = valid_event(event_type)
    event[field] = value
    assert validate_event(event) == INVALID_FIELD


@pytest.mark.parametrize("event_type", ["TRANSFER", "MFS_CASHOUT"])
@pytest.mark.parametrize("value", [123, ["cash"], True, 1.5])
def test_bad_memo_types(event_type, value):
    event = valid_event(event_type)
    event["memo"] = value
    assert validate_event(event) == INVALID_FIELD


@pytest.mark.parametrize(
    "event_type,field",
    [
        ("TRANSFER", "customer"),
        ("TRANSFER", "counterparty"),
        ("BENEFICIARY_ADD", "beneficiary"),
        ("CARD_TXN", "merchant"),
        ("SESSION_START", "config"),
    ],
)
@pytest.mark.parametrize("value", ["nope", 42, ["x"], True])
def test_non_object_blocks(event_type, field, value):
    event = valid_event(event_type)
    event[field] = value
    assert validate_event(event) == INVALID_FIELD


@pytest.mark.parametrize(
    "bad_first_seen", ["2026-13-01", "2026-02-30", "15-01-2026", "2026/01/15", 20260115, True, ["2026-01-15"]]
)
def test_bad_first_seen_values(bad_first_seen):
    event = valid_event("TRANSFER")
    event["counterparty"]["first_seen"] = bad_first_seen
    assert validate_event(event) == INVALID_FIELD


@pytest.mark.parametrize(
    "mutate",
    [
        lambda c: c.update(hold_capacity_per_hour=-1),
        lambda c: c.update(hold_capacity_per_hour=1.5),
        lambda c: c.update(hold_capacity_per_hour=True),
        lambda c: c.update(gap_timeout_ms=-1500),
        lambda c: c.update(gap_timeout_ms="1500"),
        lambda c: c.update(gap_timeout_ms=False),
        lambda c: c.update(accounts={"account_id": "A-113"}),
        lambda c: c.update(accounts="A-113"),
        lambda c: c.update(accounts=[["not-a-dict"]]),
        lambda c: c["accounts"][0].update(balance="80000"),
        lambda c: c["accounts"][0].update(balance=-1),
        lambda c: c["accounts"][0].update(balance=True),
        lambda c: c["accounts"][0].update(balance=1.5),
        lambda c: c["accounts"][0].update(account_id=113),
        lambda c: c.update(rules="not-a-ruleset"),
        lambda c: c.update(rules=[("version", "R-1")]),
    ],
)
def test_bad_config_values(mutate):
    event = valid_event("SESSION_START")
    mutate(event["config"])
    assert validate_event(event) == INVALID_FIELD


@pytest.mark.parametrize("value", ["rules", 42, ["x"], True])
def test_bad_rules_update_rules(value):
    event = valid_event("RULES_UPDATE")
    event["rules"] = value
    assert validate_event(event) == INVALID_FIELD


# ---------------------------------------------------------------------------
# UNKNOWN_ACCOUNT (validate_accounts, PS 8.4)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "event_type", ["TRANSFER", "MFS_CASHOUT", "CARD_TXN", "BILL_PAY", "SALARY_CREDIT", "REMITTANCE_IN"]
)
def test_unknown_money_account(event_type):
    event = valid_event(event_type)
    event["account_id"] = "A-999"
    assert validate_event(event) is None  # statelessly fine...
    assert validate_accounts(event, ACCOUNT_IDS) == UNKNOWN_ACCOUNT  # ...statefully not


@pytest.mark.parametrize(
    "event_type", ["TRANSFER", "MFS_CASHOUT", "CARD_TXN", "BILL_PAY", "SALARY_CREDIT", "REMITTANCE_IN"]
)
def test_known_money_account(event_type):
    event = valid_event(event_type)
    assert validate_accounts(event, ACCOUNT_IDS) is None


def test_internal_transfer_payee_must_be_known():
    event = valid_event("TRANSFER")
    event["rail"] = "INTERNAL"
    event["counterparty"]["account_id"] = "A-200"
    assert validate_accounts(event, ACCOUNT_IDS) is None
    event["counterparty"]["account_id"] = "A-999"
    assert validate_accounts(event, ACCOUNT_IDS) == UNKNOWN_ACCOUNT
    # An X- payee on an INTERNAL rail is not one of the night's accounts.
    event["counterparty"]["account_id"] = "X-771"
    assert validate_accounts(event, ACCOUNT_IDS) == UNKNOWN_ACCOUNT


@pytest.mark.parametrize("rail", ["NPSB", "BEFTN", "RTGS"])
def test_non_internal_payee_is_not_checked(rail):
    event = valid_event("TRANSFER")
    event["rail"] = rail
    event["counterparty"]["account_id"] = "X-771"
    assert validate_accounts(event, ACCOUNT_IDS) is None
    # Even an unknown A- payee is not checked off-INTERNAL.
    event["counterparty"]["account_id"] = "A-999"
    assert validate_accounts(event, ACCOUNT_IDS) is None


def test_unknown_account_checked_after_sender_account():
    event = valid_event("TRANSFER")
    event["rail"] = "INTERNAL"
    event["account_id"] = "A-999"
    event["counterparty"]["account_id"] = "A-888"
    assert validate_accounts(event, ACCOUNT_IDS) == UNKNOWN_ACCOUNT


@pytest.mark.parametrize(
    "event_type", ["LOGIN", "SIM_SWAP", "SESSION_START", "SESSION_END", "ANALYST_VERDICT", "RULES_UPDATE"]
)
def test_non_money_events_skip_account_check(event_type):
    event = valid_event(event_type)
    event["account_id"] = "A-999"  # extraneous on non-money types
    assert validate_accounts(event, ACCOUNT_IDS) is None
    assert validate_accounts(event, set()) is None


def test_validate_accounts_tolerates_junk_input():
    assert validate_accounts(None, ACCOUNT_IDS) is None
    assert validate_accounts(["TRANSFER"], ACCOUNT_IDS) is None
    assert validate_accounts({}, ACCOUNT_IDS) is None


# ---------------------------------------------------------------------------
# raw_path vs fact_path (Rule Language 1.5): null vs absent vs ""
# ---------------------------------------------------------------------------


def test_raw_path_preserves_null_fact_path_does_not():
    obj = {"counterparty": {"first_seen": None, "name": "Rakib"}}
    assert raw_path(obj, "counterparty.first_seen") is None
    assert fact_path(obj, "counterparty.first_seen") is MISSING
    assert raw_path(obj, "counterparty.name") == "Rakib"
    assert fact_path(obj, "counterparty.name") == "Rakib"


def test_absent_path_is_missing_in_both():
    obj = {"counterparty": {"name": "Rakib"}}
    assert raw_path(obj, "counterparty.first_seen") is MISSING
    assert fact_path(obj, "counterparty.first_seen") is MISSING
    assert raw_path(obj, "nope") is MISSING
    assert raw_path(obj, "nope.deeper.still") is MISSING
    assert raw_path(None, "a.b") is MISSING
    assert raw_path("text", "a") is MISSING


def test_empty_string_is_present_in_both():
    obj = {"memo": "", "counterparty": {"name": ""}}
    assert raw_path(obj, "memo") == ""
    assert fact_path(obj, "memo") == ""
    assert fact_path(obj, "counterparty.name") == ""
    assert not is_missing(fact_path(obj, "memo"))


def test_falsy_but_present_values_are_present():
    obj = {"zero": 0, "flag": False, "nested": {"n": 0}}
    assert fact_path(obj, "zero") == 0
    assert fact_path(obj, "flag") is False
    assert fact_path(obj, "nested.n") == 0
    assert not is_missing(fact_path(obj, "zero"))
    assert not is_missing(fact_path(obj, "flag"))


def test_null_intermediate_makes_deeper_path_missing():
    obj = {"a": None}
    assert raw_path(obj, "a") is None
    assert raw_path(obj, "a.b") is MISSING
    assert fact_path(obj, "a.b") is MISSING
    obj = {"a": {"b": None}}
    assert raw_path(obj, "a.b") is None
    assert fact_path(obj, "a.b") is MISSING


def test_arrays_cannot_be_addressed():
    obj = {"a": [10, 20], "b": {"c": [1]}}
    assert raw_path(obj, "a.0") is MISSING
    assert fact_path(obj, "b.c.0") is MISSING
    assert raw_path(obj, "b.c") == [1]


def test_missing_is_a_singleton():
    assert raw_path({}, "x") is MISSING
    assert raw_path({}, "y") is MISSING
    assert fact_path({}, "x") is MISSING
    assert is_missing(MISSING) is True
    assert is_missing(None) is False
    assert is_missing("") is False
    assert is_missing(0) is False
    assert repr(MISSING) == "MISSING"
    assert bool(MISSING) is False


# ---------------------------------------------------------------------------
# models.py contracts
# ---------------------------------------------------------------------------


def test_ack_body_is_exact_and_fresh():
    assert ack_body() == {
        "decision": "ACK",
        "reason_codes": ["NONE"],
        "matched_rules": [],
        "actions": [],
    }
    first, second = ack_body(), ack_body()
    first["reason_codes"].append("X")
    first["matched_rules"].append("R-1")
    assert second == {
        "decision": "ACK",
        "reason_codes": ["NONE"],
        "matched_rules": [],
        "actions": [],
    }


def test_error_body():
    assert error_body("MISSING_FIELD") == {"error": "MISSING_FIELD"}
    assert error_body("UNKNOWN_ACCOUNT") == {"error": "UNKNOWN_ACCOUNT"}


def test_account_state_defaults_are_independent():
    acct = AccountState("A-1", "C-1", 100, 90, 80)
    assert (acct.opening, acct.ledger, acct.available) == (100, 90, 80)
    assert acct.frozen is False
    assert acct.open_holds == {} and acct.hold_meta == {}
    acct.open_holds[3] = 50
    assert AccountState("A-2", "C-2").open_holds == {}


def test_hold_meta_and_stored_response():
    meta = HoldMeta(7, TS, 23, True, "A-200", "A-200")
    assert (meta.seq, meta.ts, meta.hour, meta.internal) == (7, TS, 23, True)
    assert meta.receiver_account == "A-200" and meta.payee == "A-200"
    stored = StoredResponse(200, ack_body(), "fp-1")
    assert stored.status == 200 and stored.payload_fp == "fp-1"
    assert stored.body["decision"] == "ACK"


def test_ordering_state_defaults():
    ordering = OrderingState()
    assert ordering.next_seq == 1
    assert ordering.buffer == {} and ordering.stored == {}
    assert ordering.gave_up == set() and ordering.in_progress == set()
    assert ordering.gap_task is None
    ordering.buffer[2] = {"seq": 2}
    assert OrderingState().buffer == {}


# ---------------------------------------------------------------------------
# sessions.py contracts
# ---------------------------------------------------------------------------


def test_session_builds_accounts_from_config():
    session = Session("S-014", copy.deepcopy(CONFIG))
    assert session.session_id == "S-014"
    assert session.config["night_start"] == CONFIG["night_start"]
    assert set(session.accounts) == ACCOUNT_IDS
    acct = session.accounts["A-113"]
    assert acct.customer_id == "C-113"
    assert (acct.opening, acct.ledger, acct.available) == (80000, 80000, 80000)
    assert acct.frozen is False
    assert session.customer_to_account == {"C-113": "A-113", "C-200": "A-200"}
    assert session.ruleset == RULESET
    assert session.default_outcome == {"decision": "APPROVE", "reason": "NONE"}
    assert session.history == [] and session.beneficiary_adds == []
    assert session.confirmed_fraud == set()
    assert session.capacity == {}
    assert session.ordering.next_seq == 1
    assert session.ended is False


def test_session_without_config_or_rules():
    session = Session("S-empty", None)
    assert session.accounts == {}
    assert session.ruleset is None
    assert session.default_outcome is None
    bare = Session("S-bare", {"accounts": []})
    assert bare.ruleset is None and bare.default_outcome is None


def test_session_lock_and_condition_share_the_lock():
    session = Session("S-lock", copy.deepcopy(CONFIG))

    async def exercise() -> bool:
        async with session.cond:
            assert session.lock.locked()
            session.cond.notify_all()
            return True

    assert asyncio.run(exercise()) is True
    assert isinstance(session.lock, asyncio.Lock)
    assert isinstance(session.cond, asyncio.Condition)


def test_registry_create_get_len_and_no_eviction():
    registry = SessionRegistry()
    assert len(registry) == 0
    assert registry.get("missing") is None
    first = registry.create("S-1", copy.deepcopy(CONFIG))
    assert registry.get("S-1") is first
    assert len(registry) == 1
    for i in range(50):
        registry.create(f"S-{i + 2}", copy.deepcopy(CONFIG))
    assert len(registry) == 51
    assert registry.get("S-1") is first  # nothing was evicted


def test_registry_create_is_idempotent_for_existing_session():
    registry = SessionRegistry()
    first = registry.create("S-1", copy.deepcopy(CONFIG))
    first.history.append(valid_event("LOGIN"))
    again = registry.create("S-1", copy.deepcopy(CONFIG))
    assert again is first
    assert len(again.history) == 1
    assert len(registry) == 1
