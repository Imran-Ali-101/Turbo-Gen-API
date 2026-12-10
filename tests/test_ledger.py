import pytest

from ledger import (
    account,
    apply_verdict,
    capacity_available,
    capture,
    consume_capacity,
    credit,
    debit,
    freeze,
    hour_key,
    is_internal,
    release,
    reserve,
)
from models import StoredResponse
from sessions import Session


def make_session():
    config = {
        "night_start": "2026-12-10T22:00:00+06:00",
        "night_end": "2026-12-11T06:00:00+06:00",
        "hold_capacity_per_hour": 2,
        "gap_timeout_ms": 1500,
        "accounts": [
            {"account_id": "A-1", "customer_id": "C-1", "balance": 1000},
            {"account_id": "A-2", "customer_id": "C-2", "balance": 500},
        ],
        "rules": {"version": "v1", "default": {"decision": "APPROVE", "reason": "NONE"}, "rules": []},
    }
    return Session("S-1", config)


def test_credit_debit_reserve_release_capture_arithmetic():
    s = make_session()
    a1 = account(s, "A-1")
    assert (a1.opening, a1.ledger, a1.available) == (1000, 1000, 1000)

    credit(s, "A-1", 200)
    assert (a1.ledger, a1.available) == (1200, 1200)

    debit(s, "A-1", 300)
    assert (a1.ledger, a1.available) == (900, 900)

    # Reserve (HOLD): available down, ledger unchanged.
    reserve(s, "A-1", 10, 400, {"ts": "2026-12-10T22:01:00+06:00", "hour": 22, "internal": False, "receiver": None, "payee": "X-9"})
    assert (a1.ledger, a1.available) == (900, 500)
    assert a1.open_holds[10] == 400
    assert a1.hold_meta[10]["payee"] == "X-9"

    # Release (FRAUD): available back up, ledger unchanged.
    release(s, "A-1", 10)
    assert (a1.ledger, a1.available) == (900, 900)
    assert 10 not in a1.open_holds
    assert 10 not in a1.hold_meta

    # Reserve then capture (LEGIT): ledger down, available unchanged.
    reserve(s, "A-1", 11, 200, {"ts": "2026-12-10T22:02:00+06:00", "hour": 22, "internal": False, "receiver": None, "payee": "X-9"})
    assert (a1.ledger, a1.available) == (900, 700)
    capture(s, "A-1", 11)
    assert (a1.ledger, a1.available) == (700, 700)
    assert 11 not in a1.open_holds


def test_available_vs_ledger_with_open_hold():
    s = make_session()
    a1 = account(s, "A-1")
    reserve(s, "A-1", 1, 600, {"ts": "2026-12-10T22:01:00+06:00", "hour": 22, "internal": False, "receiver": None, "payee": "X-1"})
    # available reflects hold; ledger does not
    assert a1.available == 400
    assert a1.ledger == 1000
    # another hold reduces available further
    reserve(s, "A-1", 2, 100, {"ts": "2026-12-10T22:01:30+06:00", "hour": 22, "internal": False, "receiver": None, "payee": "X-2"})
    assert a1.available == 300
    assert a1.ledger == 1000


def test_capacity_per_hour_and_across_dates():
    s = make_session()  # hold_capacity_per_hour = 2
    ts1 = "2026-12-10T22:05:00+06:00"
    ts2 = "2026-12-10T22:59:00+06:00"
    ts_next_hour = "2026-12-10T23:00:00+06:00"
    ts_next_day_same_hour = "2026-12-11T22:10:00+06:00"

    assert hour_key(ts1) == ("2026-12-10", 22)
    assert hour_key(ts_next_day_same_hour) == ("2026-12-11", 22)

    assert capacity_available(s, ts1) is True
    consume_capacity(s, ts1)
    assert capacity_available(s, ts2) is True
    consume_capacity(s, ts2)
    # same hour exhausted
    assert capacity_available(s, ts2) is False

    # next hour same day has fresh capacity
    assert capacity_available(s, ts_next_hour) is True

    # same hour on a different date has fresh capacity
    assert capacity_available(s, ts_next_day_same_hour) is True
    consume_capacity(s, ts_next_day_same_hour)
    assert capacity_available(s, ts_next_day_same_hour) is True
    consume_capacity(s, ts_next_day_same_hour)
    assert capacity_available(s, ts_next_day_same_hour) is False


def test_verdict_fraud_releases_legit_captures_and_internal_legit_credits_receiver():
    s = make_session()
    # Original TRANSFER (INTERNAL) that was put on HOLD.
    original = {
        "session_id": "S-1", "seq": 5, "type": "TRANSFER",
        "ts": "2026-12-10T22:10:00+06:00", "received_at": "2026-12-10T22:10:01+06:00",
        "account_id": "A-1", "amount": 300, "rail": "INTERNAL",
        "counterparty": {"account_id": "A-2", "bank": "Byte City", "name": "Sam", "first_seen": None},
    }
    s.history.append(original)
    s.ordering.stored[5] = StoredResponse(status=200, body={"decision": "HOLD", "reason_codes": ["R1"], "matched_rules": ["R1"], "actions": [], "balance_after": 700, "facts": {}, "explanation": "x"}, payload_fp="fp")
    reserve(s, "A-1", 5, 300, {"ts": original["ts"], "hour": 22, "internal": True, "receiver": "A-2", "payee": "A-2"})
    assert account(s, "A-1").available == 700
    assert account(s, "A-2").available == 500

    # LEGIT verdict: capture from sender and credit receiver.
    apply_verdict(s, {"type": "ANALYST_VERDICT", "ref_seq": 5, "verdict": "LEGIT"})
    assert account(s, "A-1").ledger == 700
    assert account(s, "A-1").available == 700
    assert 5 not in account(s, "A-1").open_holds
    assert account(s, "A-2").ledger == 800
    assert account(s, "A-2").available == 800

    # Now a FRAUD case.
    original2 = {
        "session_id": "S-1", "seq": 6, "type": "TRANSFER",
        "ts": "2026-12-10T22:11:00+06:00", "received_at": "2026-12-10T22:11:01+06:00",
        "account_id": "A-1", "amount": 100, "rail": "NPSB",
        "counterparty": {"account_id": "X-9", "bank": "Other", "name": "Bad", "first_seen": None},
    }
    s.history.append(original2)
    s.ordering.stored[6] = StoredResponse(status=200, body={"decision": "HOLD", "reason_codes": ["R2"], "matched_rules": ["R2"], "actions": [], "balance_after": 600, "facts": {}, "explanation": "x"}, payload_fp="fp2")
    reserve(s, "A-1", 6, 100, {"ts": original2["ts"], "hour": 22, "internal": False, "receiver": None, "payee": "X-9"})
    assert account(s, "A-1").available == 600

    apply_verdict(s, {"type": "ANALYST_VERDICT", "ref_seq": 6, "verdict": "FRAUD"})
    assert account(s, "A-1").ledger == 700  # unchanged by release
    assert account(s, "A-1").available == 700
    assert 6 not in account(s, "A-1").open_holds


def test_verdict_on_approve_given_up_future_repeated_is_noop():
    s = make_session()
    # APPROVEd transfer (no hold).
    approved = {
        "session_id": "S-1", "seq": 2, "type": "TRANSFER",
        "ts": "2026-12-10T22:10:00+06:00", "received_at": "2026-12-10T22:10:01+06:00",
        "account_id": "A-1", "amount": 100, "rail": "NPSB",
        "counterparty": {"account_id": "X-1", "bank": "Other", "name": "Ok", "first_seen": None},
    }
    s.history.append(approved)
    s.ordering.stored[2] = StoredResponse(status=200, body={"decision": "APPROVE", "reason_codes": ["NONE"], "matched_rules": [], "actions": [], "balance_after": 900, "facts": {}, "explanation": "x"}, payload_fp="fp")
    # A HOLD that will be given up (no stored response / not held open) - simulate by no hold.
    # Also a future ref (not in history).
    before = (account(s, "A-1").ledger, account(s, "A-1").available, account(s, "A-2").ledger, account(s, "A-2").available)

    # Verdict on APPROVE: no money effect.
    apply_verdict(s, {"type": "ANALYST_VERDICT", "ref_seq": 2, "verdict": "FRAUD"})
    assert (account(s, "A-1").ledger, account(s, "A-1").available, account(s, "A-2").ledger, account(s, "A-2").available) == before

    # Verdict on future seq (not in history): no-op.
    apply_verdict(s, {"type": "ANALYST_VERDICT", "ref_seq": 999, "verdict": "LEGIT"})
    assert (account(s, "A-1").ledger, account(s, "A-1").available, account(s, "A-2").ledger, account(s, "A-2").available) == before

    # Given-up/hold not open: stored HOLD but no open hold.
    given_up = {
        "session_id": "S-1", "seq": 3, "type": "TRANSFER",
        "ts": "2026-12-10T22:11:00+06:00", "received_at": "2026-12-10T22:11:01+06:00",
        "account_id": "A-1", "amount": 50, "rail": "NPSB",
        "counterparty": {"account_id": "X-2", "bank": "Other", "name": "X", "first_seen": None},
    }
    s.history.append(given_up)
    s.ordering.stored[3] = StoredResponse(status=200, body={"decision": "HOLD", "reason_codes": ["R"], "matched_rules": ["R"], "actions": [], "balance_after": 950, "facts": {}, "explanation": "x"}, payload_fp="fp3")
    # no open_holds entry for seq 3
    apply_verdict(s, {"type": "ANALYST_VERDICT", "ref_seq": 3, "verdict": "FRAUD"})
    assert (account(s, "A-1").ledger, account(s, "A-1").available) == before[:2]

    # Repeated verdict: apply a real hold, resolve it, then repeat.
    orig = {
        "session_id": "S-1", "seq": 4, "type": "TRANSFER",
        "ts": "2026-12-10T22:12:00+06:00", "received_at": "2026-12-10T22:12:01+06:00",
        "account_id": "A-1", "amount": 100, "rail": "NPSB",
        "counterparty": {"account_id": "X-3", "bank": "Other", "name": "Y", "first_seen": None},
    }
    s.history.append(orig)
    s.ordering.stored[4] = StoredResponse(status=200, body={"decision": "HOLD", "reason_codes": ["R"], "matched_rules": ["R"], "actions": [], "balance_after": 900, "facts": {}, "explanation": "x"}, payload_fp="fp4")
    reserve(s, "A-1", 4, 100, {"ts": orig["ts"], "hour": 22, "internal": False, "receiver": None, "payee": "X-3"})
    apply_verdict(s, {"type": "ANALYST_VERDICT", "ref_seq": 4, "verdict": "LEGIT"})
    after_legit = (account(s, "A-1").ledger, account(s, "A-1").available)
    # repeated LEGIT
    apply_verdict(s, {"type": "ANALYST_VERDICT", "ref_seq": 4, "verdict": "LEGIT"})
    assert (account(s, "A-1").ledger, account(s, "A-1").available) == after_legit
    # repeated FRAUD after LEGIT also no money change
    apply_verdict(s, {"type": "ANALYST_VERDICT", "ref_seq": 4, "verdict": "FRAUD"})
    assert (account(s, "A-1").ledger, account(s, "A-1").available) == after_legit


def test_fraud_marks_payee_and_freeze():
    s = make_session()
    original = {
        "session_id": "S-1", "seq": 7, "type": "TRANSFER",
        "ts": "2026-12-10T22:20:00+06:00", "received_at": "2026-12-10T22:20:01+06:00",
        "account_id": "A-1", "amount": 100, "rail": "NPSB",
        "counterparty": {"account_id": "X-BAD", "bank": "Other", "name": "Bad", "first_seen": None},
    }
    s.history.append(original)
    # Even if decision was APPROVE, FRAUD verdict marks payee.
    s.ordering.stored[7] = StoredResponse(status=200, body={"decision": "APPROVE", "reason_codes": ["NONE"], "matched_rules": [], "actions": [], "balance_after": 900, "facts": {}, "explanation": "x"}, payload_fp="fp7")
    assert "X-BAD" not in s.confirmed_fraud
    apply_verdict(s, {"type": "ANALYST_VERDICT", "ref_seq": 7, "verdict": "FRAUD"})
    assert "X-BAD" in s.confirmed_fraud
    # Repeating doesn't break anything.
    apply_verdict(s, {"type": "ANALYST_VERDICT", "ref_seq": 7, "verdict": "FRAUD"})
    assert "X-BAD" in s.confirmed_fraud

    # Freeze.
    assert account(s, "A-1").frozen is False
    freeze(s, "A-1")
    assert account(s, "A-1").frozen is True
    # freeze unknown account is no-op
    freeze(s, "A-NOPE")


def test_is_internal():
    assert is_internal({"rail": "INTERNAL"}) is True
    assert is_internal({"rail": "NPSB"}) is False
    assert is_internal({}) is False
