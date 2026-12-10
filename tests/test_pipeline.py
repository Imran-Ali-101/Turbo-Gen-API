import pytest

import pipeline
from pipeline import apply_ruleset, handle_money_event, process_event
from sessions import Session


def make_session(hold_capacity_per_hour=1):
    config = {
        "night_start": "2026-12-10T22:00:00+06:00",
        "night_end": "2026-12-11T06:00:00+06:00",
        "hold_capacity_per_hour": hold_capacity_per_hour,
        "gap_timeout_ms": 1500,
        "accounts": [
            {"account_id": "A-1", "customer_id": "C-1", "balance": 1000},
            {"account_id": "A-2", "customer_id": "C-2", "balance": 500},
        ],
        "rules": None,
    }
    return Session("S-1", config)


def money_event(seq, etype="TRANSFER", amount=100, rail="NPSB", account_id="A-1", counterparty=None, ts="2026-12-10T22:10:00+06:00"):
    ev = {
        "session_id": "S-1",
        "seq": seq,
        "type": etype,
        "ts": ts,
        "received_at": ts,
        "customer": {"id": "C-1" if account_id == "A-1" else "C-2", "segment": "SALARIED", "age_band": "26-35", "account_age_days": 100, "last_active_days": 1, "avg_monthly_out": 1000, "home_geo": "Dhaka"},
        "account_id": account_id,
        "amount": amount,
    }
    if etype == "TRANSFER":
        ev["rail"] = rail
        ev["device_id"] = "D-1"
        ev["geo"] = "Dhaka"
        ev["counterparty"] = counterparty or {"account_id": "X-9", "bank": "Other", "name": "Payee", "first_seen": None}
    elif etype == "SALARY_CREDIT":
        ev["source"] = "Employer"
    elif etype == "REMITTANCE_IN":
        ev["source_country"] = "US"
    return ev


def test_money_in_into_frozen_account(monkeypatch):
    s = make_session()
    s.accounts["A-1"].frozen = True
    # Even frozen, money-in credits.
    ev = money_event(1, etype="SALARY_CREDIT", amount=200)
    status, body = process_event(s, ev)
    assert status == 200
    assert body["decision"] == "APPROVE"
    assert body["reason_codes"] == ["NONE"]
    assert body["matched_rules"] == []
    assert body["actions"] == []
    assert body["balance_after"] == 1200
    assert "explanation" in body
    assert "facts" not in body  # money-in, no rules
    # account was credited despite freeze
    assert s.accounts["A-1"].available == 1200
    assert s.accounts["A-1"].ledger == 1200
    assert s.accounts["A-1"].frozen is True


def test_frozen_decline(monkeypatch):
    s = make_session()
    s.accounts["A-1"].frozen = True
    ev = money_event(1, etype="TRANSFER", amount=100)
    status, body = process_event(s, ev)
    assert status == 200
    assert body["decision"] == "DECLINE"
    assert body["reason_codes"] == ["ACCOUNT_FROZEN"]
    assert body["matched_rules"] == []
    assert body["actions"] == []
    assert body["balance_after"] == 1000
    assert "explanation" in body
    assert "facts" not in body  # step 2, no rules
    assert s.accounts["A-1"].available == 1000


def test_insufficient_funds_with_open_hold(monkeypatch):
    s = make_session()
    # Open hold reduces available.
    from ledger import reserve
    reserve(s, "A-1", 99, 700, {"ts": "2026-12-10T22:00:00+06:00", "hour": 22, "internal": False, "receiver": None, "payee": "X-1"})
    assert s.accounts["A-1"].available == 300
    assert s.accounts["A-1"].ledger == 1000

    ev = money_event(2, etype="TRANSFER", amount=400)
    status, body = process_event(s, ev)
    assert body["decision"] == "DECLINE"
    assert body["reason_codes"] == ["INSUFFICIENT_FUNDS"]
    assert body["matched_rules"] == []
    assert body["actions"] == []
    assert body["balance_after"] == 300
    assert "facts" not in body
    assert s.accounts["A-1"].available == 300


def test_hold_then_capacity_exceeded_same_hour(monkeypatch):
    s = make_session(hold_capacity_per_hour=1)
    # Hook returns HOLD.
    def fake_eval(session, event):
        return {"decision": "HOLD", "reason_codes": ["RISKY"], "matched_rules": ["R1"], "facts": {"x": 1}}
    monkeypatch.setattr(pipeline, "evaluate_hook", fake_eval)
    apply_ruleset(s, {"version": "v1", "default": {"decision": "APPROVE", "reason": "NONE"}, "rules": []}, {"decision": "APPROVE", "reason": "NONE"})

    ev1 = money_event(1, amount=100, ts="2026-12-10T22:10:00+06:00")
    status, body1 = process_event(s, ev1)
    assert body1["decision"] == "HOLD"
    assert body1["reason_codes"] == ["RISKY"]
    assert body1["matched_rules"] == ["R1"]
    assert body1["balance_after"] == 900  # 1000 - 100 hold
    assert body1["facts"] == {"x": 1}
    assert 1 in s.accounts["A-1"].open_holds

    # Second hold in same hour: capacity exceeded -> APPROVE (per spec), no hold consumed.
    ev2 = money_event(2, amount=100, ts="2026-12-10T22:20:00+06:00")
    status, body2 = process_event(s, ev2)
    assert body2["decision"] == "APPROVE"
    assert body2["reason_codes"] == ["HOLD_CAPACITY_EXCEEDED"]
    assert body2["matched_rules"] == ["R1"]  # unchanged
    assert body2["balance_after"] == 800  # approved debit applied
    assert body2["facts"] == {"x": 1}
    assert 2 not in s.accounts["A-1"].open_holds
    # capacity was not consumed for the exceeded one (only the first consumed it)
    assert s.capacity.get(("2026-12-10", 22)) == 1


def test_decline_freeze_sets_actions_and_freezes(monkeypatch):
    s = make_session()
    # Use compiled-style ruleset so fallback freeze detection works.
    ruleset = {
        "version": "v1",
        "default": {"decision": "APPROVE", "reason": "NONE"},
        "rules": [
            {"id": "FR1", "when": {}, "then": {"decision": "DECLINE", "reason": "FRAUD_RING", "freeze": True}, "stop": True}
        ],
    }
    apply_ruleset(s, ruleset, {"decision": "APPROVE", "reason": "NONE"})

    def fake_eval(session, event):
        return {"decision": "DECLINE", "reason_codes": ["FRAUD_RING"], "matched_rules": ["FR1"], "facts": {"score": 99}}
    monkeypatch.setattr(pipeline, "evaluate_hook", fake_eval)

    ev = money_event(1, amount=100)
    status, body = process_event(s, ev)
    assert body["decision"] == "DECLINE"
    assert body["reason_codes"] == ["FRAUD_RING"]
    assert body["matched_rules"] == ["FR1"]
    assert body["actions"] == [{"type": "FREEZE", "account_id": "A-1"}]
    assert body["balance_after"] == 1000
    assert body["facts"] == {"score": 99}
    assert s.accounts["A-1"].frozen is True
    assert s.accounts["A-1"].available == 1000


def test_internal_approve_credits_receiver(monkeypatch):
    s = make_session()
    def fake_eval(session, event):
        return {"decision": "APPROVE", "reason_codes": ["NONE"], "matched_rules": [], "facts": {}}
    monkeypatch.setattr(pipeline, "evaluate_hook", fake_eval)
    apply_ruleset(s, {"version": "v1", "default": {"decision": "APPROVE", "reason": "NONE"}, "rules": []}, {"decision": "APPROVE", "reason": "NONE"})

    ev = money_event(1, etype="TRANSFER", amount=200, rail="INTERNAL", account_id="A-1",
                     counterparty={"account_id": "A-2", "bank": "Byte City", "name": "Recv", "first_seen": None})
    status, body = process_event(s, ev)
    assert body["decision"] == "APPROVE"
    assert body["balance_after"] == 800
    assert s.accounts["A-1"].available == 800
    assert s.accounts["A-1"].ledger == 800
    # Receiver credited immediately on APPROVE.
    assert s.accounts["A-2"].available == 700
    assert s.accounts["A-2"].ledger == 700


def test_internal_hold_then_legit_verdict_credits_receiver(monkeypatch):
    s = make_session(hold_capacity_per_hour=5)
    def fake_eval(session, event):
        return {"decision": "HOLD", "reason_codes": ["CHECK"], "matched_rules": ["H1"], "facts": {"k": "v"}}
    monkeypatch.setattr(pipeline, "evaluate_hook", fake_eval)
    apply_ruleset(s, {"version": "v1", "default": {"decision": "APPROVE", "reason": "NONE"}, "rules": []}, {"decision": "APPROVE", "reason": "NONE"})

    ev = money_event(1, etype="TRANSFER", amount=200, rail="INTERNAL", account_id="A-1",
                     counterparty={"account_id": "A-2", "bank": "Byte City", "name": "Recv", "first_seen": None})
    status, body = process_event(s, ev)
    # Ordering layer stores the response for duplicate replay/verdict lookup.
    from models import StoredResponse
    s.ordering.stored[1] = StoredResponse(status=status, body=body, payload_fp="fp1")
    assert body["decision"] == "HOLD"
    assert body["balance_after"] == 800
    # Hold reserved: sender available down, receiver NOT credited yet.
    assert s.accounts["A-1"].available == 800
    assert s.accounts["A-1"].ledger == 1000
    assert s.accounts["A-2"].available == 500
    assert s.accounts["A-2"].ledger == 500

    # LEGIT verdict -> capture sender and credit receiver.
    verdict = {"session_id": "S-1", "seq": 2, "type": "ANALYST_VERDICT", "ts": "2026-12-10T22:15:00+06:00", "received_at": "2026-12-10T22:15:01+06:00", "ref_seq": 1, "verdict": "LEGIT"}
    status2, body2 = process_event(s, verdict)
    assert status2 == 200
    assert body2 == {"decision": "ACK", "reason_codes": ["NONE"], "matched_rules": [], "actions": []}
    assert s.accounts["A-1"].available == 800
    assert s.accounts["A-1"].ledger == 800
    assert s.accounts["A-2"].available == 700
    assert s.accounts["A-2"].ledger == 700


def test_facts_only_on_step4_events_and_ack_shape(monkeypatch):
    s = make_session()
    # Step 4 evaluator.
    def fake_eval(session, event):
        return {"decision": "APPROVE", "reason_codes": ["NONE"], "matched_rules": [], "facts": {}}
    monkeypatch.setattr(pipeline, "evaluate_hook", fake_eval)
    apply_ruleset(s, {"version": "v1", "default": {"decision": "APPROVE", "reason": "NONE"}, "rules": []}, {"decision": "APPROVE", "reason": "NONE"})

    # Money-in: no facts.
    _, b_in = process_event(s, money_event(1, etype="SALARY_CREDIT", amount=50))
    assert "facts" not in b_in
    assert "balance_after" in b_in
    assert "explanation" in b_in

    # Frozen decline (step 2): no facts.
    s.accounts["A-1"].frozen = True
    _, b_frozen = process_event(s, money_event(2, etype="TRANSFER", amount=10))
    assert b_frozen["reason_codes"] == ["ACCOUNT_FROZEN"]
    assert "facts" not in b_frozen

    # Unfreeze for insufficient funds test.
    s.accounts["A-1"].frozen = False
    # Drain available via a hold.
    from ledger import reserve
    reserve(s, "A-1", 77, 2000, {"ts": "2026-12-10T22:00:00+06:00", "hour": 22, "internal": False, "receiver": None, "payee": "X"})
    _, b_ins = process_event(s, money_event(3, etype="TRANSFER", amount=10))
    assert b_ins["reason_codes"] == ["INSUFFICIENT_FUNDS"]
    assert "facts" not in b_ins

    # Step 4 event: facts present.
    s2 = make_session()
    monkeypatch.setattr(pipeline, "evaluate_hook", fake_eval)
    apply_ruleset(s2, {"version": "v1", "default": {"decision": "APPROVE", "reason": "NONE"}, "rules": []}, {"decision": "APPROVE", "reason": "NONE"})
    _, b_ok = process_event(s2, money_event(1, etype="TRANSFER", amount=10))
    assert "facts" in b_ok
    assert b_ok["facts"] == {}

    # Non-money ACK shape exact.
    _, b_ack = process_event(s2, {"session_id": "S-1", "seq": 2, "type": "LOGIN", "ts": "2026-12-10T22:10:00+06:00", "received_at": "2026-12-10T22:10:00+06:00", "customer": {}, "device_id": "D1", "geo": "Dhaka", "success": True})
    assert b_ack == {"decision": "ACK", "reason_codes": ["NONE"], "matched_rules": [], "actions": []}

    # SESSION_END sets ended and ACK.
    _, b_end = process_event(s2, {"session_id": "S-1", "seq": 3, "type": "SESSION_END", "ts": "2026-12-10T22:11:00+06:00", "received_at": "2026-12-10T22:11:00+06:00"})
    assert b_end == {"decision": "ACK", "reason_codes": ["NONE"], "matched_rules": [], "actions": []}
    assert s2.ended is True


def test_history_appended_once_and_beneficiary_add(monkeypatch):
    s = make_session()
    def fake_eval(session, event):
        return {"decision": "APPROVE", "reason_codes": ["NONE"], "matched_rules": [], "facts": {}}
    monkeypatch.setattr(pipeline, "evaluate_hook", fake_eval)
    apply_ruleset(s, {"version": "v1", "default": {"decision": "APPROVE", "reason": "NONE"}, "rules": []}, {"decision": "APPROVE", "reason": "NONE"})

    ev1 = money_event(1, etype="TRANSFER", amount=10)
    process_event(s, ev1)
    assert len(s.history) == 1
    assert s.history[0]["seq"] == 1

    ev2 = {"session_id": "S-1", "seq": 2, "type": "BENEFICIARY_ADD", "ts": "2026-12-10T22:11:00+06:00", "received_at": "2026-12-10T22:11:00+06:00", "customer": {"id": "C-1"}, "beneficiary": {"account_id": "X-1", "bank": "B", "name": "N"}}
    _, body = process_event(s, ev2)
    assert body == {"decision": "ACK", "reason_codes": ["NONE"], "matched_rules": [], "actions": []}
    assert len(s.history) == 2
    assert len(s.beneficiary_adds) == 1
    assert s.beneficiary_adds[0]["seq"] == 2

    # Another non-beneficiary event does not grow beneficiary_adds.
    ev3 = {"session_id": "S-1", "seq": 3, "type": "LOGIN", "ts": "2026-12-10T22:12:00+06:00", "received_at": "2026-12-10T22:12:00+06:00", "customer": {"id": "C-1"}, "device_id": "D1", "geo": "Dhaka", "success": True}
    process_event(s, ev3)
    assert len(s.history) == 3
    assert len(s.beneficiary_adds) == 1


def test_attr_style_eval_result_dataclass(monkeypatch):
    """Evaluator may return an EvalResult dataclass (attr-style), not a dict."""
    from dataclasses import dataclass

    @dataclass
    class FakeEvalResult:
        decision: str
        reason_codes: list
        matched_rules: list
        facts: dict

    # 1) DECLINE + freeze via compiled ruleset lookup (no freeze details on result).
    s = make_session()
    ruleset = {
        "version": "v1",
        "default": {"decision": "APPROVE", "reason": "NONE"},
        "rules": [
            {"id": "FRZ1", "when": {}, "then": {"decision": "DECLINE", "reason": "RISK", "freeze": True}, "stop": True}
        ],
    }
    apply_ruleset(s, ruleset, {"decision": "APPROVE", "reason": "NONE"})

    def fake_decline(session, event):
        return FakeEvalResult(decision="DECLINE", reason_codes=["RISK"], matched_rules=["FRZ1"], facts={"score": 10})

    monkeypatch.setattr(pipeline, "evaluate_hook", fake_decline)
    status, body = process_event(s, money_event(1, amount=100))
    assert status == 200
    assert body["decision"] == "DECLINE"
    assert body["reason_codes"] == ["RISK"]
    assert body["matched_rules"] == ["FRZ1"]
    assert body["facts"] == {"score": 10}
    assert body["actions"] == [{"type": "FREEZE", "account_id": "A-1"}]
    assert s.accounts["A-1"].frozen is True
    assert body["balance_after"] == 1000

    # 2) HOLD that hits capacity on the 2nd event in the same hour.
    s2 = make_session(hold_capacity_per_hour=1)
    apply_ruleset(s2, {"version": "v1", "default": {"decision": "APPROVE", "reason": "NONE"}, "rules": []},
                  {"decision": "APPROVE", "reason": "NONE"})

    def fake_hold(session, event):
        return FakeEvalResult(decision="HOLD", reason_codes=["REVIEW"], matched_rules=["H1"], facts={"flag": True})

    monkeypatch.setattr(pipeline, "evaluate_hook", fake_hold)
    st1, b1 = process_event(s2, money_event(1, amount=100, ts="2026-12-10T22:10:00+06:00"))
    assert b1["decision"] == "HOLD"
    assert b1["reason_codes"] == ["REVIEW"]
    assert b1["matched_rules"] == ["H1"]
    assert b1["facts"] == {"flag": True}
    assert b1["balance_after"] == 900

    st2, b2 = process_event(s2, money_event(2, amount=100, ts="2026-12-10T22:20:00+06:00"))
    assert b2["decision"] == "APPROVE"
    assert b2["reason_codes"] == ["HOLD_CAPACITY_EXCEEDED"]
    assert b2["matched_rules"] == ["H1"]  # unchanged
    assert b2["facts"] == {"flag": True}
    assert b2["balance_after"] == 800
