import asyncio
import json

import pytest
import pytest_asyncio
from httpx import ASGITransport, AsyncClient

import main
from sessions import SessionRegistry

pytestmark = pytest.mark.asyncio


def _reset_registry():
    main.registry = SessionRegistry()


def _base_config(rules=None, gap_timeout_ms=100):
    return {
        "night_start": "2026-12-10T18:00:00+06:00",
        "night_end": "2026-12-11T06:00:00+06:00",
        "hold_capacity_per_hour": 10,
        "gap_timeout_ms": gap_timeout_ms,
        "accounts": [
            {"account_id": "A-1", "customer_id": "C-1", "balance": 100000},
            {"account_id": "A-2", "customer_id": "C-2", "balance": 50000},
        ],
        "rules": rules or {
            "version": "R-1",
            "default": {"decision": "APPROVE", "reason": "NONE"},
            "rules": [],
        },
    }


def _envelope(session_id="S-1", seq=1, etype="SESSION_START", ts="2026-12-10T18:00:00+06:00"):
    return {
        "session_id": session_id,
        "seq": seq,
        "type": etype,
        "ts": ts,
        "received_at": ts,
    }


def _session_start(session_id="S-1", seq=1, rules=None, ts="2026-12-10T18:00:00+06:00", gap_timeout_ms=100):
    ev = _envelope(session_id, seq, "SESSION_START", ts)
    ev["config"] = _base_config(rules=rules, gap_timeout_ms=gap_timeout_ms)
    return ev


def _rules_update(session_id="S-1", seq=2, rules=None, ts="2026-12-10T18:05:00+06:00"):
    ev = _envelope(session_id, seq, "RULES_UPDATE", ts)
    ev["rules"] = rules or {
        "version": "R-2",
        "default": {"decision": "APPROVE", "reason": "NONE"},
        "rules": [],
    }
    return ev


def _customer():
    return {
        "id": "C-1",
        "segment": "SALARIED",
        "age_band": "26-35",
        "account_age_days": 400,
        "last_active_days": 1,
        "avg_monthly_out": 30000,
        "home_geo": "Dhaka",
    }


def _login(session_id="S-1", seq=2, ts="2026-12-10T18:01:00+06:00"):
    ev = _envelope(session_id, seq, "LOGIN", ts)
    ev.update({
        "customer": _customer(),
        "device_id": "D-1",
        "geo": "Dhaka",
        "success": True,
    })
    return ev


def _transfer(session_id="S-1", seq=2, ts="2026-12-10T18:02:00+06:00", amount=5000):
    ev = _envelope(session_id, seq, "TRANSFER", ts)
    ev.update({
        "customer": _customer(),
        "account_id": "A-1",
        "amount": amount,
        "rail": "NPSB",
        "device_id": "D-1",
        "geo": "Dhaka",
        "counterparty": {
            "account_id": "CP-1",
            "bank": "OtherBank",
            "name": "Payee",
            "first_seen": None,
        },
    })
    return ev


def _compiled_hold_ruleset():
    return {
        "version": "R-1",
        "default": {"decision": "APPROVE", "reason": "NONE"},
        "rules": [
            {
                "id": "R-HOLD-1",
                "priority": 1,
                "enabled": True,
                "when": {"fact": "event.amount", "op": "gte", "value": 1000},
                "then": {"decision": "HOLD", "reason": "MULE_ACTIVITY"},
                "stop": True,
            }
        ],
    }


async def _post(client: AsyncClient, payload):
    if isinstance(payload, (dict, list)):
        content = json.dumps(payload).encode()
        return await client.post("/decide", content=content, headers={"content-type": "application/json"})
    # raw bytes/string
    return await client.post("/decide", content=payload, headers={"content-type": "application/json"})


@pytest.fixture(autouse=True)
def clean_registry():
    _reset_registry()
    yield
    _reset_registry()


@pytest_asyncio.fixture
async def client():
    transport = ASGITransport(app=main.app)
    async with AsyncClient(transport=transport, base_url="http://test") as c:
        yield c


@pytest.mark.asyncio
async def test_health(client):
    r = await client.get("/health")
    assert r.status_code == 200
    assert r.json() == {"status": "ok"}


@pytest.mark.asyncio
async def test_malformed_json_bad_body(client):
    r = await client.post("/decide", content=b"{not json", headers={"content-type": "application/json"})
    assert r.status_code == 400
    assert r.json() == {"error": "MALFORMED_JSON"}


@pytest.mark.asyncio
async def test_malformed_json_array(client):
    r = await _post(client, [1, 2, 3])
    assert r.status_code == 400
    assert r.json() == {"error": "MALFORMED_JSON"}


@pytest.mark.asyncio
async def test_missing_field(client):
    ev = _session_start()
    del ev["session_id"]
    r = await _post(client, ev)
    assert r.status_code == 400
    assert r.json() == {"error": "MISSING_FIELD"}


@pytest.mark.asyncio
async def test_invalid_field(client):
    ev = _session_start()
    ev["seq"] = 0  # must be positive int
    r = await _post(client, ev)
    assert r.status_code == 400
    assert r.json() == {"error": "INVALID_FIELD"}


@pytest.mark.asyncio
async def test_unknown_type(client):
    ev = _session_start()
    ev["type"] = "NOPE"
    r = await _post(client, ev)
    assert r.status_code == 400
    assert r.json() == {"error": "UNKNOWN_TYPE"}


@pytest.mark.asyncio
async def test_unknown_session(client, monkeypatch):
    async def fake_compile(ruleset, budget_ms=5500):
        return {"ok": True, "ruleset": ruleset}

    monkeypatch.setattr(main, "_compile_ruleset", fake_compile)
    # LOGIN without SESSION_START
    r = await _post(client, _login())
    assert r.status_code == 400
    assert r.json() == {"error": "UNKNOWN_SESSION"}


@pytest.mark.asyncio
async def test_unknown_account(client, monkeypatch):
    async def fake_compile(ruleset, budget_ms=5500):
        return {"ok": True, "ruleset": ruleset}

    monkeypatch.setattr(main, "_compile_ruleset", fake_compile)
    r = await _post(client, _session_start())
    assert r.status_code == 200

    bad = _transfer(seq=2)
    bad["account_id"] = "A-NOPE"
    r = await _post(client, bad)
    assert r.status_code == 400
    assert r.json() == {"error": "UNKNOWN_ACCOUNT"}


@pytest.mark.asyncio
async def test_session_start_success_returns_ack(client, monkeypatch):
    calls = {}

    async def fake_compile(ruleset, budget_ms=5500):
        calls["ruleset"] = ruleset
        calls["budget_ms"] = budget_ms
        return {"ok": True, "ruleset": ruleset}

    monkeypatch.setattr(main, "_compile_ruleset", fake_compile)
    r = await _post(client, _session_start())
    assert r.status_code == 200
    assert r.json()["decision"] == "ACK"
    assert main.registry.get("S-1") is not None
    assert calls["budget_ms"] >= 500


@pytest.mark.asyncio
async def test_session_start_compile_failure_then_default_applies(client, monkeypatch):
    async def fail_compile(ruleset, budget_ms=5500):
        return {"ok": False, "reason": "bad"}

    monkeypatch.setattr(main, "_compile_ruleset", fail_compile)
    rules = {"version": "R-X", "default": {"decision": "DECLINE", "reason": "ACCOUNT_TAKEOVER"}, "rules": []}
    r = await _post(client, _session_start(rules=rules))
    assert r.status_code == 422
    assert r.json() == {"error": "COMPILATION_FAILED"}

    # Session exists but no rules; money event should use default outcome.
    # No compile needed for TRANSFER.
    r2 = await _post(client, _transfer(seq=2, amount=5000))
    assert r2.status_code == 200
    body = r2.json()
    assert body["decision"] == "DECLINE"
    assert body["reason_codes"] == ["ACCOUNT_TAKEOVER"]
    # default decline on money-out (no matching rule freeze) should not move balance except as decline
    assert body["balance_after"] == 100000


@pytest.mark.asyncio
async def test_rules_update_compile_failure_keeps_old_ruleset(client, monkeypatch):
    async def ok_compile(ruleset, budget_ms=5500):
        # Return a compiled ruleset that declines transfers.
        return {"ok": True, "ruleset": {
            "version": ruleset.get("version", "R-1"),
            "default": {"decision": "APPROVE", "reason": "NONE"},
            "rules": [{
                "id": "R1", "priority": 1, "enabled": True,
                "when": {"fact": "event.amount", "op": "gte", "value": 1},
                "then": {"decision": "DECLINE", "reason": "MULE_ACTIVITY"},
                "stop": True,
            }],
        }}

    monkeypatch.setattr(main, "_compile_ruleset", ok_compile)
    r = await _post(client, _session_start())
    assert r.status_code == 200

    # Now RULES_UPDATE fails
    async def fail_compile(ruleset, budget_ms=5500):
        return {"ok": False, "reason": "boom"}

    monkeypatch.setattr(main, "_compile_ruleset", fail_compile)
    r2 = await _post(client, _rules_update(seq=2))
    assert r2.status_code == 422
    assert r2.json() == {"error": "COMPILATION_FAILED"}

    # Old ruleset must still be in force (decline rule)
    r3 = await _post(client, _transfer(seq=3, amount=5000))
    assert r3.status_code == 200
    body = r3.json()
    assert body["decision"] == "DECLINE"
    assert body["reason_codes"] == ["MULE_ACTIVITY"]


@pytest.mark.asyncio
async def test_login_returns_ack(client, monkeypatch):
    async def ok_compile(ruleset, budget_ms=5500):
        return {"ok": True, "ruleset": ruleset}

    monkeypatch.setattr(main, "_compile_ruleset", ok_compile)
    assert (await _post(client, _session_start())).status_code == 200
    r = await _post(client, _login(seq=2))
    assert r.status_code == 200
    assert r.json()["decision"] == "ACK"


@pytest.mark.asyncio
async def test_transfer_end_to_end_hold_rule(client, monkeypatch):
    async def ok_compile(ruleset, budget_ms=5500):
        return {"ok": True, "ruleset": _compiled_hold_ruleset()}

    monkeypatch.setattr(main, "_compile_ruleset", ok_compile)
    assert (await _post(client, _session_start())).status_code == 200

    r = await _post(client, _transfer(seq=2, amount=5000))
    assert r.status_code == 200
    body = r.json()
    assert body["decision"] == "HOLD"
    assert body["reason_codes"] == ["MULE_ACTIVITY"]
    assert body["matched_rules"] == ["R-HOLD-1"]
    assert "balance_after" in body
    assert isinstance(body["balance_after"], int)
    assert "facts" in body
    assert isinstance(body["facts"], dict)


@pytest.mark.asyncio
async def test_duplicate_delivery_replays_stored_body(client, monkeypatch):
    async def ok_compile(ruleset, budget_ms=5500):
        return {"ok": True, "ruleset": ruleset}

    monkeypatch.setattr(main, "_compile_ruleset", ok_compile)
    assert (await _post(client, _session_start())).status_code == 200

    ev = _transfer(seq=2, amount=5000)
    r1 = await _post(client, ev)
    r2 = await _post(client, ev)
    assert r1.status_code == 200
    assert r2.status_code == 200
    assert r1.json() == r2.json()


@pytest.mark.asyncio
async def test_stale_seq_returns_409(client, monkeypatch):
    async def ok_compile(ruleset, budget_ms=5500):
        return {"ok": True, "ruleset": ruleset}

    monkeypatch.setattr(main, "_compile_ruleset", ok_compile)
    # gap_timeout_ms is 100 in config, so missing seq2 will be given up quickly.
    assert (await _post(client, _session_start())).status_code == 200
    # Submit seq 3 while seq 2 is missing; ordering will give up seq 2 then process seq 3.
    r3 = await _post(client, _login(seq=3, ts="2026-12-10T18:03:00+06:00"))
    assert r3.status_code == 200
    # Now seq 2 arrives late -> STALE_SEQ
    r2 = await _post(client, _login(seq=2, ts="2026-12-10T18:02:00+06:00"))
    assert r2.status_code == 409
    assert r2.json() == {"error": "STALE_SEQ"}


@pytest.mark.asyncio
async def test_out_of_order_pair_both_200_in_seq_order(client, monkeypatch):
    async def ok_compile(ruleset, budget_ms=5500):
        return {"ok": True, "ruleset": ruleset}

    monkeypatch.setattr(main, "_compile_ruleset", ok_compile)
    # Use a larger gap timeout so seq2 is not given up while waiting for [3,4].
        # Small but nonzero gap so missing seq2 is given up and 3,4 can proceed.
    assert (await _post(client, _session_start(gap_timeout_ms=300))).status_code == 200

    ev3 = _login(seq=3, ts="2026-12-10T18:03:00+06:00")
    ev4 = _login(seq=4, ts="2026-12-10T18:04:00+06:00")

    # send seq 4 first, then seq 3 concurrently; both should resolve 200
    async def send(ev):
        return await _post(client, ev)

    # Start seq4 first so it must wait for seq3
    t4 = asyncio.create_task(send(ev4))
    await asyncio.sleep(0.05)
    t3 = asyncio.create_task(send(ev3))
    r4, r3 = await asyncio.gather(t4, t3)

    assert r3.status_code == 200
    assert r4.status_code == 200
    assert r3.json()["decision"] == "ACK"
    assert r4.json()["decision"] == "ACK"


@pytest.mark.asyncio
async def test_compiled_rules_enriched_with_priority_for_evaluation_order(client, monkeypatch):
    async def fake_compile(ruleset, budget_ms=5500):
        # Compiler output omits priority (RL §1.1 compiled shape: id/when/then/stop).
        return {
            "ok": True,
            "ruleset": {
                "version": ruleset.get("version", "R-1"),
                "default": {"decision": "APPROVE", "reason": "NONE"},
                "rules": [
                    {
                        "id": "R-A",
                        "when": {"fact": "event.amount", "op": "gte", "value": 1},
                        "then": {"decision": "HOLD", "reason": "ACCOUNT_TAKEOVER"},
                        "stop": False,
                    },
                    {
                        "id": "R-B",
                        "when": {"fact": "event.amount", "op": "gte", "value": 1},
                        "then": {"decision": "HOLD", "reason": "MULE_ACTIVITY"},
                        "stop": False,
                    },
                ],
            },
        }

    monkeypatch.setattr(main, "_compile_ruleset", fake_compile)

    raw_rules = {
        "version": "R-1",
        "default": {"decision": "APPROVE", "reason": "NONE"},
        "rules": [
            {"id": "R-B", "priority": 5, "enabled": True, "text": "placeholder"},
            {"id": "R-A", "priority": 10, "enabled": True, "text": "placeholder"},
        ],
    }
    assert (await _post(client, _session_start(rules=raw_rules))).status_code == 200

    r = await _post(client, _transfer(seq=2, amount=5000))
    assert r.status_code == 200
    body = r.json()
    # Priority 5 (R-B) must be evaluated before priority 10 (R-A).
    assert body["matched_rules"] == ["R-B", "R-A"]
    assert body["reason_codes"] == ["MULE_ACTIVITY", "ACCOUNT_TAKEOVER"]
