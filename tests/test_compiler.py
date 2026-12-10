"""
Tests for the Night Watch rule compiler.  No network: Gemini is always
stubbed (at compiler.compile.generate_json, or httpx for the direct
gemini.py retry test).
"""

import asyncio
import copy
import json
import re
import time

import pytest

import compiler.gemini as gemini_module
from compiler import compile_ruleset, get_last_latency_ms
from compiler.cache import LRUCache
from compiler.templates import compile_with_templates
from compiler.validate import validate_compiled_rule


R_ATO_02_TEXT_V1 = (
    "If the customer's SIM was swapped 60 minutes ago or less, and it's a transfer to a payee they have never paid before, "
    "and on top of both of those either the amount is 50000 Taka or more or the account has already sent 1 or more outgoing payments "
    "(transfers, MFS cash-outs, card payments or bill payments) in the 10 minutes before this one, "
    "then decline it as an account takeover, freeze the account, and don't check any further rules."
)

R_ATO_02_TEXT_V2 = (
    "Decline it as an account takeover and freeze the account when three things come together: "
    "the customer's latest SIM swap was 60 minutes ago or less, it's a transfer to a payee this customer has never paid before, "
    "and either the amount is at least 50000 Taka or this account already made at least 1 outgoing payment "
    "(a transfer, MFS cash-out, card payment or bill payment) in the 10 minutes before this one. "
    "Once that matches, don't check any further rules."
)

R_ATO_03_TEXT = (
    "If the customer has failed to log in 2 or more times in the 45 minutes before this event, "
    "and their SIM was swapped 60 minutes ago or less, hold it for the analysts as an account takeover, "
    "and keep checking the rest."
)

EXPECTED_R_ATO_02 = {
    "id": "R-ATO-02",
    "when": {
        "all": [
            {"fact": "f.mins_since_sim_swap", "op": "lte", "value": 60},
            {"fact": "counterparty.is_new", "op": "eq", "value": True},
            {
                "any": [
                    {"fact": "event.amount", "op": "gte", "value": 50000},
                    {"fact": "f.out_count_10m", "op": "gte", "value": 1},
                ]
            },
        ]
    },
    "then": {"decision": "DECLINE", "reason": "ACCOUNT_TAKEOVER", "freeze": True},
    "stop": True,
}

# Contract shape always carries freeze; false on a HOLD rule.
EXPECTED_R_ATO_03 = {
    "id": "R-ATO-03",
    "when": {
        "all": [
            {"fact": "f.failed_logins_45m", "op": "gte", "value": 2},
            {"fact": "f.mins_since_sim_swap", "op": "lte", "value": 60},
        ]
    },
    "then": {"decision": "HOLD", "reason": "ACCOUNT_TAKEOVER", "freeze": False},
    "stop": False,
}

GENERIC_TEXT = (
    "If the amount is 1000 Taka or more, then decline it as an account takeover, "
    "and keep checking the rest."
)
GENERIC_RULE = {
    "id": "R-TEST",
    "when": {"fact": "event.amount", "op": "gte", "value": 1000},
    "then": {"decision": "DECLINE", "reason": "ACCOUNT_TAKEOVER", "freeze": False},
    "stop": False,
}

SIMPLE_TEXT = (
    "If the amount is 50000 Taka or more, then decline it as an account takeover, "
    "freeze the account, and don't check any further rules."
)


@pytest.fixture(autouse=True)
def _reset_cache():
    import compiler.cache as cache_mod

    cache_mod._cache = LRUCache()
    yield
    cache_mod._cache = LRUCache()


def _prompt_text(prompt: str) -> str:
    """Extract just the rule-to-compile section of a prompt."""
    tail = prompt.rsplit("\nText:\n", 1)[-1]
    return tail.split("\n\nCOMPILED JSON:")[0]


def _expected_for_prompt(prompt: str):
    text = _prompt_text(prompt)
    if "failed to log in" in text:
        return copy.deepcopy(EXPECTED_R_ATO_03)
    if "50000" in text:
        return copy.deepcopy(EXPECTED_R_ATO_02)
    if "1000" in text:
        return copy.deepcopy(GENERIC_RULE)
    return None


def _install_stub(monkeypatch, side_effect):
    state = {"calls": 0, "active": 0, "max_active": 0}

    async def fake(prompt, schema, timeout_s):
        state["calls"] += 1
        state["active"] += 1
        state["max_active"] = max(state["max_active"], state["active"])
        try:
            return await side_effect(prompt, schema, timeout_s, state)
        finally:
            state["active"] -= 1

    monkeypatch.setattr("compiler.compile.generate_json", fake)
    return state


def _ruleset(rules, version="R-TEST"):
    return {
        "version": version,
        "default": {"decision": "APPROVE", "reason": "NONE"},
        "rules": rules,
    }


# ---------------------------------------------------------------- validator


class TestValidator:
    def test_valid_r_ato_02_both_phrasings(self):
        assert validate_compiled_rule(EXPECTED_R_ATO_02, R_ATO_02_TEXT_V1, {"id": "R-ATO-02"}) == []
        assert validate_compiled_rule(EXPECTED_R_ATO_02, R_ATO_02_TEXT_V2, {"id": "R-ATO-02"}) == []

    def test_valid_r_ato_03(self):
        assert validate_compiled_rule(EXPECTED_R_ATO_03, R_ATO_03_TEXT, {"id": "R-ATO-03"}) == []

    def test_wrong_boundary_op(self):
        rule = json.loads(json.dumps(EXPECTED_R_ATO_02))
        rule["when"]["all"][0]["op"] = "lt"  # text says "60 minutes ago or less" (lte)
        errors = validate_compiled_rule(rule, R_ATO_02_TEXT_V1, {"id": "R-ATO-02"})
        assert any("boundary op lt with value 60" in e for e in errors)

    def test_wrong_window_number(self):
        rule = json.loads(json.dumps(EXPECTED_R_ATO_02))
        rule["when"]["all"][2]["any"][1]["fact"] = "f.out_count_15m"  # text says 10 minutes
        errors = validate_compiled_rule(rule, R_ATO_02_TEXT_V1, {"id": "R-ATO-02"})
        assert any("integer 15 in compiled rule not found in text" in e for e in errors)
        assert any("number 10 from text not found" in e for e in errors)

    def test_missing_number(self):
        rule = json.loads(json.dumps(EXPECTED_R_ATO_02))
        rule["when"]["all"][2]["any"][0]["value"] = 60000  # text says 50000
        errors = validate_compiled_rule(rule, R_ATO_02_TEXT_V1, {"id": "R-ATO-02"})
        assert any("integer 60000 in compiled rule not found in text" in e for e in errors)
        assert any("number 50000 from text not found" in e for e in errors)

    def test_extra_number(self):
        rule = json.loads(json.dumps(EXPECTED_R_ATO_02))
        rule["when"]["all"][2]["any"][1]["value"] = 5  # text says 1 (bool True must not satisfy it)
        errors = validate_compiled_rule(rule, R_ATO_02_TEXT_V1, {"id": "R-ATO-02"})
        assert any("integer 5 in compiled rule not found in text" in e for e in errors)
        assert any("number 1 from text not found" in e for e in errors)

    def test_quoted_string_mismatch(self):
        text = 'If the memo is "Cash", then approve it with no fraud reason, and keep checking the rest.'
        rule = {
            "id": "R-Q",
            "when": {"fact": "event.memo", "op": "eq", "value": "cash"},  # case differs
            "then": {"decision": "APPROVE", "reason": "NONE", "freeze": False},
            "stop": False,
        }
        errors = validate_compiled_rule(rule, text, {"id": "R-Q"})
        assert any('quoted string "Cash" from text not found' in e for e in errors)

        rule["when"]["value"] = "Cashback"  # substring is not enough: must be exact
        errors = validate_compiled_rule(rule, text, {"id": "R-Q"})
        assert any('quoted string "Cash" from text not found' in e for e in errors)

        rule["when"]["value"] = "Cash"
        assert validate_compiled_rule(rule, text, {"id": "R-Q"}) == []

    def test_freeze_on_hold(self):
        rule = json.loads(json.dumps(EXPECTED_R_ATO_03))
        rule["then"]["freeze"] = True
        errors = validate_compiled_rule(rule, R_ATO_03_TEXT, {"id": "R-ATO-03"})
        assert any("freeze only allowed on DECLINE" in e for e in errors)

    def test_bad_decision_word(self):
        rule = json.loads(json.dumps(EXPECTED_R_ATO_02))
        rule["then"]["decision"] = "HOLD"
        errors = validate_compiled_rule(rule, R_ATO_02_TEXT_V1, {"id": "R-ATO-02"})
        assert any('text says "decline" but decision is HOLD' in e for e in errors)

    def test_string_vs_number(self):
        rule = json.loads(json.dumps(EXPECTED_R_ATO_02))
        rule["when"]["all"][0]["value"] = "60"  # string instead of int on an lte leaf
        errors = validate_compiled_rule(rule, R_ATO_02_TEXT_V1, {"id": "R-ATO-02"})
        assert any("lte requires integer value" in e for e in errors)

        text = (
            "If whether the payee is new equals the number 1, then approve it "
            "with no fraud reason, and keep checking the rest."
        )
        rule2 = {
            "id": "R-N",
            "when": {"fact": "counterparty.is_new", "op": "eq", "value": "1"},
            "then": {"decision": "APPROVE", "reason": "NONE", "freeze": False},
            "stop": False,
        }
        errors2 = validate_compiled_rule(rule2, text, {"id": "R-N"})
        assert any('text says "the number 1" but rule has it as non-integer' in e for e in errors2)

    def test_it_is_not_the_case_that_missing_not(self):
        text = (
            "It is not the case that the amount is 1000 Taka, then decline it as an "
            "account takeover, and keep checking the rest."
        )
        rule = {
            "id": "R-TEST",
            "when": {"fact": "event.amount", "op": "eq", "value": 1000},
            "then": {"decision": "DECLINE", "reason": "ACCOUNT_TAKEOVER", "freeze": False},
            "stop": False,
        }
        errors = validate_compiled_rule(rule, text, {"id": "R-TEST"})
        assert any('"it is not the case that" but no not node' in e for e in errors)

    def test_undefined_window_stays_undefined(self):
        # 40m is not a defined f.out_count window; it must stay as written
        # (reading as missing), not be snapped and not be rejected.
        text = (
            "If the account has already sent 1 or more outgoing payments (transfers, MFS cash-outs, "
            "card payments or bill payments) in the 40 minutes before this one, then decline it as "
            "mule activity, and keep checking the rest."
        )
        rule = {
            "id": "R-U",
            "when": {"fact": "f.out_count_40m", "op": "gte", "value": 1},
            "then": {"decision": "DECLINE", "reason": "MULE_ACTIVITY", "freeze": False},
            "stop": False,
        }
        assert validate_compiled_rule(rule, text, {"id": "R-U"}) == []


# ---------------------------------------------------------------- templates


class TestTemplates:
    def test_simple_rule(self):
        rule = compile_with_templates(SIMPLE_TEXT, {"id": "R-SIMPLE"})
        assert rule is not None
        assert rule["when"] == {"fact": "event.amount", "op": "gte", "value": 50000}
        assert rule["then"] == {
            "decision": "DECLINE",
            "reason": "ACCOUNT_TAKEOVER",
            "freeze": True,
        }
        assert rule["stop"] is True
        assert validate_compiled_rule(rule, SIMPLE_TEXT, {"id": "R-SIMPLE"}) == []

    def test_night0_examples(self):
        r1 = compile_with_templates(R_ATO_02_TEXT_V1, {"id": "R-ATO-02"})
        r2 = compile_with_templates(R_ATO_02_TEXT_V2, {"id": "R-ATO-02"})
        r3 = compile_with_templates(R_ATO_03_TEXT, {"id": "R-ATO-03"})
        assert r1 == EXPECTED_R_ATO_02
        assert r2 == EXPECTED_R_ATO_02
        assert r3 == EXPECTED_R_ATO_03


# ------------------------------------------------------------------ compile


class TestCompile:
    @pytest.mark.asyncio
    async def test_r1_and_r2_compile_to_exact_json(self, monkeypatch):
        async def success(prompt, schema, timeout_s, state):
            expected = _expected_for_prompt(prompt)
            return (expected, None) if expected else (None, "unknown rule")

        _install_stub(monkeypatch, success)

        result = await compile_ruleset(
            _ruleset(
                [{"id": "R-ATO-02", "priority": 10, "enabled": True, "text": R_ATO_02_TEXT_V1}],
                version="R-1",
            ),
            budget_ms=5000,
        )
        assert result["ok"] is True
        assert result["ruleset"]["version"] == "R-1"
        assert result["ruleset"]["default"] == {"decision": "APPROVE", "reason": "NONE"}
        assert result["ruleset"]["rules"][0] == EXPECTED_R_ATO_02

        result2 = await compile_ruleset(
            _ruleset(
                [
                    {"id": "R-ATO-02", "priority": 10, "enabled": True, "text": R_ATO_02_TEXT_V2},
                    {"id": "R-ATO-03", "priority": 20, "enabled": True, "text": R_ATO_03_TEXT},
                ],
                version="R-2",
            ),
            budget_ms=5000,
        )
        assert result2["ok"] is True
        assert result2["ruleset"]["rules"] == [EXPECTED_R_ATO_02, EXPECTED_R_ATO_03]

    @pytest.mark.asyncio
    async def test_cache_hit_does_not_call_gemini_twice(self, monkeypatch):
        async def success(prompt, schema, timeout_s, state):
            return _expected_for_prompt(prompt), None

        state = _install_stub(monkeypatch, success)
        ruleset = _ruleset(
            [{"id": "R-TEST", "priority": 10, "enabled": True, "text": GENERIC_TEXT}]
        )

        first = await compile_ruleset(ruleset, budget_ms=5000)
        assert first["ok"] is True
        assert state["calls"] == 1

        second = await compile_ruleset(ruleset, budget_ms=5000)
        assert second["ok"] is True
        assert state["calls"] == 1  # served from cache
        assert second["ruleset"]["rules"] == first["ruleset"]["rules"]

    @pytest.mark.asyncio
    async def test_two_rules_compile_in_parallel(self, monkeypatch):
        async def slow(prompt, schema, timeout_s, state):
            await asyncio.sleep(0.1)
            return _expected_for_prompt(prompt), None

        state = _install_stub(monkeypatch, slow)
        ruleset = _ruleset(
            [
                {"id": "R-ATO-02", "priority": 10, "enabled": True, "text": R_ATO_02_TEXT_V1},
                {"id": "R-ATO-03", "priority": 20, "enabled": True, "text": R_ATO_03_TEXT},
            ]
        )

        start = time.perf_counter()
        result = await compile_ruleset(ruleset, budget_ms=5000)
        elapsed = time.perf_counter() - start

        assert result["ok"] is True
        assert [r["id"] for r in result["ruleset"]["rules"]] == ["R-ATO-02", "R-ATO-03"]
        assert state["max_active"] == 2  # both stubs overlapped
        assert elapsed < 0.18  # 2 x 100ms in parallel, not serial

    @pytest.mark.asyncio
    async def test_budget_exhaustion_returns_not_ok(self, monkeypatch):
        async def slow(prompt, schema, timeout_s, state):
            await asyncio.sleep(0.3)
            return _expected_for_prompt(prompt), None

        _install_stub(monkeypatch, slow)
        ruleset = _ruleset(
            [{"id": "R-ATO-02", "priority": 10, "enabled": True, "text": R_ATO_02_TEXT_V1}]
        )

        start = time.perf_counter()
        result = await compile_ruleset(ruleset, budget_ms=50)
        elapsed = time.perf_counter() - start

        assert result["ok"] is False
        assert "budget" in result["reason"]
        assert elapsed < 0.25

    @pytest.mark.asyncio
    async def test_429_then_success(self, monkeypatch):
        async def flaky(prompt, schema, timeout_s, state):
            if state["calls"] == 1:
                return None, "gemini error 429: rate limited"
            return _expected_for_prompt(prompt), None

        state = _install_stub(monkeypatch, flaky)
        ruleset = _ruleset(
            [{"id": "R-ATO-02", "priority": 10, "enabled": True, "text": R_ATO_02_TEXT_V1}]
        )

        result = await compile_ruleset(ruleset, budget_ms=5000)
        assert result["ok"] is True
        assert result["ruleset"]["rules"][0] == EXPECTED_R_ATO_02
        assert state["calls"] == 2

    @pytest.mark.asyncio
    async def test_template_fallback_without_gemini(self, monkeypatch):
        async def down(prompt, schema, timeout_s, state):
            return None, "gemini unavailable"

        _install_stub(monkeypatch, down)
        ruleset = _ruleset(
            [{"id": "R-SIMPLE", "priority": 10, "enabled": True, "text": SIMPLE_TEXT}]
        )

        result = await compile_ruleset(ruleset, budget_ms=5000)
        assert result["ok"] is True
        rule = result["ruleset"]["rules"][0]
        assert rule["id"] == "R-SIMPLE"
        assert rule["then"]["decision"] == "DECLINE"
        assert rule["then"]["reason"] == "ACCOUNT_TAKEOVER"
        assert rule["then"]["freeze"] is True
        assert rule["stop"] is True

    @pytest.mark.asyncio
    async def test_gemini_sleep_past_timeout_falls_back_to_templates(self, monkeypatch):
        """Regression: a Gemini call sleeping past its (capped) timeout must
        not starve the template fallback into a 422 (Night 0 replay bug).

        The cap constant is shrunk so the test is fast; the default cap
        value itself is verified in the next test via the timeout argument
        actually passed to the stub.
        """
        monkeypatch.setattr("compiler.compile._GEMINI_CALL_TIMEOUT_CAP_S", 0.2)
        seen_timeouts = []

        async def sleepy(prompt, schema, timeout_s, state):
            seen_timeouts.append(timeout_s)
            await asyncio.sleep(5)  # ignores timeout_s; cancelled at the cap
            return _expected_for_prompt(prompt), None

        _install_stub(monkeypatch, sleepy)
        ruleset = _ruleset(
            [{"id": "R-ATO-02", "priority": 10, "enabled": True, "text": R_ATO_02_TEXT_V1}],
            version="R-1",
        )

        start = time.perf_counter()
        result = await compile_ruleset(ruleset, budget_ms=1500)
        elapsed = time.perf_counter() - start

        assert result["ok"] is True
        assert result["ruleset"]["rules"][0] == EXPECTED_R_ATO_02
        assert seen_timeouts and all(t <= 4.0 for t in seen_timeouts)
        assert elapsed < 1.5

    @pytest.mark.asyncio
    async def test_gemini_timeout_return_falls_back_to_templates(self, monkeypatch):
        """generate_json returning (None, "timeout") -> templates still run,
        and the timeout handed to Gemini is capped at 4.0s of a 5.5s budget."""
        seen_timeouts = []

        async def timing_out(prompt, schema, timeout_s, state):
            seen_timeouts.append(timeout_s)
            return None, "timeout"

        _install_stub(monkeypatch, timing_out)
        ruleset = _ruleset(
            [{"id": "R-ATO-02", "priority": 10, "enabled": True, "text": R_ATO_02_TEXT_V1}],
            version="R-1",
        )

        result = await compile_ruleset(ruleset, budget_ms=5500)

        assert result["ok"] is True
        assert result["ruleset"]["rules"][0] == EXPECTED_R_ATO_02
        assert seen_timeouts
        assert seen_timeouts[0] == pytest.approx(4.0)  # min(remaining ~5.5, cap 4.0)

    @pytest.mark.asyncio
    async def test_latency_exposed(self, monkeypatch):
        async def success(prompt, schema, timeout_s, state):
            return _expected_for_prompt(prompt), None

        _install_stub(monkeypatch, success)
        result = await compile_ruleset(
            _ruleset(
                [{"id": "R-ATO-02", "priority": 10, "enabled": True, "text": R_ATO_02_TEXT_V1}]
            ),
            budget_ms=5000,
        )
        assert result["ok"] is True
        latency = get_last_latency_ms()
        assert latency > 0
        assert latency < 5000

    @pytest.mark.asyncio
    async def test_never_raises_on_garbage(self, monkeypatch):
        result = await compile_ruleset({"nonsense": True}, budget_ms=5000)
        assert result["ok"] is False
        result = await compile_ruleset(None, budget_ms=5000)  # type: ignore[arg-type]
        assert result["ok"] is False


# ------------------------------------------------------- gemini.py HTTP retry


def test_gemini_http_429_then_success(monkeypatch):
    """generate_json itself retries a 429 (0.4s backoff) inside its timeout."""
    monkeypatch.setenv("GEMINI_API_KEY", "test-key-not-real")
    monkeypatch.setenv("GEMINI_MODEL", "test-model")
    calls = {"count": 0}

    class _Resp:
        def __init__(self, status, payload=None, text=""):
            self.status_code = status
            self._payload = payload
            self.text = text

        def json(self):
            return self._payload

    class _FakeClient:
        def __init__(self, timeout=None):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *exc):
            return False

        async def post(self, url, headers=None, json=None, timeout=None):
            calls["count"] += 1
            assert re.search(r"/models/test-model:generateContent$", url)
            assert headers["x-goog-api-key"] == "test-key-not-real"
            assert json["generationConfig"]["responseMimeType"] == "application/json"
            if calls["count"] == 1:
                return _Resp(429, text="rate limited")
            payload = {
                "candidates": [
                    {"content": {"parts": [{"text": '{"id": "X", "stop": true}'}]}}
                ]
            }
            return _Resp(200, payload=payload)

    monkeypatch.setattr(gemini_module.httpx, "AsyncClient", _FakeClient)
    result, error = asyncio.run(gemini_module.generate_json("hi", {}, 5.0))
    assert error is None
    assert result == {"id": "X", "stop": True}
    assert calls["count"] == 2
