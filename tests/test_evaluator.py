"""
Tests for evaluator.py and facts assembly - Night Watch fraud engine.

Covers: bool vs 1, big ints > 2**32, missing with neq/not_in/not,
contains_any NFC+case, empty lists, priority tie by id, stop, disabled,
facts assembly (enabled only, no event.*), combine modes.
"""

from datetime import datetime
from zoneinfo import ZoneInfo

from features import MISSING, EvalContext
from facts import get_event_fact, compute_builtin, collect_fact_names, build_facts
from evaluator import eval_leaf, eval_condition, sort_rules, combine, evaluate_ruleset, EvalResult

DHAKA_TZ = ZoneInfo("Asia/Dhaka")


def _ts(hour=18, minute=0, second=0):
    return datetime(2026, 12, 10, hour, minute, second, tzinfo=DHAKA_TZ).isoformat()


def _event(event_type="TRANSFER", ts=None, **fields):
    e = {"type": event_type, "ts": ts or _ts()}
    e.update(fields)
    return e


def _ctx(history=None, available_balance=None, beneficiary_adds=None, confirmed_fraud=None):
    return EvalContext(
        history=history or [],
        available_balance=available_balance,
        beneficiary_adds=beneficiary_adds or [],
        confirmed_fraud=confirmed_fraud or set(),
    )


# ------------------------------------------------------------------
# eval_leaf: bool vs 1 (strict JSON types, bools are not numbers)
# ------------------------------------------------------------------

class TestBoolVsInt:
    def test_eq_bool_true_not_equal_to_1(self):
        assert eval_leaf(True, "eq", 1) is False

    def test_eq_int_1_not_equal_to_true(self):
        assert eval_leaf(1, "eq", True) is False

    def test_eq_bool_true_equals_true(self):
        assert eval_leaf(True, "eq", True) is True

    def test_eq_bool_false_not_equal_to_0(self):
        assert eval_leaf(False, "eq", 0) is False

    def test_neq_bool_true_vs_1_is_false_due_to_type_mismatch(self):
        # type mismatch -> False for every op except is_missing (RL §1.4)
        assert eval_leaf(True, "neq", 1) is False

    def test_gt_bool_not_number(self):
        assert eval_leaf(True, "gt", 0) is False
        assert eval_leaf(1, "gt", False) is False

    def test_gte_bool_not_number(self):
        assert eval_leaf(False, "gte", 0) is False

    def test_lt_bool_not_number(self):
        assert eval_leaf(True, "lt", 2) is False

    def test_in_bool_not_equal_to_int_element(self):
        assert eval_leaf(True, "in", [1, 2]) is False
        assert eval_leaf(False, "in", [0]) is False

    def test_in_bool_matches_bool(self):
        assert eval_leaf(True, "in", [False, True]) is True

    def test_not_in_bool_vs_int_elements(self):
        # 1 is not equal to True (type-aware), so True not_in [1] is True
        assert eval_leaf(True, "not_in", [1]) is True


# ------------------------------------------------------------------
# Big ints > 2**32
# ------------------------------------------------------------------

class TestBigInts:
    def test_eq_big_int(self):
        big = 2**40 + 7
        assert eval_leaf(big, "eq", big) is True
        assert eval_leaf(big, "eq", big + 1) is False

    def test_gt_big_int(self):
        assert eval_leaf(2**40, "gt", 2**32) is True
        assert eval_leaf(2**32, "gt", 2**40) is False

    def test_gte_big_int(self):
        assert eval_leaf(2**40, "gte", 2**40) is True

    def test_lt_lte_big_int(self):
        assert eval_leaf(2**32, "lt", 2**40) is True
        assert eval_leaf(2**40, "lte", 2**40) is True

    def test_in_big_int(self):
        big = 2**50
        assert eval_leaf(big, "in", [0, 2**50, 1]) is True

    def test_sum_like_big_int_comparison(self):
        # simulate big sum value
        assert eval_leaf(5_000_000_000, "gte", 4_000_000_000) is True


# ------------------------------------------------------------------
# Missing with neq/not_in/not
# ------------------------------------------------------------------

class TestMissingSemantics:
    def test_missing_eq_false(self):
        assert eval_leaf(MISSING, "eq", "x") is False

    def test_missing_neq_false(self):
        # RL §1.4 warning: neq is False on missing
        assert eval_leaf(MISSING, "neq", "x") is False

    def test_none_neq_false(self):
        assert eval_leaf(None, "neq", "x") is False

    def test_missing_not_in_false(self):
        # RL §1.4 warning: not_in False on missing
        assert eval_leaf(MISSING, "not_in", ["a", "b"]) is False

    def test_none_not_in_false(self):
        assert eval_leaf(None, "not_in", ["a"]) is False

    def test_missing_is_missing_true(self):
        assert eval_leaf(MISSING, "is_missing", None) is True
        assert eval_leaf(None, "is_missing", None) is True

    def test_present_is_missing_false(self):
        assert eval_leaf(0, "is_missing", None) is False
        assert eval_leaf("", "is_missing", None) is False
        assert eval_leaf(False, "is_missing", None) is False

    def test_not_wrapping_missing_neq(self):
        # "not (missing neq X)" -> not False -> True (RL §1.4 intended)
        cond = {"not": {"fact": "f.missing", "op": "neq", "value": "x"}}
        assert eval_condition(cond, lambda name: MISSING) is True

    def test_not_wrapping_missing_not_in(self):
        cond = {"not": {"fact": "f.missing", "op": "not_in", "value": ["a"]}}
        assert eval_condition(cond, lambda name: MISSING) is True


# ------------------------------------------------------------------
# contains_any NFC + case + edge cases
# ------------------------------------------------------------------

class TestContainsAny:
    def test_case_insensitive(self):
        assert eval_leaf("Cash Out Now", "contains_any", ["cash"]) is True
        assert eval_leaf("CASH", "contains_any", ["cash"]) is True

    def test_nfc_normalization(self):
        # é can be composed (U+00E9) or decomposed (e + combining acute)
        composed = "caf\u00e9"
        decomposed = "cafe\u0301"
        assert eval_leaf(composed, "contains_any", [decomposed]) is True
        assert eval_leaf(decomposed, "contains_any", [composed]) is True

    def test_empty_array_false(self):
        assert eval_leaf("hello", "contains_any", []) is False

    def test_empty_string_element_matches_present_string(self):
        # RL §1.4: "an empty-string element matches any present string"
        assert eval_leaf("hello", "contains_any", [""]) is True

    def test_non_string_fact_false(self):
        assert eval_leaf(123, "contains_any", ["1"]) is False
        assert eval_leaf(True, "contains_any", ["true"]) is False

    def test_missing_fact_false(self):
        assert eval_leaf(MISSING, "contains_any", ["x"]) is False
        assert eval_leaf(None, "contains_any", ["x"]) is False

    def test_no_match(self):
        assert eval_leaf("hello world", "contains_any", ["bye", "zzz"]) is False

    def test_substring_match(self):
        assert eval_leaf("urgent transfer", "contains_any", ["URGENT"]) is True


# ------------------------------------------------------------------
# Empty lists / groups
# ------------------------------------------------------------------

class TestEmptyLists:
    def test_in_empty_array_false(self):
        assert eval_leaf("x", "in", []) is False

    def test_not_in_empty_array_true(self):
        assert eval_leaf("x", "not_in", []) is True

    def test_contains_any_empty_array_false(self):
        assert eval_leaf("hello", "contains_any", []) is False

    def test_all_empty_true(self):
        assert eval_condition({"all": []}, lambda n: MISSING) is True

    def test_any_empty_false(self):
        assert eval_condition({"any": []}, lambda n: MISSING) is False


# ------------------------------------------------------------------
# Condition evaluation structure
# ------------------------------------------------------------------

class TestEvalCondition:
    def test_not(self):
        assert eval_condition({"not": {"fact": "x", "op": "eq", "value": 1}}, lambda n: 2) is True
        assert eval_condition({"not": {"fact": "x", "op": "eq", "value": 1}}, lambda n: 1) is False

    def test_nested_all_any(self):
        cond = {
            "all": [
                {"fact": "a", "op": "eq", "value": 1},
                {"any": [
                    {"fact": "b", "op": "eq", "value": 2},
                    {"fact": "c", "op": "eq", "value": 3},
                ]},
            ]
        }
        assert eval_condition(cond, lambda n: {"a": 1, "b": 9, "c": 3}[n]) is True
        assert eval_condition(cond, lambda n: {"a": 1, "b": 9, "c": 9}[n]) is False


# ------------------------------------------------------------------
# Rule sorting: priority asc, id asc (code point)
# ------------------------------------------------------------------

class TestSortRules:
    def test_priority_then_id(self):
        rules = [
            {"id": "B", "priority": 10},
            {"id": "A", "priority": 10},
            {"id": "C", "priority": 5},
        ]
        sorted_ids = [r["id"] for r in sort_rules(rules)]
        assert sorted_ids == ["C", "A", "B"]

    def test_code_point_order(self):
        # code point order means 'Z' < 'a' in ASCII? Actually 'Z'(90) < 'a'(97) is true.
        rules = [
            {"id": "a", "priority": 1},
            {"id": "Z", "priority": 1},
            {"id": "0", "priority": 1},
        ]
        sorted_ids = [r["id"] for r in sort_rules(rules)]
        assert sorted_ids == ["0", "Z", "a"]


# ------------------------------------------------------------------
# Combine (mode D)
# ------------------------------------------------------------------

class TestCombine:
    def test_no_match_returns_default(self):
        decision, reasons = combine([], {"decision": "APPROVE", "reason": "NONE"})
        assert decision == "APPROVE"
        assert reasons == ["NONE"]

    def test_max_severity_decline_wins(self):
        matched = [
            {"then": {"decision": "HOLD", "reason": "A"}},
            {"then": {"decision": "DECLINE", "reason": "B"}},
            {"then": {"decision": "APPROVE", "reason": "C"}},
        ]
        decision, reasons = combine(matched, {"decision": "APPROVE", "reason": "NONE"})
        assert decision == "DECLINE"

    def test_hold_over_approve(self):
        matched = [
            {"then": {"decision": "APPROVE", "reason": "A"}},
            {"then": {"decision": "HOLD", "reason": "B"}},
        ]
        decision, _ = combine(matched, {"decision": "APPROVE", "reason": "NONE"})
        assert decision == "HOLD"

    def test_reasons_in_eval_order_deduped(self):
        matched = [
            {"then": {"decision": "HOLD", "reason": "MULE_ACTIVITY"}},
            {"then": {"decision": "DECLINE", "reason": "ACCOUNT_TAKEOVER"}},
            {"then": {"decision": "HOLD", "reason": "MULE_ACTIVITY"}},
        ]
        _, reasons = combine(matched, {"decision": "APPROVE", "reason": "NONE"})
        assert reasons == ["MULE_ACTIVITY", "ACCOUNT_TAKEOVER"]

    def test_none_dropped_when_multiple_reasons(self):
        matched = [
            {"then": {"decision": "HOLD", "reason": "NONE"}},
            {"then": {"decision": "DECLINE", "reason": "CARD_TESTING"}},
        ]
        _, reasons = combine(matched, {"decision": "APPROVE", "reason": "NONE"})
        assert reasons == ["CARD_TESTING"]

    def test_single_none_kept(self):
        matched = [{"then": {"decision": "APPROVE", "reason": "NONE"}}]
        _, reasons = combine(matched, {"decision": "APPROVE", "reason": "NONE"})
        assert reasons == ["NONE"]


# ------------------------------------------------------------------
# evaluate_ruleset: stop, disabled, facts assembly
# ------------------------------------------------------------------

class TestEvaluateRuleset:
    def _base_ruleset(self, rules, default=None):
        return {
            "version": "R-1",
            "default": default or {"decision": "APPROVE", "reason": "NONE"},
            "rules": rules,
        }

    def test_disabled_rule_skipped(self):
        rs = self._base_ruleset([
            {"id": "R1", "priority": 1, "enabled": False,
             "when": {"fact": "event.amount", "op": "gte", "value": 1},
             "then": {"decision": "DECLINE", "reason": "MULE_ACTIVITY"}, "stop": True},
        ])
        event = _event("TRANSFER", amount=5000, account_id="a1")
        res = evaluate_ruleset(rs, event, _ctx())
        assert res.decision == "APPROVE"
        assert res.matched_rules == []

    def test_stop_honors_first_match(self):
        rs = self._base_ruleset([
            {"id": "R1", "priority": 1, "enabled": True,
             "when": {"fact": "event.amount", "op": "gte", "value": 100},
             "then": {"decision": "HOLD", "reason": "MULE_ACTIVITY"}, "stop": True},
            {"id": "R2", "priority": 2, "enabled": True,
             "when": {"fact": "event.amount", "op": "gte", "value": 1},
             "then": {"decision": "DECLINE", "reason": "ACCOUNT_TAKEOVER"}, "stop": False},
        ])
        event = _event("TRANSFER", amount=5000, account_id="a1")
        res = evaluate_ruleset(rs, event, _ctx())
        assert res.matched_rules == ["R1"]
        assert res.decision == "HOLD"
        assert res.reason_codes == ["MULE_ACTIVITY"]

    def test_priority_tie_broken_by_id(self):
        rs = self._base_ruleset([
            {"id": "B", "priority": 1, "enabled": True,
             "when": {"fact": "event.amount", "op": "gte", "value": 1},
             "then": {"decision": "HOLD", "reason": "MULE_ACTIVITY"}, "stop": False},
            {"id": "A", "priority": 1, "enabled": True,
             "when": {"fact": "event.amount", "op": "gte", "value": 1},
             "then": {"decision": "HOLD", "reason": "CARD_TESTING"}, "stop": False},
        ])
        event = _event("TRANSFER", amount=5000, account_id="a1")
        res = evaluate_ruleset(rs, event, _ctx())
        assert res.matched_rules == ["A", "B"]
        # reasons in eval order, deduped
        assert res.reason_codes == ["CARD_TESTING", "MULE_ACTIVITY"]

    def test_facts_assembly_enabled_only_no_event_fields(self):
        rs = self._base_ruleset([
            {"id": "R1", "priority": 1, "enabled": True,
             "when": {"all": [
                 {"fact": "event.amount", "op": "gte", "value": 1},
                 {"fact": "counterparty.is_new", "op": "eq", "value": True},
             ]},
             "then": {"decision": "HOLD", "reason": "SOCIAL_ENGINEERING_SCAM"}, "stop": False},
            {"id": "R2", "priority": 2, "enabled": False,
             "when": {"fact": "f.failed_logins_20m", "op": "gte", "value": 1},
             "then": {"decision": "DECLINE", "reason": "ACCOUNT_TAKEOVER"}, "stop": False},
        ])
        event = _event("TRANSFER", amount=5000, account_id="a1",
                       counterparty={"account_id": "cp1", "first_seen": None},
                       customer={"id": "c1"})
        res = evaluate_ruleset(rs, event, _ctx())
        # counterparty.is_new should be present (enabled rule)
        assert "counterparty.is_new" in res.facts
        assert res.facts["counterparty.is_new"] is True
        # disabled rule's fact must NOT be assembled
        assert "f.failed_logins_20m" not in res.facts
        # event.* must not be in facts
        assert "event.amount" not in res.facts

    def test_missing_feature_in_condition_is_false(self):
        # undefined feature -> MISSING -> None in facts, leaf evaluates false
        rs = self._base_ruleset([
            {"id": "R1", "priority": 1, "enabled": True,
             "when": {"fact": "f.undefined_window_99m", "op": "gte", "value": 1},
             "then": {"decision": "DECLINE", "reason": "MULE_ACTIVITY"}, "stop": False},
        ])
        event = _event("TRANSFER", amount=5000, account_id="a1")
        res = evaluate_ruleset(rs, event, _ctx())
        assert res.decision == "APPROVE"
        assert res.matched_rules == []

    def test_facts_include_none_for_missing(self):
        rs = self._base_ruleset([
            {"id": "R1", "priority": 1, "enabled": True,
             "when": {"fact": "counterparty.is_new", "op": "eq", "value": True},
             "then": {"decision": "HOLD", "reason": "MULE_ACTIVITY"}, "stop": False},
        ])
        # Not a TRANSFER -> counterparty.is_new is MISSING
        event = _event("LOGIN", customer={"id": "c1"})
        res = evaluate_ruleset(rs, event, _ctx())
        assert "counterparty.is_new" in res.facts
        assert res.facts["counterparty.is_new"] is None

    def test_no_rules_returns_default(self):
        rs = self._base_ruleset([], default={"decision": "APPROVE", "reason": "NONE"})
        res = evaluate_ruleset(rs, _event("LOGIN"), _ctx())
        assert res.decision == "APPROVE"
        assert res.reason_codes == ["NONE"]
        assert res.matched_rules == []
        assert res.facts == {}


# ------------------------------------------------------------------
# facts helpers
# ------------------------------------------------------------------

class TestFactsHelpers:
    def test_get_event_fact_present(self):
        event = _event("TRANSFER", amount=100, customer={"id": "c1"})
        assert get_event_fact(event, "amount") == 100
        assert get_event_fact(event, "customer.id") == "c1"

    def test_get_event_fact_missing(self):
        event = _event("TRANSFER", amount=100)
        assert get_event_fact(event, "customer.id") is MISSING
        assert get_event_fact(event, "nope") is MISSING

    def test_get_event_fact_null_is_missing(self):
        event = _event("TRANSFER", memo=None)
        assert get_event_fact(event, "memo") is MISSING

    def test_get_event_fact_empty_string_present(self):
        event = _event("TRANSFER", memo="")
        assert get_event_fact(event, "memo") == ""

    def test_collect_fact_names_enabled_only(self):
        rs = {"rules": [
            {"enabled": True, "when": {"fact": "event.amount", "op": "gt", "value": 1}},
            {"enabled": False, "when": {"fact": "f.failed_logins_20m", "op": "gt", "value": 1}},
            {"enabled": True, "when": {"all": [
                {"fact": "counterparty.is_new", "op": "eq", "value": True},
                {"not": {"fact": "txn.hour", "op": "gte", "value": 0}},
            ]}},
        ]}
        names = collect_fact_names(rs)
        assert names == {"event.amount", "counterparty.is_new", "txn.hour"}

    def test_compute_builtin_account_balance_money_out(self):
        ctx = _ctx(available_balance=5000)
        assert compute_builtin("account.balance", _event("TRANSFER"), ctx) == 5000
        assert compute_builtin("account.balance", _event("LOGIN"), ctx) is MISSING

    def test_compute_builtin_txn_hour_dhaka(self):
        # 23:30 +06:00
        event = _event("TRANSFER", ts="2026-12-10T23:30:00+06:00")
        assert compute_builtin("txn.hour", event, _ctx()) == 23

    def test_compute_builtin_geo_is_home(self):
        event = _event("TRANSFER", geo="Dhaka", customer={"home_geo": "Dhaka"})
        assert compute_builtin("txn.geo_is_home", event, _ctx()) is True
        event2 = _event("TRANSFER", geo="Chattogram", customer={"home_geo": "Dhaka"})
        assert compute_builtin("txn.geo_is_home", event2, _ctx()) is False
        # CARD_TXN doesn't carry geo for this builtin per spec
        event3 = _event("CARD_TXN", geo="Dhaka", customer={"home_geo": "Dhaka"})
        assert compute_builtin("txn.geo_is_home", event3, _ctx()) is MISSING

    def test_compute_builtin_amount_pct_of_monthly_avg(self):
        event = _event("TRANSFER", amount=5000, customer={"avg_monthly_out": 20000})
        assert compute_builtin("txn.amount_pct_of_monthly_avg", event, _ctx()) == 25
        # denom is max(1, avg_monthly_out)
        event2 = _event("TRANSFER", amount=5000, customer={"avg_monthly_out": 0})
        assert compute_builtin("txn.amount_pct_of_monthly_avg", event2, _ctx()) == 500000

    def test_compute_builtin_counterparty_is_new(self):
        e1 = _event("TRANSFER", counterparty={"account_id": "cp1", "first_seen": None})
        assert compute_builtin("counterparty.is_new", e1, _ctx()) is True
        e2 = _event("TRANSFER", counterparty={"account_id": "cp1", "first_seen": "2026-01-01"})
        assert compute_builtin("counterparty.is_new", e2, _ctx()) is False
        # non-transfer
        assert compute_builtin("counterparty.is_new", _event("LOGIN"), _ctx()) is MISSING

    def test_compute_builtin_counterparty_first_seen_days(self):
        event = _event("TRANSFER", ts="2026-12-10T18:00:00+06:00",
                       counterparty={"account_id": "cp1", "first_seen": "2026-12-08"})
        assert compute_builtin("counterparty.first_seen_days", event, _ctx()) == 2
        event2 = _event("TRANSFER", ts="2026-12-10T18:00:00+06:00",
                        counterparty={"account_id": "cp1", "first_seen": None})
        assert compute_builtin("counterparty.first_seen_days", event2, _ctx()) is MISSING

    def test_compute_builtin_counterparty_confirmed_fraud(self):
        event = _event("TRANSFER", counterparty={"account_id": "cp1"})
        ctx = _ctx(confirmed_fraud={"cp1", "cp2"})
        assert compute_builtin("counterparty.confirmed_fraud", event, ctx) is True
        event2 = _event("TRANSFER", counterparty={"account_id": "cp9"})
        assert compute_builtin("counterparty.confirmed_fraud", event2, ctx) is False

    def test_compute_builtin_mins_since_beneficiary_add(self):
        event = _event("TRANSFER", ts="2026-12-10T18:30:00+06:00",
                       customer={"id": "c1"},
                       counterparty={"account_id": "cp1"})
        ctx = _ctx(beneficiary_adds=[
            {"customer_id": "c1", "beneficiary_account_id": "cp1", "ts": "2026-12-10T18:00:00+06:00"},
        ])
        assert compute_builtin("counterparty.mins_since_beneficiary_add", event, ctx) == 30
        # never added
        ctx2 = _ctx(beneficiary_adds=[])
        assert compute_builtin("counterparty.mins_since_beneficiary_add", event, ctx2) is MISSING

    def test_build_facts_skips_event_and_maps_missing_to_none(self):
        event = _event("LOGIN", customer={"id": "c1"})
        names = {"event.amount", "counterparty.is_new", "f.undefined_feature_x"}
        facts = build_facts(event, names, _ctx())
        assert "event.amount" not in facts
        assert facts["counterparty.is_new"] is None  # missing for LOGIN
        assert facts["f.undefined_feature_x"] is None
