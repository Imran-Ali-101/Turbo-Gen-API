"""
Tests for features.py - Night Watch fraud engine feature computation.

Covers all 49 concrete features with golden cases, boundary conditions,
current-event inclusion, key-absent handling, empty 0 vs MISSING,
distinct type-aware, latest no-fallback, mins_since floor.
"""

import pytest
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

from features import (
    MISSING,
    EvalContext,
    FeatureSpec,
    feature_specs,
    compute_feature,
)

DHAKA_TZ = ZoneInfo("Asia/Dhaka")


def _ts(base: datetime, offset_sec: int) -> str:
    """Generate ISO timestamp string from base + offset."""
    return (base + timedelta(seconds=offset_sec)).isoformat()


def _event(event_type: str, ts: str, **fields) -> dict:
    """Create a minimal event dict."""
    return {"type": event_type, "ts": ts, **fields}


def _ctx(history: list[dict], **kwargs) -> EvalContext:
    """Create EvalContext with defaults."""
    return EvalContext(
        history=history,
        available_balance=kwargs.get("available_balance"),
        beneficiary_adds=kwargs.get("beneficiary_adds", []),
        confirmed_fraud=kwargs.get("confirmed_fraud", set()),
    )


# ========================================================================
# Test infrastructure and golden cases for each feature
# ========================================================================

class TestFeatureSpecs:
    """Verify feature_specs() returns all 49 concrete features."""

    def test_count(self):
        specs = feature_specs()
        assert len(specs) == 49

    def test_all_names_present(self):
        specs = feature_specs()
        expected = {
            "f.agents_90m", "f.bills_20m", "f.card_30m", "f.card_cnt_5m",
            "f.card_count_10m", "f.card_max_120m", "f.card_max_30m",
            "f.card_txn_15m", "f.cash_count_60m", "f.cash_max_45m",
            "f.cashouts_10m", "f.cp_senders_30m", "f.cust_amt_60m",
            "f.dev_big_60m", "f.dev_fail_30m", "f.dev_people_60m",
            "f.devices_60m", "f.failed_25m", "f.failed_logins_20m",
            "f.failed_logins_30m", "f.failed_logins_45m", "f.failed_logins_60m",
            "f.last_memo", "f.last_out_memo", "f.last_reset_method",
            "f.mins_since_device_change", "f.mins_since_fail", "f.mins_since_login",
            "f.mins_since_out", "f.mins_since_reset", "f.mins_since_sim_swap",
            "f.new_device", "f.out_cnt_60m", "f.out_count_10m", "f.out_count_15m",
            "f.out_count_20m", "f.out_count_25m", "f.out_count_30m",
            "f.out_new_sum_90m", "f.out_sum_15m", "f.out_sum_30m",
            "f.out_sum_30m_inc", "f.out_sum_60m", "f.out_sum_90m",
            "f.payers_60m", "f.senders_15m", "f.senders_to_cp_60m",
            "f.small_card_10m", "f.tr_max_60m",
        }
        assert set(specs.keys()) == expected

    def test_each_spec_is_feature_spec(self):
        specs = feature_specs()
        for spec in specs.values():
            assert isinstance(spec, FeatureSpec)
            assert spec.name in specs


# -----------------------------------------------------------------------
# Golden case tests for each feature family
# -----------------------------------------------------------------------

class TestFailedLogins:
    """f.failed_logins_{20,30,45,60}m - count failed LOGIN same customer."""

    def test_golden_basic(self):
        base = datetime(2026, 12, 10, 18, 0, 0, tzinfo=DHAKA_TZ)
        history = [
            _event("LOGIN", _ts(base, -1800), customer={"id": "c1"}, success=False),  # -30m
            _event("LOGIN", _ts(base, -900), customer={"id": "c1"}, success=False),   # -15m
            _event("LOGIN", _ts(base, -300), customer={"id": "c1"}, success=True),    # -5m success
        ]
        current = _event("TRANSFER", _ts(base, 0), customer={"id": "c1"})
        ctx = _ctx(history)

        assert compute_feature("f.failed_logins_20m", current, ctx) == 1  # only -15m
        assert compute_feature("f.failed_logins_30m", current, ctx) == 2  # -30m, -15m
        assert compute_feature("f.failed_logins_45m", current, ctx) == 2
        assert compute_feature("f.failed_logins_60m", current, ctx) == 2

    def test_boundary_inclusive_lower(self):
        """Event exactly at t-W*60 should be included."""
        base = datetime(2026, 12, 10, 18, 0, 0, tzinfo=DHAKA_TZ)
        history = [
            _event("LOGIN", _ts(base, -20*60), customer={"id": "c1"}, success=False),  # exactly -20m
        ]
        current = _event("TRANSFER", _ts(base, 0), customer={"id": "c1"})
        ctx = _ctx(history)
        assert compute_feature("f.failed_logins_20m", current, ctx) == 1

    def test_boundary_inclusive_upper(self):
        """Event exactly at t should be included (but current not counted for these)."""
        base = datetime(2026, 12, 10, 18, 0, 0, tzinfo=DHAKA_TZ)
        history = [
            _event("LOGIN", _ts(base, 0), customer={"id": "c1"}, success=False),  # same timestamp
        ]
        current = _event("TRANSFER", _ts(base, 0), customer={"id": "c1"})
        ctx = _ctx(history)
        # History event at same ts is within [t-W, t]
        assert compute_feature("f.failed_logins_20m", current, ctx) == 1

    def test_key_absent_returns_missing(self):
        """Missing customer.id on current -> MISSING."""
        base = datetime(2026, 12, 10, 18, 0, 0, tzinfo=DHAKA_TZ)
        history = [
            _event("LOGIN", _ts(base, -300), customer={"id": "c1"}, success=False),
        ]
        current = _event("TRANSFER", _ts(base, 0))  # no customer.id
        ctx = _ctx(history)
        assert compute_feature("f.failed_logins_20m", current, ctx) is MISSING

    def test_different_customer_not_counted(self):
        base = datetime(2026, 12, 10, 18, 0, 0, tzinfo=DHAKA_TZ)
        history = [
            _event("LOGIN", _ts(base, -300), customer={"id": "c2"}, success=False),
        ]
        current = _event("TRANSFER", _ts(base, 0), customer={"id": "c1"})
        ctx = _ctx(history)
        assert compute_feature("f.failed_logins_20m", current, ctx) == 0

    def test_success_true_not_counted(self):
        base = datetime(2026, 12, 10, 18, 0, 0, tzinfo=DHAKA_TZ)
        history = [
            _event("LOGIN", _ts(base, -300), customer={"id": "c1"}, success=True),
        ]
        current = _event("TRANSFER", _ts(base, 0), customer={"id": "c1"})
        ctx = _ctx(history)
        assert compute_feature("f.failed_logins_20m", current, ctx) == 0

    def test_type_aware_key_equality(self):
        """customer.id as int vs str should not match."""
        base = datetime(2026, 12, 10, 18, 0, 0, tzinfo=DHAKA_TZ)
        history = [
            _event("LOGIN", _ts(base, -300), customer={"id": 123}, success=False),
        ]
        current = _event("TRANSFER", _ts(base, 0), customer={"id": "123"})
        ctx = _ctx(history)
        assert compute_feature("f.failed_logins_20m", current, ctx) == 0


class TestOutCount:
    """f.out_count_{10,15,20,25,30}m - count outgoing same account."""

    def test_golden_basic(self):
        base = datetime(2026, 12, 10, 18, 0, 0, tzinfo=DHAKA_TZ)
        history = [
            _event("TRANSFER", _ts(base, -900), account_id="a1", amount=1000),   # -15m
            _event("MFS_CASHOUT", _ts(base, -600), account_id="a1", amount=2000), # -10m
            _event("CARD_TXN", _ts(base, -300), account_id="a1", amount=3000),    # -5m
            _event("BILL_PAY", _ts(base, -100), account_id="a1", amount=4000),    # -100s
        ]
        current = _event("LOGIN", _ts(base, 0), account_id="a1")
        ctx = _ctx(history)

        # 10m window includes -600 (boundary), -300, -100 but not -900
        assert compute_feature("f.out_count_10m", current, ctx) == 3
        assert compute_feature("f.out_count_15m", current, ctx) == 4
        assert compute_feature("f.out_count_20m", current, ctx) == 4
        assert compute_feature("f.out_count_25m", current, ctx) == 4
        assert compute_feature("f.out_count_30m", current, ctx) == 4

    def test_window_boundary(self):
        base = datetime(2026, 12, 10, 18, 0, 0, tzinfo=DHAKA_TZ)
        history = [
            _event("TRANSFER", _ts(base, -10*60), account_id="a1", amount=1000),  # exactly -10m
        ]
        current = _event("LOGIN", _ts(base, 0), account_id="a1")
        ctx = _ctx(history)
        assert compute_feature("f.out_count_10m", current, ctx) == 1

    def test_current_not_included(self):
        base = datetime(2026, 12, 10, 18, 0, 0, tzinfo=DHAKA_TZ)
        history = []
        current = _event("TRANSFER", _ts(base, 0), account_id="a1", amount=1000)
        ctx = _ctx(history)
        # include_current = False for all out_count
        assert compute_feature("f.out_count_10m", current, ctx) == 0

    def test_empty_returns_zero(self):
        base = datetime(2026, 12, 10, 18, 0, 0, tzinfo=DHAKA_TZ)
        current = _event("LOGIN", _ts(base, 0), account_id="a1")
        ctx = _ctx([])
        assert compute_feature("f.out_count_10m", current, ctx) == 0


class TestOutSum:
    """f.out_sum_{15,30,60,90}m and f.out_sum_30m_inc - sum outgoing same account."""

    def test_golden_basic(self):
        base = datetime(2026, 12, 10, 18, 0, 0, tzinfo=DHAKA_TZ)
        history = [
            _event("TRANSFER", _ts(base, -900), account_id="a1", amount=1000),
            _event("MFS_CASHOUT", _ts(base, -600), account_id="a1", amount=2000),
            _event("CARD_TXN", _ts(base, -300), account_id="a1", amount=3000),
            _event("BILL_PAY", _ts(base, -100), account_id="a1", amount=4000),
            _event("TRANSFER", _ts(base, -50), account_id="a1"),  # no amount
        ]
        current = _event("LOGIN", _ts(base, 0), account_id="a1")
        ctx = _ctx(history)

        assert compute_feature("f.out_sum_15m", current, ctx) == 10000
        assert compute_feature("f.out_sum_30m", current, ctx) == 10000
        assert compute_feature("f.out_sum_60m", current, ctx) == 10000
        assert compute_feature("f.out_sum_90m", current, ctx) == 10000

    def test_out_sum_30m_inc_includes_current(self):
        base = datetime(2026, 12, 10, 18, 0, 0, tzinfo=DHAKA_TZ)
        history = [
            _event("TRANSFER", _ts(base, -900), account_id="a1", amount=1000),
        ]
        current = _event("TRANSFER", _ts(base, 0), account_id="a1", amount=5000)
        ctx = _ctx(history)
        # include_current=True for f.out_sum_30m_inc
        assert compute_feature("f.out_sum_30m_inc", current, ctx) == 6000

    def test_out_sum_30m_inc_excludes_current_when_not_money_out(self):
        base = datetime(2026, 12, 10, 18, 0, 0, tzinfo=DHAKA_TZ)
        history = [
            _event("TRANSFER", _ts(base, -900), account_id="a1", amount=1000),
        ]
        current = _event("LOGIN", _ts(base, 0), account_id="a1")  # not money-out
        ctx = _ctx(history)
        assert compute_feature("f.out_sum_30m_inc", current, ctx) == 1000

    def test_skip_events_without_amount(self):
        base = datetime(2026, 12, 10, 18, 0, 0, tzinfo=DHAKA_TZ)
        history = [
            _event("TRANSFER", _ts(base, -300), account_id="a1"),  # no amount
        ]
        current = _event("LOGIN", _ts(base, 0), account_id="a1")
        ctx = _ctx(history)
        assert compute_feature("f.out_sum_15m", current, ctx) == 0

    def test_empty_returns_zero(self):
        base = datetime(2026, 12, 10, 18, 0, 0, tzinfo=DHAKA_TZ)
        current = _event("LOGIN", _ts(base, 0), account_id="a1")
        ctx = _ctx([])
        assert compute_feature("f.out_sum_15m", current, ctx) == 0


class TestCardFeatures:
    """Card-related features."""

    def test_card_30m_golden(self):
        base = datetime(2026, 12, 10, 18, 0, 0, tzinfo=DHAKA_TZ)
        history = [
            _event("CARD_TXN", _ts(base, -1800), card_id="card1"),
            _event("CARD_TXN", _ts(base, -900), card_id="card1"),
        ]
        current = _event("LOGIN", _ts(base, 0), card_id="card1")
        ctx = _ctx(history)
        assert compute_feature("f.card_30m", current, ctx) == 2

    def test_card_cnt_5m_golden(self):
        base = datetime(2026, 12, 10, 18, 0, 0, tzinfo=DHAKA_TZ)
        history = [
            _event("CARD_TXN", _ts(base, -300), card_id="card1"),
        ]
        current = _event("LOGIN", _ts(base, 0), card_id="card1")
        ctx = _ctx(history)
        assert compute_feature("f.card_cnt_5m", current, ctx) == 1

    def test_card_count_10m_golden(self):
        base = datetime(2026, 12, 10, 18, 0, 0, tzinfo=DHAKA_TZ)
        history = [
            _event("CARD_TXN", _ts(base, -600), card_id="card1"),
        ]
        current = _event("LOGIN", _ts(base, 0), card_id="card1")
        ctx = _ctx(history)
        assert compute_feature("f.card_count_10m", current, ctx) == 1

    def test_card_txn_15m_golden(self):
        base = datetime(2026, 12, 10, 18, 0, 0, tzinfo=DHAKA_TZ)
        history = [
            _event("CARD_TXN", _ts(base, -900), card_id="card1"),
        ]
        current = _event("LOGIN", _ts(base, 0), card_id="card1")
        ctx = _ctx(history)
        assert compute_feature("f.card_txn_15m", current, ctx) == 1

    def test_card_max_30m_golden(self):
        base = datetime(2026, 12, 10, 18, 0, 0, tzinfo=DHAKA_TZ)
        history = [
            _event("CARD_TXN", _ts(base, -1800), card_id="card1", amount=100),
            _event("CARD_TXN", _ts(base, -900), card_id="card1", amount=500),
        ]
        current = _event("LOGIN", _ts(base, 0), card_id="card1")
        ctx = _ctx(history)
        assert compute_feature("f.card_max_30m", current, ctx) == 500

    def test_card_max_120m_includes_current(self):
        base = datetime(2026, 12, 10, 18, 0, 0, tzinfo=DHAKA_TZ)
        history = [
            _event("CARD_TXN", _ts(base, -3600), card_id="card1", amount=100),
        ]
        current = _event("CARD_TXN", _ts(base, 0), card_id="card1", amount=1000)
        ctx = _ctx(history)
        # include_current=True for card_max_120m
        assert compute_feature("f.card_max_120m", current, ctx) == 1000

    def test_card_max_returns_missing_when_none(self):
        base = datetime(2026, 12, 10, 18, 0, 0, tzinfo=DHAKA_TZ)
        current = _event("LOGIN", _ts(base, 0), card_id="card1")
        ctx = _ctx([])
        assert compute_feature("f.card_max_30m", current, ctx) is MISSING

    def test_small_card_10m_golden(self):
        base = datetime(2026, 12, 10, 18, 0, 0, tzinfo=DHAKA_TZ)
        history = [
            _event("CARD_TXN", _ts(base, -600), card_id="card1", amount=50),
            _event("CARD_TXN", _ts(base, -300), card_id="card1", amount=150),  # >100
        ]
        current = _event("LOGIN", _ts(base, 0), card_id="card1")
        ctx = _ctx(history)
        assert compute_feature("f.small_card_10m", current, ctx) == 1


class TestCashFeatures:
    """MFS cash-out features."""

    def test_cashouts_10m_golden(self):
        base = datetime(2026, 12, 10, 18, 0, 0, tzinfo=DHAKA_TZ)
        history = [
            _event("MFS_CASHOUT", _ts(base, -600), account_id="a1"),
        ]
        current = _event("LOGIN", _ts(base, 0), account_id="a1")
        ctx = _ctx(history)
        assert compute_feature("f.cashouts_10m", current, ctx) == 1

    def test_cash_count_60m_same_customer(self):
        base = datetime(2026, 12, 10, 18, 0, 0, tzinfo=DHAKA_TZ)
        history = [
            _event("MFS_CASHOUT", _ts(base, -3600), customer={"id": "c1"}, account_id="a1"),
            _event("MFS_CASHOUT", _ts(base, -1800), customer={"id": "c1"}, account_id="a2"),
        ]
        current = _event("LOGIN", _ts(base, 0), customer={"id": "c1"}, account_id="a3")
        ctx = _ctx(history)
        assert compute_feature("f.cash_count_60m", current, ctx) == 2

    def test_cash_max_45m_golden(self):
        base = datetime(2026, 12, 10, 18, 0, 0, tzinfo=DHAKA_TZ)
        history = [
            _event("MFS_CASHOUT", _ts(base, -2700), account_id="a1", amount=1000),
            _event("MFS_CASHOUT", _ts(base, -900), account_id="a1", amount=5000),
        ]
        current = _event("LOGIN", _ts(base, 0), account_id="a1")
        ctx = _ctx(history)
        assert compute_feature("f.cash_max_45m", current, ctx) == 5000

    def test_cash_max_returns_missing_when_none(self):
        base = datetime(2026, 12, 10, 18, 0, 0, tzinfo=DHAKA_TZ)
        current = _event("LOGIN", _ts(base, 0), account_id="a1")
        ctx = _ctx([])
        assert compute_feature("f.cash_max_45m", current, ctx) is MISSING


class TestTransferFeatures:
    """Transfer-specific features."""

    def test_tr_max_60m_golden(self):
        base = datetime(2026, 12, 10, 18, 0, 0, tzinfo=DHAKA_TZ)
        history = [
            _event("TRANSFER", _ts(base, -3600), account_id="a1", amount=1000),
            _event("TRANSFER", _ts(base, -1800), account_id="a1", amount=5000),
        ]
        current = _event("LOGIN", _ts(base, 0), account_id="a1")
        ctx = _ctx(history)
        assert compute_feature("f.tr_max_60m", current, ctx) == 5000

    def test_tr_max_returns_missing_when_none(self):
        base = datetime(2026, 12, 10, 18, 0, 0, tzinfo=DHAKA_TZ)
        current = _event("LOGIN", _ts(base, 0), account_id="a1")
        ctx = _ctx([])
        assert compute_feature("f.tr_max_60m", current, ctx) is MISSING


class TestDistinctFeatures:
    """Distinct-count features with type-aware equality."""

    def test_agents_90m_golden(self):
        base = datetime(2026, 12, 10, 18, 0, 0, tzinfo=DHAKA_TZ)
        history = [
            _event("MFS_CASHOUT", _ts(base, -3600), account_id="a1", agent_id="agent1"),
            _event("MFS_CASHOUT", _ts(base, -1800), account_id="a1", agent_id="agent2"),
            _event("MFS_CASHOUT", _ts(base, -900), account_id="a1", agent_id="agent1"),  # dup
        ]
        current = _event("MFS_CASHOUT", _ts(base, 0), account_id="a1", agent_id="agent3")
        ctx = _ctx(history)
        # include_current=True, distinct agent_id
        assert compute_feature("f.agents_90m", current, ctx) == 3

    def test_agents_90m_type_aware_distinct(self):
        """agent_id as int vs str should count as distinct."""
        base = datetime(2026, 12, 10, 18, 0, 0, tzinfo=DHAKA_TZ)
        history = [
            _event("MFS_CASHOUT", _ts(base, -3600), account_id="a1", agent_id=123),
            _event("MFS_CASHOUT", _ts(base, -1800), account_id="a1", agent_id="123"),
        ]
        current = _event("MFS_CASHOUT", _ts(base, 0), account_id="a1", agent_id="456")
        ctx = _ctx(history)
        assert compute_feature("f.agents_90m", current, ctx) == 3

    def test_cp_senders_30m_golden(self):
        base = datetime(2026, 12, 10, 18, 0, 0, tzinfo=DHAKA_TZ)
        history = [
            _event("TRANSFER", _ts(base, -1800), account_id="a1", counterparty={"account_id": "cp1"}),
            _event("TRANSFER", _ts(base, -900), account_id="a2", counterparty={"account_id": "cp1"}),
            _event("TRANSFER", _ts(base, -300), account_id="a1", counterparty={"account_id": "cp1"}),  # dup sender
        ]
        current = _event("TRANSFER", _ts(base, 0), account_id="a3", counterparty={"account_id": "cp1"})
        ctx = _ctx(history)
        # include_current=True, distinct account_id
        assert compute_feature("f.cp_senders_30m", current, ctx) == 3

    def test_payers_60m_golden(self):
        base = datetime(2026, 12, 10, 18, 0, 0, tzinfo=DHAKA_TZ)
        history = [
            _event("TRANSFER", _ts(base, -3600), account_id="a1", counterparty={"account_id": "cp1"}),
            _event("TRANSFER", _ts(base, -1800), account_id="a2", counterparty={"account_id": "cp1"}),
        ]
        current = _event("TRANSFER", _ts(base, 0), account_id="a3", counterparty={"account_id": "cp1"})
        ctx = _ctx(history)
        # no current
        assert compute_feature("f.payers_60m", current, ctx) == 2

    def test_senders_15m_includes_current(self):
        base = datetime(2026, 12, 10, 18, 0, 0, tzinfo=DHAKA_TZ)
        history = [
            _event("TRANSFER", _ts(base, -900), account_id="a1", counterparty={"account_id": "cp1"}),
        ]
        current = _event("TRANSFER", _ts(base, 0), account_id="a2", counterparty={"account_id": "cp1"})
        ctx = _ctx(history)
        # include_current=True
        assert compute_feature("f.senders_15m", current, ctx) == 2

    def test_senders_to_cp_60m_includes_current(self):
        base = datetime(2026, 12, 10, 18, 0, 0, tzinfo=DHAKA_TZ)
        history = [
            _event("TRANSFER", _ts(base, -3600), account_id="a1", counterparty={"account_id": "cp1"}),
        ]
        current = _event("TRANSFER", _ts(base, 0), account_id="a2", counterparty={"account_id": "cp1"})
        ctx = _ctx(history)
        # include_current=True
        assert compute_feature("f.senders_to_cp_60m", current, ctx) == 2

    def test_dev_people_60m_golden(self):
        base = datetime(2026, 12, 10, 18, 0, 0, tzinfo=DHAKA_TZ)
        history = [
            _event("LOGIN", _ts(base, -3600), device_id="dev1", customer={"id": "c1"}),
            _event("TRANSFER", _ts(base, -1800), device_id="dev1", customer={"id": "c2"}),
            _event("LOGIN", _ts(base, -900), device_id="dev1", customer={"id": "c1"}),  # dup
        ]
        current = _event("LOGIN", _ts(base, 0), device_id="dev1", customer={"id": "c3"})
        ctx = _ctx(history)
        # include_current=False; distinct customers in history are c1,c2 = 2
        assert compute_feature("f.dev_people_60m", current, ctx) == 2

    def test_devices_60m_golden(self):
        base = datetime(2026, 12, 10, 18, 0, 0, tzinfo=DHAKA_TZ)
        history = [
            _event("LOGIN", _ts(base, -3600), customer={"id": "c1"}, device_id="dev1"),
            _event("LOGIN", _ts(base, -1800), customer={"id": "c1"}, device_id="dev2"),
        ]
        current = _event("LOGIN", _ts(base, 0), customer={"id": "c1"}, device_id="dev3")
        ctx = _ctx(history)
        assert compute_feature("f.devices_60m", current, ctx) == 2


class TestMinsSinceFeatures:
    """Minutes-since features with floor semantics."""

    def test_mins_since_device_change_golden(self):
        base = datetime(2026, 12, 10, 18, 0, 0, tzinfo=DHAKA_TZ)
        history = [
            _event("DEVICE_CHANGE", _ts(base, -3600), customer={"id": "c1"}),  # 60m ago
        ]
        current = _event("LOGIN", _ts(base, 0), customer={"id": "c1"})
        ctx = _ctx(history)
        assert compute_feature("f.mins_since_device_change", current, ctx) == 60

    def test_mins_since_fail_golden(self):
        base = datetime(2026, 12, 10, 18, 0, 0, tzinfo=DHAKA_TZ)
        history = [
            _event("LOGIN", _ts(base, -1800), customer={"id": "c1"}, success=False),  # 30m ago
            _event("LOGIN", _ts(base, -900), customer={"id": "c1"}, success=True),
        ]
        current = _event("LOGIN", _ts(base, 0), customer={"id": "c1"})
        ctx = _ctx(history)
        assert compute_feature("f.mins_since_fail", current, ctx) == 30

    def test_mins_since_login_golden(self):
        base = datetime(2026, 12, 10, 18, 0, 0, tzinfo=DHAKA_TZ)
        history = [
            _event("LOGIN", _ts(base, -1800), customer={"id": "c1"}, success=True),  # 30m ago
        ]
        current = _event("LOGIN", _ts(base, 0), customer={"id": "c1"})
        ctx = _ctx(history)
        assert compute_feature("f.mins_since_login", current, ctx) == 30

    def test_mins_since_out_golden(self):
        base = datetime(2026, 12, 10, 18, 0, 0, tzinfo=DHAKA_TZ)
        history = [
            _event("TRANSFER", _ts(base, -1800), account_id="a1"),  # 30m ago
            _event("CARD_TXN", _ts(base, -900), account_id="a1"),   # 15m ago
        ]
        current = _event("LOGIN", _ts(base, 0), account_id="a1")
        ctx = _ctx(history)
        assert compute_feature("f.mins_since_out", current, ctx) == 15

    def test_mins_since_floor_seconds(self):
        """Floor to whole minutes (59 seconds -> 0 minutes)."""
        base = datetime(2026, 12, 10, 18, 0, 0, tzinfo=DHAKA_TZ)
        history = [
            _event("LOGIN", _ts(base, -59), customer={"id": "c1"}, success=True),  # 59 seconds ago
        ]
        current = _event("LOGIN", _ts(base, 0), customer={"id": "c1"})
        ctx = _ctx(history)
        assert compute_feature("f.mins_since_login", current, ctx) == 0

    def test_mins_since_returns_missing_when_none(self):
        base = datetime(2026, 12, 10, 18, 0, 0, tzinfo=DHAKA_TZ)
        current = _event("LOGIN", _ts(base, 0), customer={"id": "c1"})
        ctx = _ctx([])
        assert compute_feature("f.mins_since_login", current, ctx) is MISSING


class TestLatestFeatures:
    """Latest-value features with no-fallback semantics."""

    def test_last_memo_golden(self):
        base = datetime(2026, 12, 10, 18, 0, 0, tzinfo=DHAKA_TZ)
        history = [
            _event("TRANSFER", _ts(base, -3600), account_id="a1", memo="first"),
            _event("TRANSFER", _ts(base, -1800), account_id="a1", memo="second"),
        ]
        current = _event("LOGIN", _ts(base, 0), account_id="a1")
        ctx = _ctx(history)
        assert compute_feature("f.last_memo", current, ctx) == "second"

    def test_last_memo_no_fallback_when_latest_has_no_memo(self):
        """Latest event has no memo -> MISSING, no fallback to earlier."""
        base = datetime(2026, 12, 10, 18, 0, 0, tzinfo=DHAKA_TZ)
        history = [
            _event("TRANSFER", _ts(base, -3600), account_id="a1", memo="first"),
            _event("TRANSFER", _ts(base, -1800), account_id="a1"),  # no memo
        ]
        current = _event("LOGIN", _ts(base, 0), account_id="a1")
        ctx = _ctx(history)
        assert compute_feature("f.last_memo", current, ctx) is MISSING

    def test_last_out_memo_golden(self):
        base = datetime(2026, 12, 10, 18, 0, 0, tzinfo=DHAKA_TZ)
        history = [
            _event("TRANSFER", _ts(base, -3600), account_id="a1", memo="t1"),
            _event("MFS_CASHOUT", _ts(base, -1800), account_id="a1", memo="m1"),
        ]
        current = _event("LOGIN", _ts(base, 0), account_id="a1")
        ctx = _ctx(history)
        assert compute_feature("f.last_out_memo", current, ctx) == "m1"

    def test_last_reset_method_golden(self):
        base = datetime(2026, 12, 10, 18, 0, 0, tzinfo=DHAKA_TZ)
        history = [
            _event("PASSWORD_RESET", _ts(base, -3600), customer={"id": "c1"}, method="SMS_OTP"),
            _event("PASSWORD_RESET", _ts(base, -1800), customer={"id": "c1"}, method="CALL_CENTER"),
        ]
        current = _event("LOGIN", _ts(base, 0), customer={"id": "c1"})
        ctx = _ctx(history)
        assert compute_feature("f.last_reset_method", current, ctx) == "CALL_CENTER"

    def test_new_device_golden(self):
        base = datetime(2026, 12, 10, 18, 0, 0, tzinfo=DHAKA_TZ)
        history = [
            _event("DEVICE_CHANGE", _ts(base, -3600), customer={"id": "c1"}, new_device_id="dev1"),
            _event("DEVICE_CHANGE", _ts(base, -1800), customer={"id": "c1"}, new_device_id="dev2"),
        ]
        current = _event("LOGIN", _ts(base, 0), customer={"id": "c1"})
        ctx = _ctx(history)
        assert compute_feature("f.new_device", current, ctx) == "dev2"

    def test_latest_returns_missing_when_none(self):
        base = datetime(2026, 12, 10, 18, 0, 0, tzinfo=DHAKA_TZ)
        current = _event("LOGIN", _ts(base, 0), account_id="a1")
        ctx = _ctx([])
        assert compute_feature("f.last_memo", current, ctx) is MISSING


class TestSpecialFeatures:
    """Other features."""

    def test_bills_20m_golden(self):
        base = datetime(2026, 12, 10, 18, 0, 0, tzinfo=DHAKA_TZ)
        history = [
            _event("BILL_PAY", _ts(base, -1200), account_id="a1"),
            _event("BILL_PAY", _ts(base, -600), account_id="a1"),
        ]
        current = _event("LOGIN", _ts(base, 0), account_id="a1")
        ctx = _ctx(history)
        assert compute_feature("f.bills_20m", current, ctx) == 2

    def test_cust_amt_60m_transfer_and_login(self):
        base = datetime(2026, 12, 10, 18, 0, 0, tzinfo=DHAKA_TZ)
        history = [
            _event("TRANSFER", _ts(base, -3600), customer={"id": "c1"}, amount=1000),
            _event("LOGIN", _ts(base, -1800), customer={"id": "c1"}, amount=500),  # login with amount
        ]
        current = _event("LOGIN", _ts(base, 0), customer={"id": "c1"})
        ctx = _ctx(history)
        assert compute_feature("f.cust_amt_60m", current, ctx) == 1500

    def test_cust_amt_60m_skip_no_amount(self):
        base = datetime(2026, 12, 10, 18, 0, 0, tzinfo=DHAKA_TZ)
        history = [
            _event("LOGIN", _ts(base, -1800), customer={"id": "c1"}),  # no amount
        ]
        current = _event("LOGIN", _ts(base, 0), customer={"id": "c1"})
        ctx = _ctx(history)
        assert compute_feature("f.cust_amt_60m", current, ctx) == 0

    def test_dev_big_60m_golden(self):
        base = datetime(2026, 12, 10, 18, 0, 0, tzinfo=DHAKA_TZ)
        history = [
            _event("TRANSFER", _ts(base, -3600), device_id="dev1", amount=5000),
            _event("TRANSFER", _ts(base, -1800), device_id="dev1", amount=15000),  # >=10000
            _event("MFS_CASHOUT", _ts(base, -900), device_id="dev1", amount=20000),  # >=10000
        ]
        current = _event("LOGIN", _ts(base, 0), device_id="dev1")
        ctx = _ctx(history)
        assert compute_feature("f.dev_big_60m", current, ctx) == 2

    def test_dev_fail_30m_golden(self):
        base = datetime(2026, 12, 10, 18, 0, 0, tzinfo=DHAKA_TZ)
        history = [
            _event("LOGIN", _ts(base, -1800), device_id="dev1", success=False),
            _event("LOGIN", _ts(base, -900), device_id="dev1", success=True),
        ]
        current = _event("LOGIN", _ts(base, 0), device_id="dev1")
        ctx = _ctx(history)
        assert compute_feature("f.dev_fail_30m", current, ctx) == 1

    def test_failed_25m_golden(self):
        base = datetime(2026, 12, 10, 18, 0, 0, tzinfo=DHAKA_TZ)
        history = [
            _event("LOGIN", _ts(base, -1500), customer={"id": "c1"}, success=False),
        ]
        current = _event("LOGIN", _ts(base, 0), customer={"id": "c1"})
        ctx = _ctx(history)
        assert compute_feature("f.failed_25m", current, ctx) == 1

    def test_mins_since_reset_golden(self):
        base = datetime(2026, 12, 10, 18, 0, 0, tzinfo=DHAKA_TZ)
        history = [
            _event("PASSWORD_RESET", _ts(base, -3600), customer={"id": "c1"}),
        ]
        current = _event("LOGIN", _ts(base, 0), customer={"id": "c1"})
        ctx = _ctx(history)
        assert compute_feature("f.mins_since_reset", current, ctx) == 60

    def test_mins_since_sim_swap_golden(self):
        base = datetime(2026, 12, 10, 18, 0, 0, tzinfo=DHAKA_TZ)
        history = [
            _event("SIM_SWAP", _ts(base, -1800), customer={"id": "c1"}),
        ]
        current = _event("LOGIN", _ts(base, 0), customer={"id": "c1"})
        ctx = _ctx(history)
        assert compute_feature("f.mins_since_sim_swap", current, ctx) == 30

    def test_out_cnt_60m_golden(self):
        base = datetime(2026, 12, 10, 18, 0, 0, tzinfo=DHAKA_TZ)
        history = [
            _event("TRANSFER", _ts(base, -3600), account_id="a1"),
            _event("MFS_CASHOUT", _ts(base, -1800), account_id="a1"),
            _event("CARD_TXN", _ts(base, -900), account_id="a1"),
            _event("BILL_PAY", _ts(base, -300), account_id="a1"),
        ]
        current = _event("LOGIN", _ts(base, 0), account_id="a1")
        ctx = _ctx(history)
        assert compute_feature("f.out_cnt_60m", current, ctx) == 4

    def test_out_new_sum_90m_golden(self):
        base = datetime(2026, 12, 10, 18, 0, 0, tzinfo=DHAKA_TZ)
        history = [
            _event("TRANSFER", _ts(base, -5400), account_id="a1", amount=1000, counterparty={"first_seen": None}),
            _event("TRANSFER", _ts(base, -3600), account_id="a1", amount=2000, counterparty={"first_seen": "2026-01-01"}),
            _event("TRANSFER", _ts(base, -1800), account_id="a1", amount=3000, counterparty={"first_seen": None}),
        ]
        current = _event("LOGIN", _ts(base, 0), account_id="a1")
        ctx = _ctx(history)
        # Only first_seen missing/null counted
        assert compute_feature("f.out_new_sum_90m", current, ctx) == 4000


class TestUndefinedFeature:
    """Undefined feature names return MISSING."""

    def test_undefined_returns_missing(self):
        base = datetime(2026, 12, 10, 18, 0, 0, tzinfo=DHAKA_TZ)
        current = _event("LOGIN", _ts(base, 0), customer={"id": "c1"})
        ctx = _ctx([])
        assert compute_feature("f.undefined_feature", current, ctx) is MISSING


class TestCurrentEventInclusion:
    """Explicit tests for features where include_current=True."""

    def test_agents_90m_includes_current_when_qualifies(self):
        base = datetime(2026, 12, 10, 18, 0, 0, tzinfo=DHAKA_TZ)
        history = [
            _event("MFS_CASHOUT", _ts(base, -3600), account_id="a1", agent_id="agent1"),
        ]
        current = _event("MFS_CASHOUT", _ts(base, 0), account_id="a1", agent_id="agent2")
        ctx = _ctx(history)
        assert compute_feature("f.agents_90m", current, ctx) == 2

    def test_agents_90m_excludes_current_when_not_mfs_cashout(self):
        base = datetime(2026, 12, 10, 18, 0, 0, tzinfo=DHAKA_TZ)
        history = [
            _event("MFS_CASHOUT", _ts(base, -3600), account_id="a1", agent_id="agent1"),
        ]
        current = _event("LOGIN", _ts(base, 0), account_id="a1")
        ctx = _ctx(history)
        assert compute_feature("f.agents_90m", current, ctx) == 1

    def test_cp_senders_30m_includes_current_when_transfer(self):
        base = datetime(2026, 12, 10, 18, 0, 0, tzinfo=DHAKA_TZ)
        history = [
            _event("TRANSFER", _ts(base, -1800), account_id="a1", counterparty={"account_id": "cp1"}),
        ]
        current = _event("TRANSFER", _ts(base, 0), account_id="a2", counterparty={"account_id": "cp1"})
        ctx = _ctx(history)
        assert compute_feature("f.cp_senders_30m", current, ctx) == 2

    def test_cp_senders_30m_excludes_current_when_not_transfer(self):
        base = datetime(2026, 12, 10, 18, 0, 0, tzinfo=DHAKA_TZ)
        history = [
            _event("TRANSFER", _ts(base, -1800), account_id="a1", counterparty={"account_id": "cp1"}),
        ]
        current = _event("LOGIN", _ts(base, 0), account_id="a1", counterparty={"account_id": "cp1"})
        ctx = _ctx(history)
        assert compute_feature("f.cp_senders_30m", current, ctx) == 1

    def test_card_max_120m_includes_current_when_card_txn(self):
        base = datetime(2026, 12, 10, 18, 0, 0, tzinfo=DHAKA_TZ)
        history = [
            _event("CARD_TXN", _ts(base, -3600), card_id="card1", amount=100),
        ]
        current = _event("CARD_TXN", _ts(base, 0), card_id="card1", amount=1000)
        ctx = _ctx(history)
        assert compute_feature("f.card_max_120m", current, ctx) == 1000

    def test_card_max_120m_excludes_current_when_not_card_txn(self):
        base = datetime(2026, 12, 10, 18, 0, 0, tzinfo=DHAKA_TZ)
        history = [
            _event("CARD_TXN", _ts(base, -3600), card_id="card1", amount=100),
        ]
        current = _event("LOGIN", _ts(base, 0), card_id="card1")
        ctx = _ctx(history)
        assert compute_feature("f.card_max_120m", current, ctx) == 100

    def test_out_sum_30m_inc_includes_current_when_money_out(self):
        base = datetime(2026, 12, 10, 18, 0, 0, tzinfo=DHAKA_TZ)
        history = [
            _event("TRANSFER", _ts(base, -1800), account_id="a1", amount=1000),
        ]
        current = _event("TRANSFER", _ts(base, 0), account_id="a1", amount=5000)
        ctx = _ctx(history)
        assert compute_feature("f.out_sum_30m_inc", current, ctx) == 6000

    def test_out_sum_30m_inc_excludes_current_when_not_money_out(self):
        base = datetime(2026, 12, 10, 18, 0, 0, tzinfo=DHAKA_TZ)
        history = [
            _event("TRANSFER", _ts(base, -1800), account_id="a1", amount=1000),
        ]
        current = _event("LOGIN", _ts(base, 0), account_id="a1")
        ctx = _ctx(history)
        assert compute_feature("f.out_sum_30m_inc", current, ctx) == 1000

    def test_senders_15m_includes_current_when_transfer(self):
        base = datetime(2026, 12, 10, 18, 0, 0, tzinfo=DHAKA_TZ)
        history = [
            _event("TRANSFER", _ts(base, -900), account_id="a1", counterparty={"account_id": "cp1"}),
        ]
        current = _event("TRANSFER", _ts(base, 0), account_id="a2", counterparty={"account_id": "cp1"})
        ctx = _ctx(history)
        assert compute_feature("f.senders_15m", current, ctx) == 2

    def test_senders_15m_excludes_current_when_not_transfer(self):
        base = datetime(2026, 12, 10, 18, 0, 0, tzinfo=DHAKA_TZ)
        history = [
            _event("TRANSFER", _ts(base, -900), account_id="a1", counterparty={"account_id": "cp1"}),
        ]
        current = _event("LOGIN", _ts(base, 0), account_id="a1", counterparty={"account_id": "cp1"})
        ctx = _ctx(history)
        assert compute_feature("f.senders_15m", current, ctx) == 1

    def test_senders_to_cp_60m_includes_current_when_transfer(self):
        base = datetime(2026, 12, 10, 18, 0, 0, tzinfo=DHAKA_TZ)
        history = [
            _event("TRANSFER", _ts(base, -3600), account_id="a1", counterparty={"account_id": "cp1"}),
        ]
        current = _event("TRANSFER", _ts(base, 0), account_id="a2", counterparty={"account_id": "cp1"})
        ctx = _ctx(history)
        assert compute_feature("f.senders_to_cp_60m", current, ctx) == 2

    def test_senders_to_cp_60m_excludes_current_when_not_transfer(self):
        base = datetime(2026, 12, 10, 18, 0, 0, tzinfo=DHAKA_TZ)
        history = [
            _event("TRANSFER", _ts(base, -3600), account_id="a1", counterparty={"account_id": "cp1"}),
        ]
        current = _event("LOGIN", _ts(base, 0), account_id="a1", counterparty={"account_id": "cp1"})
        ctx = _ctx(history)
        assert compute_feature("f.senders_to_cp_60m", current, ctx) == 1


class TestEmptyZeroVsMissing:
    """Features with empty=0 vs empty=MISSING."""

    def test_count_features_return_zero_when_empty(self):
        base = datetime(2026, 12, 10, 18, 0, 0, tzinfo=DHAKA_TZ)
        current = _event("LOGIN", _ts(base, 0), customer={"id": "c1"}, account_id="a1", card_id="card1")
        ctx = _ctx([])
        assert compute_feature("f.failed_logins_20m", current, ctx) == 0
        assert compute_feature("f.out_count_10m", current, ctx) == 0
        assert compute_feature("f.card_30m", current, ctx) == 0

    def test_max_features_return_missing_when_empty(self):
        base = datetime(2026, 12, 10, 18, 0, 0, tzinfo=DHAKA_TZ)
        current = _event("LOGIN", _ts(base, 0), card_id="card1")
        ctx = _ctx([])
        assert compute_feature("f.card_max_30m", current, ctx) is MISSING
        assert compute_feature("f.card_max_120m", current, ctx) is MISSING
        assert compute_feature("f.cash_max_45m", current, ctx) is MISSING
        assert compute_feature("f.tr_max_60m", current, ctx) is MISSING

    def test_latest_features_return_missing_when_empty(self):
        base = datetime(2026, 12, 10, 18, 0, 0, tzinfo=DHAKA_TZ)
        current = _event("LOGIN", _ts(base, 0), account_id="a1")
        ctx = _ctx([])
        assert compute_feature("f.last_memo", current, ctx) is MISSING
        assert compute_feature("f.last_out_memo", current, ctx) is MISSING
        assert compute_feature("f.last_reset_method", current, ctx) is MISSING
        assert compute_feature("f.new_device", current, ctx) is MISSING

    def test_mins_since_features_return_missing_when_empty(self):
        base = datetime(2026, 12, 10, 18, 0, 0, tzinfo=DHAKA_TZ)
        current = _event("LOGIN", _ts(base, 0), customer={"id": "c1"})
        ctx = _ctx([])
        assert compute_feature("f.mins_since_login", current, ctx) is MISSING
        assert compute_feature("f.mins_since_fail", current, ctx) is MISSING
        assert compute_feature("f.mins_since_out", current, ctx) is MISSING


class TestNearDuplicateFamilies:
    """Similar features with different parameters."""

    def test_out_count_variants(self):
        base = datetime(2026, 12, 10, 18, 0, 0, tzinfo=DHAKA_TZ)
        history = [
            _event("TRANSFER", _ts(base, -900), account_id="a1"),
            _event("TRANSFER", _ts(base, -600), account_id="a1"),
            _event("TRANSFER", _ts(base, -300), account_id="a1"),
        ]
        current = _event("LOGIN", _ts(base, 0), account_id="a1")
        ctx = _ctx(history)
        # 10m window: only last 2 (600, 300 sec ago)
        assert compute_feature("f.out_count_10m", current, ctx) == 2
        # 15m window: all 3
        assert compute_feature("f.out_count_15m", current, ctx) == 3
        # 20m window: all 3
        assert compute_feature("f.out_count_20m", current, ctx) == 3

    def test_failed_logins_variants(self):
        base = datetime(2026, 12, 10, 18, 0, 0, tzinfo=DHAKA_TZ)
        history = [
            _event("LOGIN", _ts(base, -30*60), customer={"id": "c1"}, success=False),
            _event("LOGIN", _ts(base, -20*60), customer={"id": "c1"}, success=False),
            _event("LOGIN", _ts(base, -10*60), customer={"id": "c1"}, success=False),
        ]
        current = _event("LOGIN", _ts(base, 0), customer={"id": "c1"})
        ctx = _ctx(history)
        # 20m window [t-20m, t] includes -20m and -10m (boundary inclusive)
        assert compute_feature("f.failed_logins_20m", current, ctx) == 2
        # 30m window includes -30m, -20m, -10m
        assert compute_feature("f.failed_logins_30m", current, ctx) == 3
        assert compute_feature("f.failed_logins_45m", current, ctx) == 3
        assert compute_feature("f.failed_logins_60m", current, ctx) == 3

    def test_out_sum_variants(self):
        base = datetime(2026, 12, 10, 18, 0, 0, tzinfo=DHAKA_TZ)
        history = [
            _event("TRANSFER", _ts(base, -900), account_id="a1", amount=1000),
            _event("TRANSFER", _ts(base, -600), account_id="a1", amount=2000),
            _event("TRANSFER", _ts(base, -300), account_id="a1", amount=3000),
        ]
        current = _event("LOGIN", _ts(base, 0), account_id="a1")
        ctx = _ctx(history)
        assert compute_feature("f.out_sum_15m", current, ctx) == 6000
        assert compute_feature("f.out_sum_30m", current, ctx) == 6000
        assert compute_feature("f.out_sum_60m", current, ctx) == 6000
        assert compute_feature("f.out_sum_90m", current, ctx) == 6000


if __name__ == "__main__":
    pytest.main([__file__, "-v"])