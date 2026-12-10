"""Ledger and balance mechanics (Problem Statement sections 10.1, 10.3-10.5).

Pure, synchronous helpers over :class:`~models.AccountState` and
:class:`~sessions.Session`.  No framework imports, no I/O.

Key rules encoded here:
- Available balance = opening + credits - approved debits - open holds (PS 10.1).
- A HOLD reserves funds (available down, ledger unchanged); a FRAUD verdict
  releases the hold (available back up); a LEGIT verdict captures it
  (ledger down, available unchanged).  Repeated verdicts change nothing.
- Analyst capacity is per Dhaka hour (date+hour).  It is consumed only when a
  HOLD survives; it is never decremented, not even when a hold is resolved.
- A frozen account blocks only new money-out (PS 10.5); money-in still credits.
"""

from __future__ import annotations

from datetime import datetime
from typing import Any
from zoneinfo import ZoneInfo

from models import AccountState
from sessions import Session

__all__ = [
    "account",
    "credit",
    "debit",
    "reserve",
    "release",
    "capture",
    "hour_key",
    "capacity_available",
    "consume_capacity",
    "freeze",
    "is_internal",
    "apply_verdict",
]

_DHAKA = ZoneInfo("Asia/Dhaka")
_MONEY_OUT_TYPES = frozenset({"TRANSFER", "MFS_CASHOUT", "CARD_TXN", "BILL_PAY"})


def account(session: Session, account_id: Any) -> AccountState:
    """Return the :class:`AccountState` for *account_id*.

    Raises ``KeyError`` only when the account is unknown.  Callers that need a
    defensive fallback (e.g. malformed input) should check membership first.
    """
    return session.accounts[account_id]


def credit(session: Session, account_id: Any, amount: int) -> None:
    """Money in: ledger += amount, available += amount (PS 10.1)."""
    acct = account(session, account_id)
    acct.ledger += amount
    acct.available += amount


def debit(session: Session, account_id: Any, amount: int) -> None:
    """Approved money-out: ledger -= amount, available -= amount (PS 10.1)."""
    acct = account(session, account_id)
    acct.ledger -= amount
    acct.available -= amount


def reserve(session: Session, account_id: Any, seq: int, amount: int, meta: dict) -> None:
    """Place a HOLD: available -= amount, record the open hold (PS 10.1/10.3).

    ``meta`` is stored as-is so a later analyst verdict can resolve the hold.
    """
    acct = account(session, account_id)
    acct.available -= amount
    acct.open_holds[seq] = amount
    acct.hold_meta[seq] = meta


def release(session: Session, account_id: Any, seq: int) -> None:
    """FRAUD verdict on an open hold: available += amount, remove hold (PS 10.4).

    No-op if the hold is not open.
    """
    acct = account(session, account_id)
    amount = acct.open_holds.pop(seq, None)
    if amount is None:
        # Ensure no stale meta lingers if somehow present.
        acct.hold_meta.pop(seq, None)
        return
    acct.available += amount
    acct.hold_meta.pop(seq, None)


def capture(session: Session, account_id: Any, seq: int) -> None:
    """LEGIT verdict on an open hold: ledger -= amount, remove hold (PS 10.4).

    Available is unchanged (it was already reduced at reserve time). No-op if
    the hold is not open.
    """
    acct = account(session, account_id)
    amount = acct.open_holds.pop(seq, None)
    if amount is None:
        acct.hold_meta.pop(seq, None)
        return
    acct.ledger -= amount
    acct.hold_meta.pop(seq, None)


def _parse_ts(ts: Any) -> datetime:
    """Parse an event timestamp.

    Accepts the canonical ``YYYY-MM-DDTHH:MM:SS+06:00`` form (PS 7.2) and any
    ISO-8601 string ``datetime.fromisoformat`` understands.  The result is
    converted to Asia/Dhaka for hour/capacity decisions.
    """
    if isinstance(ts, datetime):
        dt = ts
    elif isinstance(ts, str):
        # Python 3.11+ fromisoformat handles "+06:00" offsets.
        dt = datetime.fromisoformat(ts)
    else:
        raise ValueError(f"unsupported timestamp: {ts!r}")
    if dt.tzinfo is None:
        # Timestamps are defined as +06:00; treat naive as Dhaka.
        dt = dt.replace(tzinfo=_DHAKA)
    return dt.astimezone(_DHAKA)


def hour_key(ts: Any) -> tuple[str, int]:
    """Return the Dhaka (date, hour) key for *ts* (PS 10.3).

    The date is ``YYYY-MM-DD`` in Asia/Dhaka; hour is 0-23 in Asia/Dhaka.
    """
    dt = _parse_ts(ts)
    return (dt.date().isoformat(), dt.hour)


def _capacity_limit(session: Session) -> int:
    limit = session.config.get("hold_capacity_per_hour", 0)
    if isinstance(limit, bool) or not isinstance(limit, int):
        return 0
    return limit


def capacity_available(session: Session, ts: Any) -> bool:
    """True when the analysts can still take a HOLD in *ts*'s Dhaka hour."""
    key = hour_key(ts)
    used = session.capacity.get(key, 0)
    if isinstance(used, bool) or not isinstance(used, int):
        used = 0
    return used < _capacity_limit(session)


def consume_capacity(session: Session, ts: Any) -> None:
    """Consume one HOLD slot in *ts*'s Dhaka hour (PS 10.3)."""
    key = hour_key(ts)
    used = session.capacity.get(key, 0)
    if isinstance(used, bool) or not isinstance(used, int):
        used = 0
    session.capacity[key] = used + 1


def freeze(session: Session, account_id: Any) -> None:
    """Freeze *account_id* (PS 10.5). Idempotent."""
    acct = session.accounts.get(account_id)
    if acct is None:
        return
    acct.frozen = True


def is_internal(event: dict[str, Any]) -> bool:
    """True when the event is an INTERNAL-rail transfer (PS 7.4 / 10.2)."""
    return event.get("rail") == "INTERNAL"


def _find_original(session: Session, ref_seq: Any) -> dict[str, Any] | None:
    """Find the original event by seq in session.history."""
    if isinstance(ref_seq, bool) or not isinstance(ref_seq, int):
        return None
    for ev in session.history:
        if ev.get("seq") == ref_seq:
            return ev
    return None


def apply_verdict(session: Session, event: dict[str, Any]) -> None:
    """Apply an ANALYST_VERDICT (PS 10.4).

    Rules:
    - Locate the original event by ``ref_seq`` in ``session.history`` and its
      stored response in ``session.ordering.stored``.
    - If the stored decision is HOLD and the hold is still open: FRAUD ->
      release; LEGIT -> capture and, for an INTERNAL transfer, credit the
      receiver (``counterparty.account_id``).
    - Otherwise no money effect.
    - A FRAUD verdict on a processed TRANSFER also adds its
      ``counterparty.account_id`` to ``session.confirmed_fraud`` whatever that
      transfer's decision was.
    - Repeated verdicts change nothing more. Never touch capacity.
    """
    ref_seq = event.get("ref_seq")
    original = _find_original(session, ref_seq)
    if original is None:
        return

    verdict = event.get("verdict")

    # FRAUD on a processed TRANSFER marks the payee regardless of the
    # transfer's decision (PS 10.4).  Adding to a set is naturally idempotent.
    if verdict == "FRAUD" and original.get("type") == "TRANSFER":
        cp = original.get("counterparty")
        if isinstance(cp, dict):
            payee = cp.get("account_id")
            if isinstance(payee, str) and payee:
                session.confirmed_fraud.add(payee)

    # Money effect only when the original stored decision was HOLD and the hold
    # is still open.
    stored = session.ordering.stored.get(ref_seq)
    if stored is None:
        return
    body = stored.body if isinstance(stored.body, dict) else {}
    if body.get("decision") != "HOLD":
        return

    account_id = original.get("account_id")
    if not isinstance(account_id, str) or account_id not in session.accounts:
        return
    acct = session.accounts[account_id]
    if ref_seq not in acct.open_holds:
        # Hold already resolved (repeated verdict or otherwise) -> no money effect.
        return

    meta = acct.hold_meta.get(ref_seq)
    meta_dict: dict[str, Any] = meta if isinstance(meta, dict) else {}

    if verdict == "FRAUD":
        release(session, account_id, ref_seq)
        return

    if verdict == "LEGIT":
        capture(session, account_id, ref_seq)
        # For an INTERNAL transfer, credit the receiver on LEGIT capture.
        if original.get("type") == "TRANSFER" and is_internal(original):
            receiver = meta_dict.get("receiver")
            if not isinstance(receiver, str) or not receiver:
                cp = original.get("counterparty")
                if isinstance(cp, dict):
                    receiver = cp.get("account_id")
            if isinstance(receiver, str) and receiver and receiver in session.accounts:
                amount = original.get("amount")
                if isinstance(amount, int) and not isinstance(amount, bool) and amount > 0:
                    credit(session, receiver, amount)
        return
    # Unknown verdict value: no money effect (defensive; validation should prevent).
