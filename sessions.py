"""Per-night session state (Problem Statement sections 2, 6 and 7.7).

One :class:`Session` is one simulated night, keyed by ``session_id``;
nothing carries over between nights.  A session is created from the
``config`` of its SESSION_START event (section 7.7) and keeps every
piece of state the pipeline, rules and ordering layers need for that
night, so several nights can run at the same time without sharing
anything (sections 2 and 6).

Concurrency: all per-session serialisation happens under
``session.lock`` with ``session.cond`` built on that same lock.  The
lock/condition are created in the constructor; on Python 3.12 asyncio
locks do not bind to an event loop at creation time, so constructing a
session outside a running loop is safe.
"""

from __future__ import annotations

import asyncio
from typing import Any

from models import AccountState, OrderingState

__all__ = ["Session", "SessionRegistry"]


class Session:
    """All state for one night (one ``session_id``).

    Attributes:
        session_id: The night's identifier (envelope, PS section 7.2).
        config: The SESSION_START ``config`` mapping (section 7.7),
            kept as supplied (``{}`` when no usable mapping was given).
        accounts: ``account_id -> AccountState`` built from
            ``config["accounts"]``.  Each account starts with
            ``opening == ledger == available == balance`` (sections
            7.7 and 10.1).
        customer_to_account: ``customer_id -> account_id`` from the
            same config list (each customer owns exactly one account,
            section 7.5).
        ruleset: The live ruleset mapping, or ``None`` when the night
            has no compiled rules (allowed: after a failed
            SESSION_START compilation the night exists with config and
            accounts but no rules, Rule Language section 1.8).  Initially
            ``config.get("rules")`` when that is a mapping.
        default_outcome: The live ruleset's ``default`` mapping
            (``{"decision": ..., "reason": ...}``, Rule Language
            section 1.2), or ``None`` when there is no ruleset/default.
            Kept alongside ``ruleset`` because a night whose rules
            failed to compile still answers rule-engine events with the
            ruleset's default (Rule Language section 1.8).
        history: Every valid, non-duplicate event already processed
            this night, in seq order (Rule Language section 1.6).
        beneficiary_adds: BENEFICIARY_ADD events seen this night, in
            processing order, for ``mins_since_beneficiary_add``
            style facts (Rule Language section 1.5).
        confirmed_fraud: Payee account ids confirmed as fraudsters by
            an analyst FRAUD verdict on a transfer (PS section 10.4).
        capacity: ``(dhaka_date_string, hour)`` -> number of final
            HOLDs taken in that Dhaka hour (PS section 10.3), keyed by
            the tuple ``(YYYY-MM-DD, hour 0-23)`` so two events at the
            same hour on different dates never share capacity.  Never
            decremented during the hour, not even when a hold is
            resolved.
        ordering: The :class:`~models.OrderingState` for this night.
        ended: ``True`` once SESSION_END has been processed.
        lock: The session's asyncio lock serialising its pipeline.
        cond: ``asyncio.Condition`` built on ``lock``, used by the
            ordering layer to wait for a seq's turn.
    """

    session_id: str
    config: dict[str, Any]
    accounts: dict[str, AccountState]
    customer_to_account: dict[str, str]
    ruleset: dict[str, Any] | None
    default_outcome: dict[str, Any] | None
    history: list[dict[str, Any]]
    beneficiary_adds: list[dict[str, Any]]
    confirmed_fraud: set[str]
    capacity: dict[tuple[str, int], int]
    ordering: OrderingState
    ended: bool
    lock: asyncio.Lock
    cond: asyncio.Condition

    def __init__(self, session_id: str, config: dict[str, Any] | None = None) -> None:
        self.session_id = session_id
        self.config: dict[str, Any] = config if isinstance(config, dict) else {}

        # Accounts from config["accounts"] (PS section 7.7).  Validation
        # has normally already run, so entries are well-formed; anything
        # unusable is skipped rather than raising out of a constructor
        # the HTTP layer depends on.
        self.accounts: dict[str, AccountState] = {}
        self.customer_to_account: dict[str, str] = {}
        raw_accounts = self.config.get("accounts")
        if isinstance(raw_accounts, list):
            for entry in raw_accounts:
                if not isinstance(entry, dict):
                    continue
                account_id = entry.get("account_id")
                if not isinstance(account_id, str):
                    continue
                customer_id = entry.get("customer_id")
                if not isinstance(customer_id, str):
                    customer_id = ""
                balance = entry.get("balance", 0)
                if isinstance(balance, bool) or not isinstance(balance, int):
                    balance = 0
                self.accounts[account_id] = AccountState(
                    account_id=account_id,
                    customer_id=customer_id,
                    opening=balance,
                    ledger=balance,
                    available=balance,
                )
                if customer_id:
                    self.customer_to_account[customer_id] = account_id

        # Live ruleset + its default (Rule Language sections 1.1-1.2).
        # ``None`` is allowed and means "no rules" (section 1.8).
        rules_candidate = self.config.get("rules")
        if isinstance(rules_candidate, dict):
            self.ruleset: dict[str, Any] | None = rules_candidate
            default_candidate = rules_candidate.get("default")
            self.default_outcome: dict[str, Any] | None = (
                default_candidate if isinstance(default_candidate, dict) else None
            )
        else:
            self.ruleset = None
            self.default_outcome = None

        self.history: list[dict[str, Any]] = []
        self.beneficiary_adds: list[dict[str, Any]] = []
        self.confirmed_fraud: set[str] = set()
        self.capacity: dict[tuple[str, int], int] = {}
        self.ordering: OrderingState = OrderingState()
        self.ended: bool = False
        self.lock: asyncio.Lock = asyncio.Lock()
        self.cond: asyncio.Condition = asyncio.Condition(self.lock)

    def __repr__(self) -> str:
        return (
            f"Session(session_id={self.session_id!r}, "
            f"accounts={len(self.accounts)}, ended={self.ended})"
        )


class SessionRegistry:
    """All live sessions, keyed by ``session_id``.

    Sessions are never evicted (PS section 4: the service must stay up
    for the whole 48-hour evaluation window, and section 6: a duplicate
    or late copy may still arrive for any earlier night), so this is a
    plain dict with no TTL, size cap or eviction of any kind.

    ``create`` is idempotent for an id that already exists: a duplicate
    SESSION_START delivery (section 6) must not wipe the night's
    accounts, history or ordering state, so the existing session is
    returned unchanged.
    """

    def __init__(self) -> None:
        self._sessions: dict[str, Session] = {}
        # Public alias over the same dict, for layers that prefer to
        # inspect the registry contents directly.
        self.sessions: dict[str, Session] = self._sessions

    def create(self, session_id: str, config: dict[str, Any] | None = None) -> Session:
        """Return the session for *session_id*, creating it if needed.

        Builds the session from *config* (PS section 7.7) on first
        creation; if the id already has a session it is returned as-is
        (see the class docstring on duplicate SESSION_START).
        """
        existing = self._sessions.get(session_id)
        if existing is not None:
            return existing
        session = Session(session_id, config)
        self._sessions[session_id] = session
        return session

    def get(self, session_id: str) -> Session | None:
        """Return the session for *session_id*, or ``None`` if unknown."""
        return self._sessions.get(session_id)

    def __len__(self) -> int:
        return len(self._sessions)

    def __contains__(self, session_id: object) -> bool:
        return session_id in self._sessions
