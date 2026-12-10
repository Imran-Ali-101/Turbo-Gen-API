"""Core data model for the Night Watch fraud engine.

Pure standard-library types shared by the session, validation, evaluator
and HTTP layers.  No framework imports belong here.

Rule-language background (Rule Language section 1.5): a rule leaf reads a
fact by a dotted path.  A path that is absent in an event, or whose value
is ``null``, is *missing*; an empty string ``""`` is present.  The two
path helpers in this module encode the two views of that rule which the
rest of the engine needs:

* :func:`raw_path` -- structural access: ``MISSING`` only when the path
  cannot be walked (a key is absent, or an intermediate value is not a
  mapping).  A present ``null`` is preserved, which is how a caller can
  tell "key present with value null" (for example
  ``counterparty.first_seen`` in Problem Statement section 7.6, where the
  key is required but the value may be null) from "key absent".
* :func:`fact_path` -- rule-fact access (Rule Language section 1.5):
  ``MISSING`` when the path is absent *or* resolves to ``None``.  Every
  other value -- including ``""``, ``0`` and ``False`` -- is present.
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
from typing import Any

__all__ = [
    "MISSING",
    "MissingType",
    "is_missing",
    "raw_path",
    "fact_path",
    "AccountState",
    "HoldMeta",
    "StoredResponse",
    "OrderingState",
    "ack_body",
    "error_body",
]


class _MissingType:
    """Type of the :data:`MISSING` singleton (Rule Language section 1.5).

    Exactly one instance ever exists, so callers must compare with
    ``is`` / :func:`is_missing`, never with ``==`` against some sentinel
    value.  It is falsy so accidental boolean use degrades to "absent",
    but identity checks are the intended test.
    """

    __slots__ = ()

    _instance: _MissingType | None = None

    def __new__(cls) -> _MissingType:
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance  # type: ignore[return-value]

    def __repr__(self) -> str:
        return "MISSING"

    def __bool__(self) -> bool:
        return False

    def __copy__(self) -> _MissingType:
        return self

    def __deepcopy__(self, memo: dict[int, Any]) -> _MissingType:
        return self


#: Public alias for the sentinel's type, for annotations by other layers.
MissingType = _MissingType

#: The one missing-value sentinel.  Absent from an event (or, for
#: :func:`fact_path`, present-but-null) is represented by this object,
#: never by ``None`` -- ``None`` itself is a meaningful present value
#: for :func:`raw_path` (Problem Statement sections 7.3 and 7.6).
MISSING = _MissingType()


def is_missing(value: Any) -> bool:
    """Return ``True`` only when *value* is the :data:`MISSING` singleton."""
    return value is MISSING


def raw_path(obj: Any, dotted: str) -> Any:
    """Walk a dotted path through nested mappings, preserving nulls.

    Returns the value at *dotted*, or :data:`MISSING` only when the path
    is absent: *obj* is not a mapping at some step, or a key is not
    present.  A present ``None`` is returned as ``None`` (Problem
    Statement section 7.6 makes ``counterparty.first_seen`` the canonical
    case: the key is required, its value may be null).  Array elements
    cannot be addressed (Rule Language section 1.5), so a list anywhere
    along the path makes the rest of the path missing.
    """
    if not isinstance(dotted, str) or not dotted:
        return MISSING
    current: Any = obj
    for part in dotted.split("."):
        if not isinstance(current, dict):
            return MISSING
        if part not in current:
            return MISSING
        current = current[part]
    return current


def fact_path(obj: Any, dotted: str) -> Any:
    """Walk a dotted path the way rule facts do (Rule Language 1.5).

    Returns :data:`MISSING` when the path is absent in *obj* or resolves
    to ``None``.  Any other value -- including the empty string ``""``,
    ``0`` and ``False`` -- is present and returned unchanged.
    """
    value = raw_path(obj, dotted)
    if value is MISSING or value is None:
        return MISSING
    return value


@dataclass
class AccountState:
    """Mutable state of one ``A-`` account for the rest of its night.

    Balances (Problem Statement sections 7.7 and 10.1): ``opening`` is
    the balance from ``config.accounts``; ``ledger`` tracks money that
    has finally moved (approved debits, captures, credits); ``available``
    is ``ledger`` minus amounts reserved by open holds, and is the
    balance the pipeline checks funds against (section 10.2 step 3) and
    reports as ``account.balance`` / ``balance_after``.

    ``open_holds`` maps a held event's ``seq`` to its reserved amount.
    ``hold_meta`` maps the same ``seq`` to that hold's metadata (a
    plain dict, or a :class:`HoldMeta` record -- the dataclass does not
    coerce values) so an analyst verdict (section 10.4) can release or
    capture a hold long after the original event was processed.
    """

    account_id: str
    customer_id: str
    opening: int = 0
    ledger: int = 0
    available: int = 0
    frozen: bool = False
    open_holds: dict[int, int] = field(default_factory=dict)
    hold_meta: dict[int, dict] = field(default_factory=dict)


@dataclass
class HoldMeta:
    """Book-keeping for one open hold, keyed by the held event's ``seq``.

    ``ts`` is the held event's timestamp as carried by the event layer
    (the raw ``YYYY-MM-DDTHH:MM:SS+06:00`` string, or a parsed datetime
    if the caller parsed it -- the dataclass does not coerce it).
    ``hour`` is the Dhaka hour (0-23) of the held event, which is the
    hour whose analyst capacity the hold consumed (Problem Statement
    section 10.3).  ``internal``/``receiver_account`` describe an
    INTERNAL transfer so a LEGIT verdict can credit the receiver
    (section 10.4); ``payee`` is the transfer's
    ``counterparty.account_id`` (``None`` for non-transfer holds).
    """

    seq: int
    ts: Any = None
    hour: int = 0
    internal: bool = False
    receiver_account: str | None = None
    payee: str | None = None


@dataclass
class StoredResponse:
    """The first response given for a ``seq``, kept for exact replay.

    A duplicate delivery is answered with exactly this response even if
    the rules have changed since (Problem Statement section 6).
    ``payload_fp`` is a fingerprint of the event payload that produced
    it; the same ``seq`` arriving with a different fingerprint is a
    ``PAYLOAD_MISMATCH`` (section 8.4).  The fingerprint's concrete form
    (hash, canonical JSON string, ...) is the ordering layer's choice,
    hence ``Any`` -- it is only ever compared for equality.
    """

    status: int
    body: dict[str, Any]
    payload_fp: Any = None


@dataclass
class OrderingState:
    """Per-session ordering machinery for messy delivery (PS section 6).

    ``next_seq`` is the seq whose turn is next (the first seq not yet
    processed, given up on, or in progress).  ``buffer`` holds
    out-of-order events waiting for their turn, keyed by ``seq``.
    ``stored`` maps each processed ``seq`` to its :class:`StoredResponse`
    for duplicate replay and payload-mismatch detection.  ``gave_up``
    holds seqs abandoned after the gap timeout (a later copy is
    ``STALE_SEQ``, section 8.4).  ``in_progress`` holds seqs currently
    being processed by a concurrent request.  ``gap_task`` is the
    pending gap-timeout task for the current gap, if any.
    """

    next_seq: int = 1
    buffer: dict[int, Any] = field(default_factory=dict)
    stored: dict[int, StoredResponse] = field(default_factory=dict)
    gave_up: set[int] = field(default_factory=set)
    in_progress: set[int] = field(default_factory=set)
    gap_task: asyncio.Task[Any] | None = None


def ack_body() -> dict[str, Any]:
    """Return the plain ACK body (Problem Statement section 8.2).

    A fresh dict with fresh lists on every call, so callers may mutate
    the result without corrupting a shared constant.  The value is
    exactly ``{"decision":"ACK","reason_codes":["NONE"],
    "matched_rules":[],"actions":[]}`` -- no ``balance_after``,
    ``facts`` or ``explanation`` keys.
    """
    return {
        "decision": "ACK",
        "reason_codes": ["NONE"],
        "matched_rules": [],
        "actions": [],
    }


def error_body(code: str) -> dict[str, Any]:
    """Return an error body ``{"error": code}`` (PS section 8.4)."""
    return {"error": code}
