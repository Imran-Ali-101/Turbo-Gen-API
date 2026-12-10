"""Messy-delivery sequencer (Problem Statement sections 6, 6.2, 8.4).

Events of a night may arrive late, twice, out of order, or never
(PS section 6).  :func:`submit_event` puts each night back in order:
every ``seq`` is handed to the pipeline at most once, strictly in
``seq`` order, under ``session.lock``; duplicates are replayed from
the stored response, late copies are ``STALE_SEQ``, same-``seq``
different-payload copies are ``PAYLOAD_MISMATCH``, and a missing
``seq`` is given up after the gap timeout so the night never waits
forever for an event that is lost (sections 6.2 and 8.4).

Design: a condition-based wait on ``session.cond`` (built on
``session.lock``) with a per-waiter timeout -- no timer tasks are
created, so nothing can leak (``OrderingState.gap_task`` stays
``None``).  All state transitions happen while holding the lock:
buffering a future ``seq``, claiming ``next_seq``, processing it,
storing the response (only for status 200/422), advancing
``next_seq``, giving up a missing ``seq``, and notifying waiters.
The gap wait for a buffered event is at most
``min(gap_timeout_ms / 1000, deadline - now - 0.25)`` seconds; give-up
therefore happens exactly at the gap timeout normally, and earlier
only when the caller's deadline forces it.  Each missing ``seq``
gets its own fresh gap window when it becomes ``next_seq``.
"""

from __future__ import annotations

import asyncio
import copy
import hashlib
import json
from collections.abc import Awaitable, Callable
from typing import TYPE_CHECKING, Any

from models import OrderingState, StoredResponse

if TYPE_CHECKING:  # avoids a runtime import cycle for the annotation
    from sessions import Session

__all__ = ["payload_fingerprint", "submit_event"]

#: Reserve kept back from a waiter's deadline when computing how long
#: it may wait for a gap, so the event can still be processed and the
#: response returned before the deadline (and the 8 s HTTP timeout).
_DEADLINE_RESERVE_S = 0.25

_DEFAULT_GAP_TIMEOUT_MS = 1500


def payload_fingerprint(event: dict) -> str:
    """Fingerprint an event payload, ignoring delivery metadata.

    SHA-256 (hex) of the canonical JSON of *event* -- sorted keys,
    compact separators, ``ensure_ascii=False`` -- with the TOP-LEVEL
    ``received_at`` key removed (PS section 7.2: delivery metadata,
    never part of the payload).  Every other field, including any
    nested ``received_at`` keys, is compared.  *event* is not mutated.
    Two deliveries of the same ``seq`` with equal fingerprints are the
    same event (a duplicate); differing fingerprints are a
    ``PAYLOAD_MISMATCH`` (PS section 8.4).
    """
    payload = {key: value for key, value in event.items() if key != "received_at"}
    canonical = json.dumps(
        payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _gap_timeout_seconds(session: Any) -> float:
    """Gap timeout in seconds from ``session.config`` (PS 7.7, 6.2).

    Falls back to the standard 1500 ms when the config value is
    missing or unusable; a configured ``0`` means give up instantly.
    """
    config = getattr(session, "config", None)
    value: Any = _DEFAULT_GAP_TIMEOUT_MS
    if isinstance(config, dict):
        value = config.get("gap_timeout_ms", _DEFAULT_GAP_TIMEOUT_MS)
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return _DEFAULT_GAP_TIMEOUT_MS / 1000.0
    if value < 0:
        return _DEFAULT_GAP_TIMEOUT_MS / 1000.0
    return float(value) / 1000.0


def _get_ordering(session: Any) -> OrderingState:
    """Return ``session.ordering``, creating it if a stub session lacks one."""
    ordering = getattr(session, "ordering", None)
    if ordering is None:
        ordering = OrderingState()
        try:
            session.ordering = ordering
        except Exception:
            pass
    return ordering


def _get_cond(session: Any) -> asyncio.Condition:
    """Return the condition built on ``session.lock``.

    A real :class:`~sessions.Session` already carries ``cond`` built on
    its lock; the fallback (cached back onto the session, so all
    waiters share one condition) only serves stub sessions.
    """
    cond = getattr(session, "cond", None)
    if cond is None:
        cond = asyncio.Condition(session.lock)
        try:
            session.cond = cond
        except Exception:
            pass
    return cond


def _buffered_fingerprint(buffered_event: Any) -> str | None:
    """Fingerprint of a buffered entry, or ``None`` if it is not an event dict."""
    if isinstance(buffered_event, dict):
        return payload_fingerprint(buffered_event)
    return None


async def submit_event(
    session: Session,
    event: dict,
    process_fn: Callable[[Any, dict], Awaitable[tuple[int, dict]]],
    *,
    deadline: float,
) -> tuple[int, dict]:
    """Submit one delivery and return ``(status, body)`` for it.

    *process_fn* is an ``async def process_fn(session, event) ->
    (status, body)`` called at most once per ``seq``, in ``seq``
    order, while holding ``session.lock``.  *deadline* is an absolute
    ``asyncio.get_running_loop().time()`` value; no wait in here holds
    past it (a gap is given up early when the deadline forces it -- see
    the module docstring), so every waiter returns well before an
    8-second HTTP timeout.

    Behaviour (PS sections 6 and 8.4): a stored duplicate replays its
    stored ``(status, body)`` verbatim (a copy, so callers cannot
    corrupt the store); a duplicate of a buffered or in-progress
    ``seq`` waits for the same eventual outcome; the same ``seq``
    with a different payload fingerprint is
    ``(409, {"error": "PAYLOAD_MISMATCH"})`` and never overwrites
    anything; a ``seq`` in ``gave_up`` or below ``next_seq`` with no
    stored response is ``(409, {"error": "STALE_SEQ"})``.  Responses
    are stored only for status 200 or 422; 400/409 (and internal
    failures) are never stored, but processing still advances
    ``next_seq`` so the night can never deadlock on one ``seq`` -- a
    raising *process_fn* yields ``(500, {"error": "INTERNAL"})`` for
    that delivery and the night moves on.
    """
    # Defensive envelope check: main validates before submitting, but a
    # seq we cannot schedule must not crash the sequencer.
    if not isinstance(event, dict):
        return (400, {"error": "INVALID_FIELD"})
    seq = event.get("seq")
    if isinstance(seq, bool) or not isinstance(seq, int) or seq < 1:
        return (400, {"error": "INVALID_FIELD"})

    fingerprint = payload_fingerprint(event)
    loop = asyncio.get_running_loop()
    ordering = _get_ordering(session)
    cond = _get_cond(session)
    gap_timeout_s = _gap_timeout_seconds(session)

    # The gap window this waiter is currently timing for one specific
    # missing next_seq; reset whenever next_seq changes so consecutive
    # missing seqs each get a full gap window.
    waiting_for_next: int | None = None
    gap_deadline_at: float | None = None

    async with cond:
        while True:
            # --- duplicate of an already-processed seq: replay/mismatch
            stored = ordering.stored.get(seq)
            if stored is not None:
                if stored.payload_fp != fingerprint:
                    return (409, {"error": "PAYLOAD_MISMATCH"})
                return (stored.status, copy.deepcopy(stored.body))

            # --- duplicate of a buffered seq: mismatch is rejected
            #     immediately; a matching duplicate falls through to wait.
            buffered_event = ordering.buffer.get(seq)
            if buffered_event is not None:
                if _buffered_fingerprint(buffered_event) != fingerprint:
                    return (409, {"error": "PAYLOAD_MISMATCH"})

            # --- late copy: given up, or the night moved past it
            if seq in ordering.gave_up:
                return (409, {"error": "STALE_SEQ"})
            if seq < ordering.next_seq and seq not in ordering.in_progress:
                return (409, {"error": "STALE_SEQ"})

            # --- our turn: claim and process, exactly once, in order
            if seq == ordering.next_seq and seq not in ordering.in_progress:
                # A buffered entry (ours or a matching duplicate's,
                # waiting on the condition) is the canonical event.
                event_to_process = ordering.buffer.pop(seq, event)
                ordering.in_progress.add(seq)
                try:
                    result = await process_fn(session, event_to_process)
                except asyncio.CancelledError:
                    # Task cancelled mid-processing: free the session
                    # (advance, nothing stored) before propagating.
                    ordering.in_progress.discard(seq)
                    if ordering.next_seq == seq:
                        ordering.next_seq = seq + 1
                    cond.notify_all()
                    raise
                except Exception:
                    status, body = 500, {"error": "INTERNAL"}
                else:
                    try:
                        status, body = result
                    except (TypeError, ValueError):
                        status, body = 500, {"error": "INTERNAL"}
                    if (
                        isinstance(status, bool)
                        or not isinstance(status, int)
                        or not isinstance(body, dict)
                    ):
                        status, body = 500, {"error": "INTERNAL"}
                if status in (200, 422):
                    ordering.stored[seq] = StoredResponse(
                        status=status,
                        body=copy.deepcopy(body),
                        payload_fp=payload_fingerprint(event_to_process),
                    )
                ordering.in_progress.discard(seq)
                if ordering.next_seq == seq:
                    ordering.next_seq = seq + 1
                # No await between advancing and notifying: waiters can
                # only observe the completed transition, then the
                # buffered next seq claims its own turn.
                cond.notify_all()
                return (status, body)

            # --- not our turn yet: buffer (unless a processor already
            #     holds this seq) and wait for our turn.
            if seq not in ordering.in_progress and seq not in ordering.buffer:
                ordering.buffer[seq] = event

            now = loop.time()
            next_seq = ordering.next_seq
            gap_missing = (
                bool(ordering.buffer)
                and next_seq not in ordering.buffer
                and next_seq not in ordering.in_progress
            )
            if gap_missing:
                if waiting_for_next != next_seq:
                    waiting_for_next = next_seq
                    gap_deadline_at = now + gap_timeout_s
                # Give up exactly at the gap deadline, or earlier only
                # when this waiter's own deadline budget forces it.
                if now >= (gap_deadline_at or now) or now >= deadline - _DEADLINE_RESERVE_S:
                    ordering.gave_up.add(next_seq)
                    ordering.next_seq = next_seq + 1
                    waiting_for_next = None
                    gap_deadline_at = None
                    cond.notify_all()
                    continue
                wait_timeout = min(
                    (gap_deadline_at or now) - now,
                    deadline - _DEADLINE_RESERVE_S - now,
                )
            else:
                # next_seq is buffered (its waiter will claim it) or is
                # being processed: no gap to time out, just wait for
                # progress, but never past our own deadline.
                waiting_for_next = None
                gap_deadline_at = None
                if now >= deadline:
                    return (500, {"error": "INTERNAL"})
                wait_timeout = deadline - now

            if wait_timeout <= 0:  # pragma: no cover - guarded above
                continue
            # asyncio.Condition.wait() takes no timeout on Python 3.12,
            # so wrap it in wait_for: on timeout the inner wait is
            # cancelled and Condition.wait's cleanup re-acquires the
            # lock before TimeoutError propagates, leaving us holding
            # the lock exactly as after a notify.  The loop then
            # re-evaluates the ordering state from scratch.
            try:
                await asyncio.wait_for(cond.wait(), timeout=wait_timeout)
            except TimeoutError:
                pass
