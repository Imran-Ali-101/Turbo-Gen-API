"""Tests for ordering.py (Problem Statement sections 6, 6.2 and 8.4).

Plain pytest plus ``asyncio.run`` per test (no pytest-asyncio needed).
Sessions use a small ``gap_timeout_ms`` (50 ms unless a test says
otherwise) so gap tests are fast; the deadline-pressure test uses a
large gap on purpose.  Every concurrent scenario is also wrapped in a
``wait_for`` guard so a sequencer bug fails fast instead of hanging.
"""

from __future__ import annotations

import asyncio
import copy
import hashlib
import json
import random
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ordering import payload_fingerprint, submit_event  # noqa: E402
from sessions import Session  # noqa: E402

TS = "2026-12-10T23:20:00+06:00"


def make_session(gap_timeout_ms: int = 50) -> Session:
    return Session(
        "S-test",
        {
            "gap_timeout_ms": gap_timeout_ms,
            "hold_capacity_per_hour": 5,
            "accounts": [
                {"account_id": "A-1", "customer_id": "C-1", "balance": 100000}
            ],
            "rules": {},
        },
    )


def make_event(seq: int, **extra) -> dict:
    event = {
        "session_id": "S-test",
        "seq": seq,
        "type": "LOGIN",
        "ts": TS,
        "received_at": TS,
    }
    event.update(extra)
    return event


class Recorder:
    """A process_fn double: records seqs in call order, replays outcomes."""

    def __init__(self, outcomes=None):
        self.calls: list[int] = []
        self.outcomes = outcomes or {}
        self.version = 1

    async def __call__(self, session, event):
        seq = event["seq"]
        self.calls.append(seq)
        await asyncio.sleep(0)
        outcome = self.outcomes.get(seq)
        if callable(outcome):
            return outcome(self, session, event)
        if isinstance(outcome, BaseException):
            raise outcome
        if outcome is not None:
            status, body = outcome
            return status, copy.deepcopy(body)
        return (200, {"decision": "ACK", "seq": seq})


def deadline(seconds: float = 5.0) -> float:
    return asyncio.get_running_loop().time() + seconds


async def submit(session, event, proc, seconds: float = 5.0):
    return await submit_event(session, event, proc, deadline=deadline(seconds))


def submit_task(session, event, proc, seconds: float = 5.0) -> asyncio.Task:
    return asyncio.create_task(
        submit_event(session, event, proc, deadline=deadline(seconds))
    )


# ---------------------------------------------------------------------------
# payload_fingerprint
# ---------------------------------------------------------------------------


def test_fingerprint_matches_manual_canonical_form():
    event = make_event(1, memo="ক্যাশ bonus", amount=100)
    payload = {k: v for k, v in event.items() if k != "received_at"}
    expected = hashlib.sha256(
        json.dumps(
            payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False
        ).encode("utf-8")
    ).hexdigest()
    assert payload_fingerprint(event) == expected


def test_fingerprint_ignores_only_top_level_received_at():
    base = make_event(1, meta={"received_at": "nested"})
    redelivered = make_event(1, meta={"received_at": "nested"})
    redelivered["received_at"] = "2026-12-10T23:59:59+06:00"
    assert payload_fingerprint(base) == payload_fingerprint(redelivered)

    nested_changed = make_event(1, meta={"received_at": "other"})
    assert payload_fingerprint(base) != payload_fingerprint(nested_changed)

    changed = make_event(1, meta={"received_at": "nested"}, amount=2)
    assert payload_fingerprint(base) != payload_fingerprint(changed)


def test_fingerprint_key_order_irrelevant_and_event_not_mutated():
    event = make_event(1, b=2, a=1)
    snapshot = copy.deepcopy(event)
    reordered = dict(reversed(list(event.items())))
    assert payload_fingerprint(event) == payload_fingerprint(reordered)
    assert event == snapshot


# ---------------------------------------------------------------------------
# Basic ordering
# ---------------------------------------------------------------------------


def test_in_order_processing():
    async def scenario():
        session = make_session()
        proc = Recorder()
        results = [await submit(session, make_event(seq), proc) for seq in (1, 2, 3)]
        assert results == [
            (200, {"decision": "ACK", "seq": seq}) for seq in (1, 2, 3)
        ]
        assert proc.calls == [1, 2, 3]
        assert session.ordering.next_seq == 4
        assert set(session.ordering.stored) == {1, 2, 3}

    asyncio.run(scenario())


def test_out_of_order_wave_4_then_3():
    async def scenario():
        session = make_session()
        proc = Recorder()
        await submit(session, make_event(1), proc)
        await submit(session, make_event(2), proc)

        task4 = submit_task(session, make_event(4), proc)
        await asyncio.sleep(0.02)  # let seq 4 buffer
        assert not task4.done()
        assert proc.calls == [1, 2]

        result3 = await submit(session, make_event(3), proc)
        result4 = await asyncio.wait_for(task4, timeout=2)
        assert result3 == (200, {"decision": "ACK", "seq": 3})
        assert result4 == (200, {"decision": "ACK", "seq": 4})
        assert proc.calls == [1, 2, 3, 4]  # processed in seq order
        assert session.ordering.gave_up == set()

    asyncio.run(scenario())


def test_gap_is_given_up_then_later_events_processed():
    async def scenario():
        session = make_session(gap_timeout_ms=50)
        proc = Recorder()
        await submit(session, make_event(1), proc)

        loop = asyncio.get_running_loop()
        start = loop.time()
        result3 = await asyncio.wait_for(
            submit(session, make_event(3), proc), timeout=2
        )
        elapsed = loop.time() - start
        assert result3 == (200, {"decision": "ACK", "seq": 3})
        assert proc.calls == [1, 3]
        assert session.ordering.gave_up == {2}
        assert session.ordering.next_seq == 4
        # Gave up at (about) the gap timeout: not instantly, not slowly.
        assert 0.04 <= elapsed < 1.0

    asyncio.run(scenario())


def test_late_copy_after_give_up_is_stale():
    async def scenario():
        session = make_session(gap_timeout_ms=50)
        proc = Recorder()
        await submit(session, make_event(1), proc)
        await submit(session, make_event(3), proc)  # gives up seq 2

        result = await submit(session, make_event(2), proc)
        assert result == (409, {"error": "STALE_SEQ"})
        assert proc.calls == [1, 3]  # never processed late

    asyncio.run(scenario())


def test_no_give_up_when_gap_fills_before_timeout():
    async def scenario():
        session = make_session(gap_timeout_ms=50)
        proc = Recorder()
        task3 = submit_task(session, make_event(3), proc)
        await asyncio.sleep(0.01)
        await submit(session, make_event(1), proc)
        await submit(session, make_event(2), proc)
        result3 = await asyncio.wait_for(task3, timeout=2)
        assert result3[0] == 200
        assert proc.calls == [1, 2, 3]
        assert session.ordering.gave_up == set()

    asyncio.run(scenario())


def test_no_timer_and_no_task_leaks_when_nothing_buffered():
    async def scenario():
        session = make_session(gap_timeout_ms=50)
        proc = Recorder()
        await submit(session, make_event(1), proc)
        await asyncio.sleep(0.15)  # > gap: nothing must be given up
        assert session.ordering.next_seq == 2
        assert session.ordering.gave_up == set()
        pending = [
            task
            for task in asyncio.all_tasks()
            if task is not asyncio.current_task() and not task.done()
        ]
        assert pending == []

    asyncio.run(scenario())


# ---------------------------------------------------------------------------
# Duplicates: replay, mismatch, buffered and in-progress
# ---------------------------------------------------------------------------


def test_duplicate_replays_stored_response_even_after_rules_change():
    async def scenario():
        session = make_session()
        proc = Recorder(
            outcomes={
                1: lambda rec, sess, ev: (
                    200,
                    {"decision": "APPROVE", "rules_version": rec.version},
                )
            }
        )
        first = await submit(session, make_event(1), proc)
        assert first == (200, {"decision": "APPROVE", "rules_version": 1})

        # Rules change (and the first caller mutates its body copy):
        proc.version = 2
        first[1]["rules_version"] = 999

        duplicate = make_event(1)
        duplicate["received_at"] = "2026-12-11T00:00:00+06:00"  # same payload
        replay = await submit(session, duplicate, proc)
        assert replay == (200, {"decision": "APPROVE", "rules_version": 1})
        assert proc.calls == [1]

    asyncio.run(scenario())


def test_payload_mismatch_after_stored_never_overwrites():
    async def scenario():
        session = make_session()
        proc = Recorder()
        await submit(session, make_event(1, amount=100), proc)

        mismatch = await submit(session, make_event(1, amount=200), proc)
        assert mismatch == (409, {"error": "PAYLOAD_MISMATCH"})
        assert proc.calls == [1]

        replay = await submit(session, make_event(1, amount=100), proc)
        assert replay == (200, {"decision": "ACK", "seq": 1})
        assert proc.calls == [1]

    asyncio.run(scenario())


def test_duplicate_while_buffered_resolves_to_same_response():
    async def scenario():
        session = make_session(gap_timeout_ms=50)
        proc = Recorder()
        task_a = submit_task(session, make_event(3), proc)
        await asyncio.sleep(0.01)
        dup = make_event(3)
        dup["received_at"] = "2026-12-11T00:00:00+06:00"  # same payload
        task_b = submit_task(session, dup, proc)
        await asyncio.sleep(0.01)
        assert not task_a.done() and not task_b.done()
        assert proc.calls == []

        await submit(session, make_event(1), proc)
        await submit(session, make_event(2), proc)
        result_a, result_b = await asyncio.wait_for(
            asyncio.gather(task_a, task_b), timeout=2
        )
        assert result_a == result_b == (200, {"decision": "ACK", "seq": 3})
        assert proc.calls == [1, 2, 3]  # seq 3 processed exactly once

    asyncio.run(scenario())


def test_payload_mismatch_while_buffered_rejected_immediately():
    async def scenario():
        session = make_session(gap_timeout_ms=50)
        proc = Recorder()
        task3 = submit_task(session, make_event(3, amount=100), proc)
        await asyncio.sleep(0.01)

        mismatch = await asyncio.wait_for(
            submit(session, make_event(3, amount=999), proc), timeout=2
        )
        assert mismatch == (409, {"error": "PAYLOAD_MISMATCH"})
        assert not task3.done()  # rejected before seq 3 was processed
        assert proc.calls == []

        await submit(session, make_event(1), proc)
        await submit(session, make_event(2), proc)
        assert (await asyncio.wait_for(task3, timeout=2))[0] == 200
        assert proc.calls == [1, 2, 3]

    asyncio.run(scenario())


def test_duplicate_while_in_progress_waits_then_replays():
    async def scenario():
        session = make_session()
        started = asyncio.Event()
        release = asyncio.Event()
        calls: list[int] = []

        async def proc(sess, event):
            calls.append(event["seq"])
            started.set()
            await release.wait()
            return (200, {"decision": "ACK", "seq": event["seq"]})

        first = submit_task(session, make_event(1), proc)
        await asyncio.wait_for(started.wait(), timeout=2)
        dup = make_event(1)
        dup["received_at"] = "2026-12-11T00:00:00+06:00"
        duplicate = submit_task(session, dup, proc)
        await asyncio.sleep(0.05)
        assert not duplicate.done()  # waits for the in-progress seq
        release.set()
        result_first, result_dup = await asyncio.wait_for(
            asyncio.gather(first, duplicate), timeout=2
        )
        assert result_first == result_dup == (200, {"decision": "ACK", "seq": 1})
        assert calls == [1]

    asyncio.run(scenario())


def test_payload_mismatch_while_in_progress():
    async def scenario():
        session = make_session()
        started = asyncio.Event()
        release = asyncio.Event()
        calls: list[int] = []

        async def proc(sess, event):
            calls.append(event["seq"])
            started.set()
            await release.wait()
            return (200, {"decision": "ACK", "seq": event["seq"]})

        first = submit_task(session, make_event(1, amount=100), proc)
        await asyncio.wait_for(started.wait(), timeout=2)
        duplicate = submit_task(session, make_event(1, amount=200), proc)
        await asyncio.sleep(0.05)
        release.set()
        result_first, result_dup = await asyncio.wait_for(
            asyncio.gather(first, duplicate), timeout=2
        )
        assert result_first[0] == 200
        assert result_dup == (409, {"error": "PAYLOAD_MISMATCH"})
        assert calls == [1]

    asyncio.run(scenario())


# ---------------------------------------------------------------------------
# Stored vs unstored statuses, failures, deadlines, bursts
# ---------------------------------------------------------------------------


def test_422_response_is_stored_and_replayed():
    async def scenario():
        session = make_session()
        proc = Recorder(
            outcomes={
                1: (422, {"error": "COMPILATION_FAILED"}),
                2: (200, {"decision": "ACK", "seq": 2}),
            }
        )
        first = await submit(session, make_event(1), proc)
        assert first == (422, {"error": "COMPILATION_FAILED"})
        replay = await submit(session, make_event(1), proc)
        assert replay == first
        assert proc.calls == [1]
        assert session.ordering.stored[1].status == 422
        assert session.ordering.next_seq == 2  # a 422 takes its seq's turn
        assert (await submit(session, make_event(2), proc))[0] == 200

    asyncio.run(scenario())


def test_400_response_never_stored_but_night_moves_on():
    async def scenario():
        session = make_session()
        proc = Recorder(
            outcomes={
                1: (400, {"error": "MISSING_FIELD"}),
                2: (200, {"decision": "ACK", "seq": 2}),
            }
        )
        result = await submit(session, make_event(1), proc)
        assert result == (400, {"error": "MISSING_FIELD"})
        assert 1 not in session.ordering.stored
        assert session.ordering.next_seq == 2
        assert (await submit(session, make_event(2), proc))[0] == 200
        # A later copy of the unstored seq is stale, not reprocessed.
        assert await submit(session, make_event(1), proc) == (
            409,
            {"error": "STALE_SEQ"},
        )
        assert proc.calls == [1, 2]

    asyncio.run(scenario())


def test_process_exception_returns_500_and_does_not_deadlock():
    async def scenario():
        session = make_session()
        proc = Recorder(outcomes={1: RuntimeError("boom")})
        result = await submit(session, make_event(1), proc)
        assert result == (500, {"error": "INTERNAL"})
        assert session.ordering.stored == {}
        assert session.ordering.next_seq == 2
        assert session.ordering.in_progress == set()
        assert (await submit(session, make_event(2), proc)) == (
            200,
            {"decision": "ACK", "seq": 2},
        )
        assert proc.calls == [1, 2]

    asyncio.run(scenario())


def test_deadline_pressure_gives_up_gap_early():
    async def scenario():
        session = make_session(gap_timeout_ms=1500)
        proc = Recorder()
        loop = asyncio.get_running_loop()
        start = loop.time()
        result = await asyncio.wait_for(
            submit_event(
                session, make_event(2), proc, deadline=loop.time() + 0.35
            ),
            timeout=2,
        )
        elapsed = loop.time() - start
        assert result == (200, {"decision": "ACK", "seq": 2})
        assert proc.calls == [2]
        assert session.ordering.gave_up == {1}
        # Early give-up at deadline-0.25s, well before the 1500 ms gap.
        assert elapsed < 1.0

    asyncio.run(scenario())


def test_deadline_pressure_skips_multiple_missing_seqs():
    async def scenario():
        session = make_session(gap_timeout_ms=1500)
        proc = Recorder()
        loop = asyncio.get_running_loop()
        result = await asyncio.wait_for(
            submit_event(
                session, make_event(4), proc, deadline=loop.time() + 0.35
            ),
            timeout=2,
        )
        assert result == (200, {"decision": "ACK", "seq": 4})
        assert proc.calls == [4]
        assert session.ordering.gave_up == {1, 2, 3}
        assert session.ordering.next_seq == 5

    asyncio.run(scenario())


def test_concurrent_burst_of_30_shuffled_submissions():
    async def scenario():
        session = make_session(gap_timeout_ms=50)
        proc = Recorder()
        seqs = list(range(1, 31))
        random.Random(20261210).shuffle(seqs)
        tasks = [submit_task(session, make_event(seq), proc) for seq in seqs]
        results = await asyncio.wait_for(asyncio.gather(*tasks), timeout=5)
        by_seq = {event_seq: result for event_seq, result in zip(seqs, results)}
        for seq in range(1, 31):
            assert by_seq[seq] == (200, {"decision": "ACK", "seq": seq})
        assert proc.calls == list(range(1, 31))  # once each, in seq order
        assert session.ordering.next_seq == 31
        assert len(session.ordering.stored) == 30
        assert session.ordering.gave_up == set()

    asyncio.run(scenario())


def test_submit_rejects_event_without_usable_seq():
    async def scenario():
        session = make_session()
        proc = Recorder()
        assert await submit(session, {"type": "LOGIN"}, proc) == (
            400,
            {"error": "INVALID_FIELD"},
        )
        assert await submit(session, make_event(True), proc) == (
            400,
            {"error": "INVALID_FIELD"},
        )
        assert proc.calls == []

    asyncio.run(scenario())


def test_capacity_is_keyed_by_date_and_hour():
    # Task 1 (sessions.py): the capacity key space is (date_str, hour).
    annotation = Session.__annotations__["capacity"]
    assert "tuple[str, int]" in annotation
    session = make_session()
    session.capacity[("2026-12-10", 23)] = 1
    session.capacity[("2026-12-11", 23)] = 1  # same hour, different date
    assert session.capacity[("2026-12-10", 23)] == 1
    assert session.capacity[("2026-12-11", 23)] == 1
