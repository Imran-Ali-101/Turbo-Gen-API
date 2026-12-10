"""Black-box Night 0 replay harness for the Night Watch hackathon service.

Usage:
    python3 tests/replay_night0.py --base-url http://127.0.0.1:8000 --night night_0.json

CLI arguments:
    --base-url      Base URL of the service (e.g. http://127.0.0.1:8000)
    --night         Path to the night JSON file (e.g. night_0.json)
    --self-test     Run a tiny unit test (wave ordering) instead of a full replay
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import threading
from pathlib import Path
from typing import Any, List, Tuple

import httpx


# ---------------------------------------------------------------------------
# Types
# ---------------------------------------------------------------------------

Delivery = dict[str, Any]
Wave = dict[str, Any]
ExpectedDelivery = dict[str, Any]


# ---------------------------------------------------------------------------
# Wave ordering
# ---------------------------------------------------------------------------

def compute_replay_order(
    deliveries: List[Delivery], waves: List[Wave]
) -> List[int]:
    """Determine the order in which to replay deliveries, respecting waves.

    Algorithm (matching the spec: "seq" deliveries in file order, one at a time;
    for an "ooo" wave, collect the block and send in waves[].order with at most
    100 ms stagger; send the remaining deliveries in file order):

      1. Iterate the deliveries list in file order.
      2. When a "seq" delivery is encountered, emit its seq immediately.
      3. When an "ooo" delivery is encountered that has not yet been emitted,
         emit the entire block belonging to that "ooo" wave in the order given
         by the matching wave's ``order`` list.  Skip those seqs when they
         appear later in the file.
      4. Any deliveries not covered by any wave are emitted in their original
         file order after all waves have been processed.

    The result is a list of ``seq`` integers describing the replay sequence.
    SEQ 1 (SESSION_START) is always first; the function returns the full order
    including seq 1 so the caller can skip it if already sent.
    """
    # Build a map from (block, seq) -> delivery for fast lookup of ooo blocks.
    # Also index deliveries by seq.
    by_seq: dict[int, Delivery] = {d["event"]["seq"]: d for d in deliveries}

    # Group "ooo" deliveries by block number, preserving file order within each block.
    ooo_by_block: dict[int, List[Delivery]] = {}
    for d in deliveries:
        if d.get("wave") == "ooo":
            block = d.get("block", 0)
            ooo_by_block.setdefault(block, []).append(d)

    # Determine which wave order applies to each block.
    # Waves are processed in the order they appear; the first wave matching a block wins.
    block_order: dict[int, List[int]] = {}
    seen_blocks: set[int] = set()
    for wave in waves:
        kind = wave.get("kind", "")
        if kind == "ooo":
            order_list = wave.get("order", [])
            # Associate this wave's order with any blocks that haven't been assigned yet.
            for block in ooo_by_block:
                if block not in seen_blocks:
                    block_order[block] = order_list
                    seen_blocks.add(block)

    # Build the replay order by scanning deliveries in file order.
    order: List[int] = []
    emitted: set[int] = set()

    for d in deliveries:
        seq = d["event"]["seq"]
        if seq in emitted:
            continue  # already emitted as part of an ooo block

        wave = d.get("wave", "seq")
        if wave == "seq":
            # "seq" deliveries are emitted in file order.
            order.append(seq)
            emitted.add(seq)
        elif wave == "ooo":
            block = d.get("block", 0)
            # If this block has a wave order and we haven't emitted this block yet:
            if block in block_order:
                order_list = block_order[block]
                # Emit the block's deliveries in the wave's specified order.
                for wanted_seq in order_list:
                    if wanted_seq in by_seq and wanted_seq not in emitted:
                        delivery = by_seq[wanted_seq]
                        order.append(wanted_seq)
                        emitted.add(wanted_seq)
                # If order_list is empty, emit all deliveries in this block in file order.
                if not order_list:
                    for od in ooo_by_block.get(block, []):
                        if od["event"]["seq"] not in emitted:
                            order.append(od["event"]["seq"])
                            emitted.add(od["event"]["seq"])
            else:
                # No wave order defined for this block: emit in file order.
                for od in ooo_by_block.get(block, []):
                    if od["event"]["seq"] not in emitted:
                        order.append(od["event"]["seq"])
                        emitted.add(od["event"]["seq"])

    # Append any remaining deliveries (those not covered by any wave) in file order.
    for d in deliveries:
        seq = d["event"]["seq"]
        if seq not in emitted:
            order.append(seq)
            emitted.add(seq)

    return order


# ---------------------------------------------------------------------------
# Comparison helpers
# ---------------------------------------------------------------------------

def compare_delivery(
    actual: httpx.Response,
    expected: ExpectedDelivery,
) -> Tuple[bool, str | None]:
    """Compare an actual delivery response against the expected one.

    Returns (passed, first_mismatch) where *first_mismatch* is a string
    describing the first field that differs, or ``None`` if the delivery passes.

    Comparison rules (per the problem statement Section 8):
      - HTTP status must match exactly.
      - Body fields: decision, reason_codes, matched_rules, actions,
        balance_after must match exactly.
      - Every key of expected ``facts`` must be present and equal in the
        actual response (extra keys in actual are ignored).
      - The ``explanation`` key is ignored (not graded).
    """
    # Check HTTP status
    expected_status = expected["status"]
    if actual.status_code != expected_status:
        return False, f"status: expected {expected_status}, got {actual.status_code}"

    body = actual.json()

    # Check top-level body fields: decision, reason_codes, matched_rules, actions, balance_after
    expected_body = expected["body"]
    for field in ("decision", "reason_codes", "matched_rules", "actions", "balance_after"):
        if field not in expected_body:
            continue
        exp_val = expected_body[field]
        if field not in body:
            return False, f"body.{field}: missing, expected {exp_val!r}"
        act_val = body[field]
        if act_val != exp_val:
            return False, f"body.{field}: expected {exp_val!r}, got {act_val!r}"

    # Check "facts": every key of expected "facts" exactly (ignore extra keys)
    expected_facts = expected_body.get("facts", {})
    actual_facts = body.get("facts", {})
    for key in expected_facts:
        if key not in actual_facts:
            return False, f"facts[{key!r}]: missing, expected {expected_facts[key]!r}"
        if actual_facts[key] != expected_facts[key]:
            return False, f"facts[{key!r}]: expected {expected_facts[key]!r}, got {actual_facts[key]!r}"

    # Ignore "explanation" if present (not graded)

    return True, None


# ---------------------------------------------------------------------------
# CLI + main
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Night 0 black-box replay harness"
    )
    parser.add_argument(
        "--base-url",
        help="Base URL of the service (e.g. http://127.0.0.1:8000)",
    )
    parser.add_argument(
        "--night",
        help="Path to the night JSON file (e.g. night_0.json)",
    )
    parser.add_argument(
        "--self-test",
        action="store_true",
        help="Run a tiny unit test for wave ordering instead of a full replay",
    )
    return parser.parse_args()


def wait_for_health(base_url: str, timeout_s: int = 90) -> None:
    """Wait until GET /health returns 200 {"status":"ok"} or timeout."""
    deadline = time.monotonic() + timeout_s
    with httpx.Client() as client:
        while time.monotonic() < deadline:
            try:
                r = client.get(f"{base_url}/health")
                if r.status_code == 200 and r.json().get("status") == "ok":
                    return
            except Exception:
                pass
            time.sleep(1)
    raise RuntimeError(f"Health check did not become ready within {timeout_s}s")


def send_decide(base_url: str, event: dict[str, Any], timeout_s: int = 8) -> httpx.Response:
    """Send one event to POST /decide and return the response."""
    with httpx.Client(timeout=timeout_s) as client:
        return client.post(f"{base_url}/decide", json=event)


def replay_full(night_path: Path, base_url: str) -> None:
    """Run the full Night 0 replay against the service."""

    night_data = json.loads(night_path.read_text(encoding="utf-8"))
    waves = night_data.get("waves", [])
    deliveries = night_data.get("deliveries", [])

    # Build a map from seq -> expected delivery
    expected_by_seq: dict[int, ExpectedDelivery] = {
        d["event"]["seq"]: d for d in deliveries
    }

    # Compute replay order (includes seq 1 at position 0)
    order = compute_replay_order(deliveries, waves)

    # Wait for health
    print(f"Waiting for health at {base_url}...")
    wait_for_health(base_url)
    print("Health OK. Sending SESSION_START first...")

    # Send SESSION_START (seq 1) alone, wait for response
    seq1_expected = expected_by_seq.get(1)
    if seq1_expected is None:
        print("ERROR: SESSION_START (seq 1) not found in night data", file=sys.stderr)
        sys.exit(1)

    seq1_delivery = next(d for d in deliveries if d["event"]["seq"] == 1)
    print(f"Sending SESSION_START (seq=1)...")
    resp1 = send_decide(base_url, seq1_delivery["event"])

    # Measure latency for SESSION_START
    latency1_ms = resp1.elapsed.total_seconds() * 1000
    passed1, mismatch1 = compare_delivery(resp1, seq1_expected)
    status_str1 = "PASS" if passed1 else "FAIL"

    # Print SESSION_RESULT line (single line per delivery)
    mismatch_detail1 = f" — first_mismatch: {mismatch1}" if mismatch1 else ""
    print(f"seq=1 status={resp1.status_code} {status_str1}{mismatch_detail1} latency={latency1_ms:.2f}ms")

    # If there's only SESSION_START, we're done after the summary
    # (order includes seq 1, so remaining count is len(order) - 1)
    remaining = len(order) - 1  # exclude seq 1 which was already sent

    if remaining == 0:
        print(f"Summary: 1/1 deliveries passed")
        print(f"Max latency: {max(latency1_ms, 0.0):.2f}ms")
        sys.exit(0 if passed1 else 1)

    # Replay the remaining deliveries in wave order
    # The order list includes seq 1 at index 0; we'll skip it
    print(f"Replaying {remaining} deliveries in wave order: {order[1:]}...\n")

    total = len(order)  # includes SESSION_START (seq 1), so 7 total
    passed_count = 1 if passed1 else 0
    max_latency = latency1_ms

    # Track which deliveries are part of an "ooo" wave for stagger purposes
    # Determine the set of seqs that are in ooo blocks
    ooo_seqs: set[int] = set()
    for d in deliveries:
        if d.get("wave") == "ooo":
            ooo_seqs.add(d["event"]["seq"])

    # Stagger counter: track the last ooo seq sent
    last_ooo_seq: int | None = None
    # Track which ooO block seqs have been processed by concurrent sending
    processed_ooo_seqs: set[int] = set()

    for i, seq in enumerate(order):
        # Skip SESSION_START (seq 1) which was already sent
        if seq == 1:
            continue
        # Skip seqs already processed by concurrent ooo block sending
        if seq in processed_ooo_seqs:
            continue

        expected_del = expected_by_seq.get(seq)
        if expected_del is None:
            print(f"seq={seq}: expected delivery not found in night data — FAIL")
            # Still try to send; report as connection/error failure
            try:
                delivery = next(d for d in deliveries if d["event"]["seq"] == seq)
                resp = send_decide(base_url, delivery["event"])
                latency_ms = resp.elapsed.total_seconds() * 1000
                max_latency = max(max_latency, latency_ms)
                print(f"  seq={seq} status={resp.status_code} FAIL — expected not found latency={latency_ms:.2f}ms")
                passed_count += 0
            except Exception as e:
                print(f"  seq={seq} FAIL — connection error latency=8000.00ms")
                passed_count += 0
                max_latency = max(max_latency, 8000.0)
            continue

        delivery = next(d for d in deliveries if d["event"]["seq"] == seq)

        # If this is an "ooo" delivery and its block hasn't been handled
        # concurrently yet, send all deliveries in the block concurrently
        # with at most 100 ms stagger between start times.
        if seq in ooo_seqs:
            delivery_block = delivery.get("block")
            if delivery_block is not None and not (frozenset(
                d["event"]["seq"] for d in deliveries
                if d.get("block") == delivery_block and d.get("wave") == "ooo"
            ) & processed_ooo_seqs):
                # Determine each delivery's stagger position from wave order
                wave_order = [w.get("order", []) for w in waves if w.get("kind") == "ooo"]
                wave_order = wave_order[0] if wave_order else []
                seq_to_pos = {seq: i for i, seq in enumerate(wave_order)}

                block_deliveries = [
                    d for d in deliveries
                    if d.get("block") == delivery_block and d.get("wave") == "ooo"
                ]

                results: dict[int, dict[str, Any]] = {}

                def send_and_compare(d, pos):
                    time.sleep(pos * 0.05)  # 50 ms stagger per position
                    try:
                        resp = send_decide(base_url, d["event"])
                        expected = expected_by_seq[d["event"]["seq"]]
                        passed, _ = compare_delivery(resp, expected)
                        latency_ms = resp.elapsed.total_seconds() * 1000
                        results[d["event"]["seq"]] = {
                            "passed": passed,
                            "latency_ms": latency_ms,
                            "status_code": resp.status_code,
                        }
                    except Exception:
                        results[d["event"]["seq"]] = {
                            "passed": False,
                            "latency_ms": 8000.0,
                            "status_code": 0,
                        }

                threads = []
                for idx, d in enumerate(block_deliveries):
                    pos = seq_to_pos.get(d["event"]["seq"], idx)
                    t = threading.Thread(target=send_and_compare, args=(d, pos))
                    threads.append(t)

                for t in threads:
                    t.start()
                for t in threads:
                    t.join()

                # Process results in canonical seq order, updating counts/latency
                for seq_val in sorted(results.keys()):
                    res = results[seq_val]
                    passed = res["passed"]
                    latency_ms = res["latency_ms"]
                    status_code = res["status_code"]
                    status_str = "PASS" if passed else "FAIL"
                    # Update main loop counters
                    if passed:
                        passed_count += 1
                    max_latency = max(max_latency, latency_ms)
                    print(f"seq={seq_val} status={status_code} {status_str} latency={latency_ms:.2f}ms")

                # Mark all seqs in this block as processed so the loop skips them
                processed_ooo_seqs.update(
                    d["event"]["seq"] for d in block_deliveries
                )
                last_ooo_seq = seq if seq in ooo_seqs else last_ooo_seq
                continue
            # If block already handled concurrently, fall through; the
            # top-of-loop processed_ooo_seqs check will skip remaining seqs.

        # Original stagger check (now effectively a no-op since we handle
        # concurrency via processed_ooo_seqs tracking above).
        if seq in ooo_seqs and last_ooo_seq is not None:
            pass

        start = time.monotonic()
        try:
            resp = send_decide(base_url, delivery["event"])
            latency_s = time.monotonic() - start
            latency_ms = latency_s * 1000
        except Exception as e:
            # Handle connection errors per delivery as FAIL without crashing
            latency_ms = 8000.0
            print(f"  seq={seq} FAIL — connection error: {e} latency=8000.00ms")
            passed_count += 0
            max_latency = max(max_latency, latency_ms)
            # Still print the summary line format
            print(f"seq={seq} status=?? FAIL — first_mismatch: connection error latency={latency_ms:.2f}ms")
            max_latency = max(max_latency, latency_ms)
            last_ooo_seq = seq if seq in ooo_seqs else last_ooo_seq
            continue

        latency_ms = (time.monotonic() - start) * 1000
        max_latency = max(max_latency, latency_ms)
        last_ooo_seq = seq if seq in ooo_seqs else last_ooo_seq

        passed, mismatch = compare_delivery(resp, expected_del)
        status_str = "PASS" if passed else "FAIL"

        # Build the mismatch detail string
        if mismatch:
            mismatch_detail = f" — first_mismatch: {mismatch}"
        else:
            mismatch_detail = ""

        print(f"seq={seq} status={resp.status_code} {status_str}{mismatch_detail} latency={latency_ms:.2f}ms")

        if passed:
            passed_count += 1

    # Print final summary
    print(f"\nSummary: {passed_count}/{total} deliveries passed")
    print(f"Max latency: {max_latency:.2f}ms")

    # Exit code 0 only if every delivery passes
    sys.exit(0 if passed_count == total else 1)


def run_self_test() -> None:
    """Run a tiny unit test for the wave-ordering function."""
    # Sample data from night_0.json
    deliveries = [
        {
            "event": {"seq": 1, "type": "SESSION_START"},
            "wave": "seq",
        },
        {
            "event": {"seq": 2, "type": "LOGIN"},
            "wave": "seq",
        },
        {
            "event": {"seq": 3, "type": "LOGIN"},
            "wave": "ooo",
            "block": 0,
        },
        {
            "event": {"seq": 4, "type": "SIM_SWAP"},
            "wave": "ooo",
            "block": 0,
        },
        {
            "event": {"seq": 5, "type": "RULES_UPDATE"},
            "wave": "seq",
        },
        {
            "event": {"seq": 6, "type": "TRANSFER"},
            "wave": "seq",
        },
        {
            "event": {"seq": 7, "type": "SESSION_END"},
            "wave": "seq",
        },
    ]

    waves = [{"kind": "ooo", "order": [4, 3]}]

    order = compute_replay_order(deliveries, waves)
    # Expected: seq 1 (SESSION_START), then seq 2 (seq wave), then seq 4,3 (ooo block reordered per order [4,3]),
    # then seq 5,6,7 (remaining seq waves in file order)
    expected_order = [1, 2, 4, 3, 5, 6, 7]

    assert order == expected_order, f"Expected order {expected_order}, got {order}"

    print("Self-test PASSED: wave ordering is correct")
    print(f"  Replay order: {order}")


# ---------------------------------------------------------------------------
if __name__ == "__main__":
    args = parse_args()

    if args.self_test:
        run_self_test()
    else:
        night_path = Path(args.night)
        if not night_path.exists():
            print(f"Error: night file not found: {args.night}", file=sys.stderr)
            sys.exit(1)
        replay_full(night_path, args.base_url)