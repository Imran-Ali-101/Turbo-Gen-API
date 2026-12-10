"""Seeded randomized fuzz tests for the Night Watch API.

For each seed in ``range(10)`` this builds one synthetic night directly
(no LLM / compiler call):

* 2-4 compiled rules per ruleset (initial ruleset plus 1-2 updates),
  with conditions drawn from a small grammar and nested with
  ``all``/``any``/``not`` up to depth 2;
* ~25 valid events in seq order (SESSION_START ... SESSION_END).

It then replays the *same* night twice:

* RUN A (clean): a fresh session ending ``-a``, seqs sent sequentially;
* RUN B (messy): a fresh session ending ``-b`` (only ``session_id``
  differs), with random exact-duplicate resends and random adjacent
  out-of-order pairs (``k+1`` sent 50 ms before ``k``).

A and B must produce identical ``(status, body)`` per seq, duplicates
must replay the earlier response exactly, statuses must be in
{200, 400, 409, 422} (never 500), ACK / money / error body shapes must
hold, and every delivery must finish in < 8 s without raising.

The compiler is stubbed out: ``main._compile_ruleset`` is monkeypatched
with an async fake returning the prebuilt compiled ruleset for the
raw ruleset's ``version`` (deep-copied per call, because
``main._enrich_compiled_priorities`` mutates the returned ruleset).
``gap_timeout_ms`` is 200 so out-of-order pairs resolve quickly.
"""

from __future__ import annotations

import asyncio
import copy
import json
import random
import time
from datetime import datetime, timedelta

import pytest
import pytest_asyncio
from httpx import ASGITransport, AsyncClient

import main
from sessions import SessionRegistry

pytestmark = pytest.mark.asyncio

_FRAUD_REASONS = [
    "ACCOUNT_TAKEOVER",
    "MULE_ACTIVITY",
    "SOCIAL_ENGINEERING_SCAM",
    "CARD_TESTING",
    "DORMANT_REACTIVATION",
    "NONE",
]
_SEGMENTS = ["STUDENT", "SALARIED", "BUSINESS", "ELDERLY", "EXPAT_FAMILY", "GENERAL"]
_AGE_BANDS = ["18-25", "26-35", "36-45", "46-59", "60+"]
_HOME_GEOS = ["Dhaka", "Rajshahi", "Chattogram", "Sylhet", "Khulna"]
_RAILS = ["NPSB", "BEFTN", "RTGS", "INTERNAL", "NPSB", "INTERNAL"]

_MONEY_TYPES = frozenset(
    {"SALARY_CREDIT", "REMITTANCE_IN", "TRANSFER", "MFS_CASHOUT", "CARD_TXN", "BILL_PAY"}
)
_ACK_BODY = {
    "decision": "ACK",
    "reason_codes": ["NONE"],
    "matched_rules": [],
    "actions": [],
}


# --------------------------------------------------------------------------
# Rule generation
# --------------------------------------------------------------------------

def _leaf(rng: random.Random) -> dict:
    kind = rng.choice(
        [
            "amount_gte",
            "amount_lt",
            "rail",
            "out_count",
            "sim_swap",
            "cp_new",
            "pct",
            "amount_gte",
            "amount_lt",
        ]
    )
    if kind == "amount_gte":
        return {
            "fact": "event.amount",
            "op": "gte",
            "value": rng.choice([500, 1000, 5000, 10000, 15000, 20000, 30000, 40000, 50000]),
        }
    if kind == "amount_lt":
        return {
            "fact": "event.amount",
            "op": "lt",
            "value": rng.choice([1000, 5000, 10000, 20000, 30000, 50000]),
        }
    if kind == "rail":
        return {"fact": "event.rail", "op": "eq", "value": "NPSB"}
    if kind == "out_count":
        return {"fact": "f.out_count_10m", "op": "gte", "value": 1}
    if kind == "sim_swap":
        return {"fact": "f.mins_since_sim_swap", "op": "lte", "value": 30}
    if kind == "cp_new":
        return {"fact": "counterparty.is_new", "op": "eq", "value": True}
    return {"fact": "txn.amount_pct_of_monthly_avg", "op": "gte", "value": 40}


def _condition(rng: random.Random, depth: int = 0) -> dict:
    """Random condition nested with all/any/not up to depth 2."""
    if depth >= 2 or rng.random() < 0.40:
        return _leaf(rng)
    op = rng.choice(["all", "any", "not"])
    if op == "not":
        return {"not": _condition(rng, depth + 1)}
    return {op: [_condition(rng, depth + 1) for _ in range(rng.randint(2, 3))]}


def _make_ruleset(
    rng: random.Random, seed: int, tag: str
) -> tuple[dict, dict]:
    """Return (raw_ruleset, compiled_ruleset) with matching ids/priorities.

    The compiled ruleset is what the fake compiler returns.  The raw
    ruleset (placeholders) is embedded in SESSION_START/RULES_UPDATE
    events, and ``main._enrich_compiled_priorities`` copies priorities
    from it onto the compiled rules -- hence ids and priorities must
    agree between the two.
    """
    n = rng.randint(2, 4)
    priorities = rng.sample(range(1, 200), n)
    raw_rules: list[dict] = []
    compiled_rules: list[dict] = []
    for i in range(n):
        rid = f"R-F{seed}-{tag}-{i + 1}"
        decision = rng.choice(["APPROVE", "HOLD", "DECLINE"])
        reason = rng.choice(_FRAUD_REASONS)
        then: dict = {"decision": decision, "reason": reason}
        if decision == "DECLINE":
            # freeze only ever set on DECLINE rules
            then["freeze"] = rng.choice([True, False])
        compiled_rules.append(
            {
                "id": rid,
                "priority": priorities[i],
                "enabled": True,
                "when": _condition(rng),
                "then": then,
                "stop": rng.choice([True, False]),
            }
        )
        raw_rules.append(
            {
                "id": rid,
                "priority": priorities[i],
                "enabled": True,
                "text": "placeholder fuzz rule",
            }
        )
    version = f"RF{seed}-{tag}"
    raw = {
        "version": version,
        "default": {"decision": "APPROVE", "reason": "NONE"},
        "rules": raw_rules,
    }
    compiled = {
        "version": version,
        "default": {"decision": "APPROVE", "reason": "NONE"},
        "rules": compiled_rules,
    }
    return raw, compiled


# --------------------------------------------------------------------------
# Night generation
# --------------------------------------------------------------------------

def _fmt_ts(dt: datetime) -> str:
    return dt.strftime("%Y-%m-%dT%H:%M:%S+06:00")


def _build_night(seed: int) -> tuple[list[dict], dict[str, dict]]:
    """Build ~25 events for *seed* plus version -> compiled ruleset map.

    Events carry a placeholder session_id; each run deep-copies the
    night and substitutes its own session_id, so runs A and B differ
    only in session_id.
    """
    rng = random.Random(seed)

    # 3 accounts, opening balances 50000-200000, one customer each.
    accounts: list[dict] = []
    for i in range(1, 4):
        accounts.append(
            {
                "account_id": f"A-F{seed}-{i}",
                "customer_id": f"C-F{seed}-{i}",
                "balance": rng.randint(50000, 200000),
                "customer": {
                    "id": f"C-F{seed}-{i}",
                    "segment": rng.choice(_SEGMENTS),
                    "age_band": rng.choice(_AGE_BANDS),
                    "account_age_days": rng.randint(30, 3650),
                    "last_active_days": rng.randint(0, 30),
                    "avg_monthly_out": rng.randint(5000, 90000),
                    "home_geo": rng.choice(_HOME_GEOS),
                },
            }
        )

    n_updates = rng.randint(1, 2)
    tags = ["init"] + [f"upd{j + 1}" for j in range(n_updates)]
    raw_by_version: dict[str, dict] = {}
    compiled_by_version: dict[str, dict] = {}
    for tag in tags:
        raw, compiled = _make_ruleset(rng, seed, tag)
        raw_by_version[raw["version"]] = raw
        compiled_by_version[raw["version"]] = compiled
    init_version = f"RF{seed}-init"

    n_total = rng.randint(23, 27)
    middle_target = n_total - 2 - n_updates
    core = [
        "LOGIN",
        "SIM_SWAP",
        "BENEFICIARY_ADD",
        "SALARY_CREDIT",
        "REMITTANCE_IN",
        "TRANSFER",
        "MFS_CASHOUT",
        "CARD_TXN",
        "BILL_PAY",
        "ANALYST_VERDICT",
    ]
    extra_pool = [
        "TRANSFER",
        "TRANSFER",
        "LOGIN",
        "MFS_CASHOUT",
        "CARD_TXN",
        "BILL_PAY",
        "TRANSFER",
        "SALARY_CREDIT",
        "SIM_SWAP",
        "BENEFICIARY_ADD",
        "REMITTANCE_IN",
        "ANALYST_VERDICT",
    ]
    middle: list[str] = list(core)
    while len(middle) < middle_target:
        middle.append(rng.choice(extra_pool))
    rng.shuffle(middle)
    tokens: list[str] = list(middle)
    for j in range(n_updates):
        pos = rng.randint(0, len(tokens))
        tokens.insert(pos, f"RULES_UPDATE:upd{j + 1}")
    seq_types = ["SESSION_START"] + tokens + ["SESSION_END"]

    def pick_account() -> tuple[int, dict]:
        idx = rng.randrange(3)
        return idx, accounts[idx]

    def amount() -> int:
        return rng.randint(100, 60000)

    def geo_for(customer: dict) -> str:
        return rng.choice([customer["home_geo"], "Dhaka", "Rajshahi", "Chattogram"])

    events: list[dict] = []
    cursor = datetime(2026, 12, 10, 22, 0, 0)
    for seq, token in enumerate(seq_types, start=1):
        if seq > 1:
            cursor += timedelta(minutes=rng.randint(1, 10))
        ts = _fmt_ts(cursor)
        etype = token.split(":", 1)[0]
        ev: dict = {
            "session_id": "__BASE__",
            "seq": seq,
            "type": etype,
            "ts": ts,
            "received_at": ts,
        }

        if etype == "SESSION_START":
            ev["config"] = {
                "night_start": "2026-12-10T22:00:00+06:00",
                "night_end": "2026-12-11T06:00:00+06:00",
                "hold_capacity_per_hour": 2,
                "gap_timeout_ms": 200,
                "accounts": [
                    {
                        "account_id": a["account_id"],
                        "customer_id": a["customer_id"],
                        "balance": a["balance"],
                    }
                    for a in accounts
                ],
                "rules": copy.deepcopy(raw_by_version[init_version]),
            }
        elif etype == "SESSION_END":
            pass
        elif etype == "RULES_UPDATE":
            tag = token.split(":", 1)[1]
            ev["rules"] = copy.deepcopy(raw_by_version[f"RF{seed}-{tag}"])
        elif etype == "ANALYST_VERDICT":
            ev["ref_seq"] = rng.randint(1, seq - 1) if seq > 1 else 1
            ev["verdict"] = rng.choice(["FRAUD", "LEGIT"])
        else:
            idx, acct = pick_account()
            customer = copy.deepcopy(acct["customer"])
            ev["customer"] = customer
            if etype == "LOGIN":
                ev["device_id"] = f"D-{rng.randint(1, 3)}"
                ev["geo"] = geo_for(customer)
                ev["success"] = rng.choice([True, True, False])
            elif etype == "SIM_SWAP":
                pass
            elif etype == "BENEFICIARY_ADD":
                if rng.random() < 0.5:
                    other = rng.choice([a for k, a in enumerate(accounts) if k != idx])
                    bene_account = other["account_id"]
                else:
                    bene_account = f"X-{rng.randint(100, 999)}"
                ev["beneficiary"] = {
                    "account_id": bene_account,
                    "bank": rng.choice(["Eastern Bank", "BRAC Bank", "Dutch Bangla"]),
                    "name": rng.choice(["Rakib Traders", "Karim Stores", "New Payee"]),
                }
            elif etype == "SALARY_CREDIT":
                ev["account_id"] = acct["account_id"]
                ev["amount"] = amount()
                ev["source"] = rng.choice(["Employer Ltd", "University", "Company PLC"])
            elif etype == "REMITTANCE_IN":
                ev["account_id"] = acct["account_id"]
                ev["amount"] = amount()
                ev["source_country"] = rng.choice(["SA", "AE", "GB", "US", "QA"])
            elif etype == "TRANSFER":
                rail = rng.choice(_RAILS)
                ev["account_id"] = acct["account_id"]
                ev["amount"] = amount()
                ev["rail"] = rail
                ev["device_id"] = f"D-{rng.randint(1, 3)}"
                ev["geo"] = geo_for(customer)
                if rail == "INTERNAL":
                    other = rng.choice([a for k, a in enumerate(accounts) if k != idx])
                    cp_account = other["account_id"]
                    cp_bank = "Night Watch Bank"
                    cp_name = f"Payee {other['customer_id']}"
                else:
                    cp_account = f"X-{rng.randint(100, 999)}"
                    cp_bank = rng.choice(["Eastern Bank", "BRAC Bank", "Dutch Bangla"])
                    cp_name = rng.choice(["Rakib Traders", "Karim Stores", "External Payee"])
                ev["counterparty"] = {
                    "account_id": cp_account,
                    "bank": cp_bank,
                    "name": cp_name,
                    "first_seen": rng.choice(
                        [None, None, "2026-01-15", "2026-06-20", "2025-12-01", "2026-10-05"]
                    ),
                }
                if rng.random() < 0.5:
                    ev["memo"] = rng.choice(["fuzz payment", "rent", "salary", ""])
            elif etype == "MFS_CASHOUT":
                ev["account_id"] = acct["account_id"]
                ev["amount"] = amount()
                ev["agent_id"] = f"AG-{rng.randint(1, 20)}"
                ev["geo"] = geo_for(customer)
                if rng.random() < 0.3:
                    ev["memo"] = rng.choice(["cash out", ""])
            elif etype == "CARD_TXN":
                ev["account_id"] = acct["account_id"]
                ev["amount"] = amount()
                ev["card_id"] = f"CARD-{seed}-{idx + 1}-{rng.randint(1, 2)}"
                ev["merchant"] = {
                    "id": f"M-{rng.randint(1, 50)}",
                    "category": rng.choice(["GROCERY", "FUEL", "ONLINE", "PHARMACY"]),
                    "country": "BD",
                }
                ev["entry_mode"] = rng.choice(["ONLINE", "POS"])
            elif etype == "BILL_PAY":
                ev["account_id"] = acct["account_id"]
                ev["amount"] = amount()
                ev["biller_category"] = rng.choice(["ELECTRICITY", "GAS", "WATER", "INTERNET"])
            else:  # pragma: no cover - seq_types is closed over the generator
                raise AssertionError(f"unknown generated type {etype!r}")

        events.append(ev)

    return events, compiled_by_version


# --------------------------------------------------------------------------
# HTTP helpers / shape assertions
# --------------------------------------------------------------------------

@pytest_asyncio.fixture
async def client():
    transport = ASGITransport(app=main.app)
    async with AsyncClient(transport=transport, base_url="http://test") as c:
        yield c


def _assert_shape(seed: int, seq: int, etype: str, status: int, body, label: str) -> None:
    ctx = f"seed={seed} seq={seq} type={etype} run={label} status={status} body={body!r}"
    assert status in {200, 400, 409, 422}, f"unexpected status: {ctx}"
    assert status != 500, f"internal error: {ctx}"
    assert isinstance(body, dict), f"body is not an object: {ctx}"
    if status != 200 or "error" in body:
        assert set(body.keys()) == {"error"}, f"error body must be exactly one 'error' key: {ctx}"
        assert isinstance(body.get("error"), str) and body["error"], f"error code must be a string: {ctx}"
    if status == 200:
        if etype in _MONEY_TYPES:
            assert "balance_after" in body, f"money body missing balance_after: {ctx}"
            assert type(body["balance_after"]) is int, f"balance_after must be int: {ctx}"
            assert body.get("decision") in {"APPROVE", "HOLD", "DECLINE"}, f"bad money decision: {ctx}"
        else:
            assert body == _ACK_BODY, f"non-money body must be the plain ACK: {ctx}"


async def _send(
    client: AsyncClient, payload: dict, seed: int, label: str
) -> tuple[int, dict, float]:
    seq = payload.get("seq")
    start = time.perf_counter()
    try:
        resp = await client.post(
            "/decide",
            content=json.dumps(payload).encode(),
            headers={"content-type": "application/json"},
        )
    except Exception as exc:
        raise AssertionError(
            f"seed={seed} seq={seq} run={label} delivery raised {exc!r}"
        ) from exc
    latency = time.perf_counter() - start
    try:
        body = resp.json()
    except Exception:
        body = {"_non_json": resp.text}
    assert latency < 8.0, (
        f"seed={seed} seq={seq} run={label} latency={latency:.3f}s >= 8s "
        f"status={resp.status_code} body={body!r}"
    )
    return resp.status_code, body, latency


def _install_fake_compiler(monkeypatch, compiled_by_version: dict[str, dict]) -> None:
    async def fake_compile(ruleset, budget_ms=5500):
        version = ruleset.get("version") if isinstance(ruleset, dict) else None
        compiled = compiled_by_version.get(version)
        if compiled is None:
            compiled = {
                "version": version,
                "default": {"decision": "APPROVE", "reason": "NONE"},
                "rules": [],
            }
        # Deepcopy: main enriches priorities in-place on the returned dict.
        return {"ok": True, "ruleset": copy.deepcopy(compiled)}

    monkeypatch.setattr(main, "_compile_ruleset", fake_compile)


def _instantiate(base_events: list[dict], session_id: str) -> list[dict]:
    events = copy.deepcopy(base_events)
    for ev in events:
        ev["session_id"] = session_id
    return events


# --------------------------------------------------------------------------
# Runs
# --------------------------------------------------------------------------

async def _run_clean(
    client: AsyncClient, base_events: list[dict], seed: int
) -> dict[int, tuple[int, dict]]:
    session_id = f"fuzz-{seed}-a"
    events = _instantiate(base_events, session_id)
    results: dict[int, tuple[int, dict]] = {}
    # seq 1 first and awaited, then 2..N sequentially (the loop does both).
    for ev in events:
        status, body, _latency = await _send(client, ev, seed, "A")
        _assert_shape(seed, ev["seq"], ev["type"], status, body, "A")
        results[ev["seq"]] = (status, body)
    return results


async def _run_messy(
    client: AsyncClient, base_events: list[dict], seed: int
) -> tuple[dict[int, tuple[int, dict]], list[tuple[int, int, dict]]]:
    rng = random.Random(seed ^ 0x5EED)
    session_id = f"fuzz-{seed}-b"
    events = _instantiate(base_events, session_id)
    by_seq = {ev["seq"]: ev for ev in events}
    seqs = sorted(by_seq)
    n = seqs[-1]

    # Pre-plan non-overlapping out-of-order pair starts (k means: send
    # k+1 first, then k 50 ms later).  At least one pair per seed.
    num_pairs = rng.randint(1, 3)
    eligible = list(range(2, n))  # k+1 <= n
    rng.shuffle(eligible)
    pair_starts: set[int] = set()
    for cand in eligible:
        if len(pair_starts) >= num_pairs:
            break
        if any(abs(cand - p) < 2 for p in pair_starts):
            continue
        pair_starts.add(cand)

    results: dict[int, tuple[int, dict]] = {}
    duplicates: list[tuple[int, int, dict]] = []

    async def do_duplicate() -> None:
        dup_seq = rng.choice(sorted(results.keys()))
        payload = copy.deepcopy(by_seq[dup_seq])
        status, body, _latency = await _send(client, payload, seed, "B-dup")
        _assert_shape(seed, dup_seq, payload["type"], status, body, "B-dup")
        duplicates.append((dup_seq, status, body))
        assert (status, body) == results[dup_seq], (
            f"seed={seed} seq={dup_seq} duplicate delivery did not replay "
            f"the earlier response: dup=({status}, {body!r}) "
            f"earlier={results[dup_seq]!r}"
        )

    # seq 1 must create the session before anything else can be delivered.
    ev1 = by_seq[seqs[0]]
    status, body, _latency = await _send(client, ev1, seed, "B")
    _assert_shape(seed, ev1["seq"], ev1["type"], status, body, "B")
    results[ev1["seq"]] = (status, body)

    seq = seqs[0] + 1
    while seq <= n:
        if seq in pair_starts:
            k, k1 = seq, seq + 1
            ev_k, ev_k1 = by_seq[k], by_seq[k1]
            task_next = asyncio.create_task(_send(client, ev_k1, seed, "B-ooo"))
            await asyncio.sleep(0.05)
            status_k, body_k, _ = await _send(client, ev_k, seed, "B-ooo")
            status_k1, body_k1, _ = await task_next
            _assert_shape(seed, k, ev_k["type"], status_k, body_k, "B-ooo")
            _assert_shape(seed, k1, ev_k1["type"], status_k1, body_k1, "B-ooo")
            results[k] = (status_k, body_k)
            results[k1] = (status_k1, body_k1)
            seq += 2
        else:
            ev = by_seq[seq]
            status, body, _latency = await _send(client, ev, seed, "B")
            _assert_shape(seed, seq, ev["type"], status, body, "B")
            results[seq] = (status, body)
            seq += 1

        if rng.random() < 0.30:
            await do_duplicate()

    if not duplicates:
        await do_duplicate()

    return results, duplicates


# --------------------------------------------------------------------------
# Test
# --------------------------------------------------------------------------

@pytest.mark.parametrize("seed", range(10))
async def test_fuzz_seed_clean_vs_messy(client, monkeypatch, seed):
    base_events, compiled_by_version = _build_night(seed)
    type_by_seq = {ev["seq"]: ev["type"] for ev in base_events}
    _install_fake_compiler(monkeypatch, compiled_by_version)

    # RUN A (clean) on a fresh registry.
    monkeypatch.setattr(main, "registry", SessionRegistry())
    results_a = await _run_clean(client, base_events, seed)

    # RUN B (messy) on another fresh registry, same compiled rules.
    monkeypatch.setattr(main, "registry", SessionRegistry())
    results_b, duplicates = await _run_messy(client, base_events, seed)

    # Every duplicate must also match the clean run's response for its seq.
    for dup_seq, status, body in duplicates:
        assert (status, body) == results_a[dup_seq], (
            f"seed={seed} seq={dup_seq} duplicate response differs from run A: "
            f"dup=({status}, {body!r}) A={results_a[dup_seq]!r}"
        )

    # Every seq delivered at least once in B, and A == B per seq.  Walking
    # in ascending seq order means the first failure reported is the
    # first mismatching seq.
    assert set(results_b.keys()) == set(results_a.keys()), (
        f"seed={seed} delivered seqs differ: "
        f"A-only={sorted(set(results_a) - set(results_b))} "
        f"B-only={sorted(set(results_b) - set(results_a))}"
    )
    for seq in sorted(results_a.keys()):
        assert results_a[seq] == results_b[seq], (
            f"seed={seed} first mismatch at seq={seq} type={type_by_seq[seq]}: "
            f"A={results_a[seq]!r} B={results_b[seq]!r}"
        )
