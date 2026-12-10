"""Money/rules pipeline (Problem Statement sections 8.2, 10.1-10.5).

Public surface:
- ``evaluate_hook``: module-level callable (or None). Tests monkeypatch this.
- ``_default_evaluate``: lazy-imports evaluator/features and evaluates rules.
- ``apply_ruleset``: install a compiled ruleset + default outcome on a session.
- ``process_event``: synchronous entry point returning (status, body).
- ``handle_money_event``: apply the money pipeline and return the response body.
- ``handle_analyst_verdict``: apply verdict side effects and return ACK body.

The pipeline is pure/synchronous and never raises on valid input.
"""

from __future__ import annotations

from typing import Any

from ledger import (
    account,
    apply_verdict,
    capacity_available,
    consume_capacity,
    credit,
    debit,
    freeze,
    is_internal,
    reserve,
)
from models import ack_body
from sessions import Session

__all__ = [
    "evaluate_hook",
    "_default_evaluate",
    "apply_ruleset",
    "process_event",
    "handle_money_event",
    "handle_analyst_verdict",
]

# Tests replace `pipeline.evaluate_hook` with a fake.
evaluate_hook: Any = None

_MONEY_IN_TYPES = frozenset({"SALARY_CREDIT", "REMITTANCE_IN"})
_MONEY_OUT_TYPES = frozenset({"TRANSFER", "MFS_CASHOUT", "CARD_TXN", "BILL_PAY"})

_DEFAULT_APPROVE = {"decision": "APPROVE", "reason_codes": ["NONE"], "matched_rules": [], "facts": {}}


def _default_evaluate(session: Session, event: dict[str, Any]) -> dict[str, Any]:
    """Lazily import the real evaluator and evaluate the session ruleset."""
    from evaluator import evaluate_ruleset  # type: ignore
    from features import EvalContext  # type: ignore

    account_id = event.get("account_id")
    available_balance = None
    if isinstance(account_id, str) and account_id in session.accounts:
        available_balance = session.accounts[account_id].available
    ctx = EvalContext(
        history=list(session.history),
        available_balance=available_balance,
        beneficiary_adds=list(session.beneficiary_adds),
        confirmed_fraud=set(session.confirmed_fraud),
    )
    return evaluate_ruleset(session.ruleset, event, ctx)


def apply_ruleset(session: Session, ruleset: dict, default: dict | None) -> None:
    """Install *ruleset* (and its default outcome) as the session's live rules."""
    session.ruleset = ruleset
    session.default_outcome = default


def _is_money_in(event: dict[str, Any]) -> bool:
    return event.get("type") in _MONEY_IN_TYPES


def _is_money_out(event: dict[str, Any]) -> bool:
    return event.get("type") in _MONEY_OUT_TYPES


def _get_account_id(event: dict[str, Any]) -> str | None:
    aid = event.get("account_id")
    return aid if isinstance(aid, str) else None


def _balance_after(session: Session, account_id: str | None) -> int:
    if isinstance(account_id, str) and account_id in session.accounts:
        return session.accounts[account_id].available
    return 0


def _normalize_reason_codes(value: Any) -> list[str]:
    if isinstance(value, list):
        out: list[str] = []
        for item in value:
            if isinstance(item, str):
                out.append(item)
        return out if out else ["NONE"]
    if isinstance(value, str) and value:
        return [value]
    return ["NONE"]


def _normalize_matched_rules(value: Any) -> list[str]:
    if isinstance(value, list):
        return [r for r in value if isinstance(r, str)]
    return []


def _normalize_facts(value: Any) -> dict[str, Any]:
    return value if isinstance(value, dict) else {}


def _result_from_default(session: Session) -> dict[str, Any]:
    """Build a rule-engine result from the session's default outcome."""
    default = session.default_outcome
    if isinstance(default, dict):
        decision = default.get("decision")
        if not isinstance(decision, str):
            decision = "APPROVE"
        reason = default.get("reason")
        if not isinstance(reason, str):
            # Also accept reason_codes shape defensively.
            rc = default.get("reason_codes")
            reason_codes = _normalize_reason_codes(rc)
        else:
            reason_codes = [reason] if reason else ["NONE"]
        return {
            "decision": decision,
            "reason_codes": reason_codes,
            "matched_rules": [],
            "facts": {},
        }
    return dict(_DEFAULT_APPROVE)


def _result_get(result: Any, name: str) -> Any:
    """Read *name* from a dict or attribute-style result object."""
    if isinstance(result, dict):
        return result.get(name)
    return getattr(result, name, None)


def _evaluate(session: Session, event: dict[str, Any]) -> dict[str, Any]:
    """Step 4: obtain rule-engine decision for a money-out event."""
    if session.ruleset is None:
        return _result_from_default(session)
    hook = evaluate_hook
    fn = hook if callable(hook) else _default_evaluate
    try:
        result = fn(session, event)
    except Exception:
        # Never raise on valid input; fall back to default outcome.
        return _result_from_default(session)
    if result is None:
        return _result_from_default(session)

    # Accept either a dict or an attribute-style object (e.g. EvalResult dataclass).
    if isinstance(result, dict):
        decision_raw = result.get("decision")
        reason_codes_raw = result.get("reason_codes")
        reason_raw = result.get("reason")
        matched_rules_raw = result.get("matched_rules")
        facts_raw = result.get("facts")
    else:
        decision_raw = getattr(result, "decision", None)
        reason_codes_raw = getattr(result, "reason_codes", None)
        reason_raw = getattr(result, "reason", None)
        matched_rules_raw = getattr(result, "matched_rules", None)
        facts_raw = getattr(result, "facts", None)

    # Normalize the result shape. Unusable values fall back safely.
    decision = decision_raw if isinstance(decision_raw, str) and decision_raw else "APPROVE"
    reason_codes = _normalize_reason_codes(reason_codes_raw)
    # Some evaluators may return "reason" (singular) instead of reason_codes.
    if reason_codes == ["NONE"] and isinstance(reason_raw, str):
        reason_codes = _normalize_reason_codes(reason_raw)
    matched_rules = _normalize_matched_rules(matched_rules_raw)
    facts = _normalize_facts(facts_raw)
    out: dict[str, Any] = {
        "decision": decision,
        "reason_codes": reason_codes,
        "matched_rules": matched_rules,
        "facts": facts,
    }
    # Preserve optional hints if the evaluator supplies them; pipeline
    # still enforces its own freeze logic per spec.
    actions_raw = _result_get(result, "actions")
    if actions_raw is not None:
        out["actions"] = actions_raw
    freeze_raw = _result_get(result, "freeze")
    if freeze_raw is not None:
        out["freeze"] = freeze_raw
    for key in ("matched_rule_details", "matched_rules_detail", "rules", "matched"):
        val = _result_get(result, key)
        if val is not None:
            out[key] = val
    return out


def _explanation(decision: str, reason_codes: list[str], event: dict[str, Any]) -> str:
    etype = event.get("type", "EVENT")
    amt = event.get("amount")
    acct = event.get("account_id")
    reasons = ",".join(reason_codes) if reason_codes else "NONE"
    return f"{etype} {acct} amount={amt} -> {decision} ({reasons})"


def _money_in_body(session: Session, event: dict[str, Any]) -> dict[str, Any]:
    account_id = _get_account_id(event)
    amount = event.get("amount")
    if isinstance(account_id, str) and account_id in session.accounts and isinstance(amount, int) and not isinstance(amount, bool):
        credit(session, account_id, amount)
    bal = _balance_after(session, account_id)
    body: dict[str, Any] = {
        "decision": "APPROVE",
        "reason_codes": ["NONE"],
        "matched_rules": [],
        "actions": [],
        "balance_after": bal,
        "explanation": _explanation("APPROVE", ["NONE"], event),
    }
    return body


def _decline_body(
    session: Session,
    event: dict[str, Any],
    reason_codes: list[str],
    *,
    matched_rules: list[str] | None = None,
    facts: dict[str, Any] | None = None,
    actions: list[dict[str, Any]] | None = None,
    include_facts: bool = False,
) -> dict[str, Any]:
    account_id = _get_account_id(event)
    body: dict[str, Any] = {
        "decision": "DECLINE",
        "reason_codes": list(reason_codes),
        "matched_rules": list(matched_rules) if matched_rules is not None else [],
        "actions": list(actions) if actions is not None else [],
        "balance_after": _balance_after(session, account_id),
        "explanation": _explanation("DECLINE", reason_codes, event),
    }
    if include_facts:
        body["facts"] = facts if isinstance(facts, dict) else {}
    return body


def _matched_decline_freeze(session: Session, result: dict[str, Any], matched_rules: list[str]) -> bool:
    """Determine whether any matched DECLINE rule had freeze=true (PS 10.2 step 6)."""
    # Explicit top-level signal.
    if result.get("freeze") is True:
        return True

    # Actions already specify FREEZE.
    actions = result.get("actions")
    if isinstance(actions, list):
        for a in actions:
            if isinstance(a, dict) and a.get("type") == "FREEZE":
                return True

    # Per-rule details from evaluator.
    for key in ("matched_rule_details", "matched_rules_detail", "rules", "matched"):
        details = result.get(key)
        if isinstance(details, list):
            for d in details:
                if not isinstance(d, dict):
                    continue
                did = d.get("id") or d.get("rule_id")
                if isinstance(did, str) and matched_rules and did not in matched_rules:
                    continue
                decision = d.get("decision") or (d.get("then") or {}).get("decision")
                freeze_flag = d.get("freeze")
                if freeze_flag is None and isinstance(d.get("then"), dict):
                    freeze_flag = d["then"].get("freeze")
                if decision == "DECLINE" and freeze_flag is True:
                    return True

    # Fallback: inspect compiled ruleset rules (when/then form).
    ruleset = session.ruleset
    if isinstance(ruleset, dict):
        rules = ruleset.get("rules")
        if isinstance(rules, list) and matched_rules:
            matched_set = set(matched_rules)
            for r in rules:
                if not isinstance(r, dict):
                    continue
                rid = r.get("id")
                if rid not in matched_set:
                    continue
                then = r.get("then")
                if isinstance(then, dict):
                    if then.get("decision") == "DECLINE" and then.get("freeze") is True:
                        return True
    return False


def handle_money_event(session: Session, event: dict[str, Any]) -> dict[str, Any]:
    """Apply the money pipeline (PS 10.2) and return the response body."""
    account_id = _get_account_id(event)
    amount = event.get("amount")
    if not isinstance(amount, int) or isinstance(amount, bool):
        amount = 0

    # Step 1: money in (SALARY_CREDIT, REMITTANCE_IN) credits even a frozen account.
    if _is_money_in(event):
        return _money_in_body(session, event)

    # From here: money-out.
    acct = session.accounts.get(account_id) if isinstance(account_id, str) else None

    # Step 2: frozen account -> DECLINE.
    if acct is not None and acct.frozen:
        return _decline_body(session, event, ["ACCOUNT_FROZEN"], include_facts=False)

    # Step 3: insufficient funds (available < amount).
    if acct is None or acct.available < amount:
        return _decline_body(session, event, ["INSUFFICIENT_FUNDS"], include_facts=False)

    # Step 4: rule engine.
    result = _evaluate(session, event)
    decision = result.get("decision", "APPROVE")
    if not isinstance(decision, str):
        decision = "APPROVE"
    reason_codes = _normalize_reason_codes(result.get("reason_codes"))
    matched_rules = _normalize_matched_rules(result.get("matched_rules"))
    facts = _normalize_facts(result.get("facts"))

    # Step 5: HOLD capacity.
    if decision == "HOLD":
        ts = event.get("ts")
        if not capacity_available(session, ts):
            decision = "APPROVE"
            reason_codes = ["HOLD_CAPACITY_EXCEEDED"]
            # matched_rules unchanged
        else:
            consume_capacity(session, ts)

    # Step 6: DECLINE + freeze.
    actions: list[dict[str, Any]] = []
    if decision == "DECLINE":
        if _matched_decline_freeze(session, result, matched_rules):
            actions = [{"type": "FREEZE", "account_id": account_id}]
            if isinstance(account_id, str):
                freeze(session, account_id)

    # Step 7: apply and store.
    if decision == "APPROVE":
        # Approved money-out: debit. For INTERNAL, also credit receiver immediately.
        if isinstance(account_id, str) and account_id in session.accounts:
            debit(session, account_id, amount)
        if event.get("type") == "TRANSFER" and is_internal(event):
            cp = event.get("counterparty")
            receiver = cp.get("account_id") if isinstance(cp, dict) else None
            if isinstance(receiver, str) and receiver in session.accounts:
                credit(session, receiver, amount)
        bal = _balance_after(session, account_id)
        body = {
            "decision": "APPROVE",
            "reason_codes": reason_codes,
            "matched_rules": matched_rules,
            "actions": actions,
            "balance_after": bal,
            "facts": facts,
            "explanation": _explanation("APPROVE", reason_codes, event),
        }
        return body

    if decision == "HOLD":
        # Reserve funds with meta.
        meta = {
            "ts": event.get("ts"),
            "hour": None,
            "internal": bool(event.get("type") == "TRANSFER" and is_internal(event)),
            "receiver": None,
            "payee": None,
        }
        # Fill hour from ts.
        try:
            from ledger import hour_key as _hk
            meta["hour"] = _hk(event.get("ts"))[1]
        except Exception:
            meta["hour"] = None
        if event.get("type") == "TRANSFER":
            cp = event.get("counterparty")
            if isinstance(cp, dict):
                meta["payee"] = cp.get("account_id")
                if is_internal(event):
                    meta["receiver"] = cp.get("account_id")
        if isinstance(account_id, str) and account_id in session.accounts:
            seq = event.get("seq")
            if isinstance(seq, int) and not isinstance(seq, bool):
                reserve(session, account_id, seq, amount, meta)
        bal = _balance_after(session, account_id)
        body = {
            "decision": "HOLD",
            "reason_codes": reason_codes,
            "matched_rules": matched_rules,
            "actions": actions,
            "balance_after": bal,
            "facts": facts,
            "explanation": _explanation("HOLD", reason_codes, event),
        }
        return body

    # DECLINE: no money movement.
    bal = _balance_after(session, account_id)
    body = {
        "decision": "DECLINE",
        "reason_codes": reason_codes,
        "matched_rules": matched_rules,
        "actions": actions,
        "balance_after": bal,
        "facts": facts,
        "explanation": _explanation("DECLINE", reason_codes, event),
    }
    return body


def handle_analyst_verdict(session: Session, event: dict[str, Any]) -> dict[str, Any]:
    """Apply analyst verdict side effects and return the plain ACK body."""
    apply_verdict(session, event)
    return ack_body()


def _record_history(session: Session, event: dict[str, Any]) -> None:
    """Append processed event to history (and beneficiary_adds if applicable)."""
    session.history.append(event)
    if event.get("type") == "BENEFICIARY_ADD":
        session.beneficiary_adds.append(event)


def process_event(session: Session, event: dict[str, Any]) -> tuple[int, dict[str, Any]]:
    """Process one valid, in-order, non-duplicate event (PS 10.2).

    Returns (200, body). Never raises on valid input.
    """
    etype = event.get("type")

    # ANALYST_VERDICT: apply verdict then ACK.
    if etype == "ANALYST_VERDICT":
        body = handle_analyst_verdict(session, event)
        _record_history(session, event)
        return (200, body)

    # Non-money control/session events.
    if etype == "SESSION_END":
        session.ended = True
        body = ack_body()
        _record_history(session, event)
        return (200, body)

    if etype in ("SESSION_START", "RULES_UPDATE"):
        # Caller compiles and applies the ruleset before calling.
        body = ack_body()
        _record_history(session, event)
        return (200, body)

    # Money events.
    if _is_money_in(event) or _is_money_out(event):
        body = handle_money_event(session, event)
        _record_history(session, event)
        return (200, body)

    # All other non-money types: ACK.
    body = ack_body()
    _record_history(session, event)
    return (200, body)
