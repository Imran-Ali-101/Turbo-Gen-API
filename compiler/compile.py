"""
Orchestration: normalize, cache, compile uncached rules in parallel with
Gemini (+ one repair round, + one transport retry on 429/5xx returns),
then the deterministic template fallback.  Each Gemini call is capped at
``_GEMINI_CALL_TIMEOUT_CAP_S`` seconds so a slow/timed-out Gemini call can
never starve the (fast, pure-CPU) template fallback of the remaining
budget.  The total budget is enforced against a deadline taken at call
start; latency is measured with
time.perf_counter and exposed via get_last_latency_ms().  All Gemini calls
are async; compile_ruleset never raises and never blocks the event loop
(template parsing is fast pure-string work).
"""

import asyncio
import copy
import re
import time
from typing import Any, Optional

from .cache import get, put
from .gemini import generate_json
from .prompt import build_prompt
from .schema import GEMINI_RESPONSE_SCHEMA
from .templates import compile_with_templates
from .validate import validate_compiled_rule

_ORIGINAL_GENERATE_JSON = generate_json

# Latency of the most recent compile_ruleset call, in milliseconds.
_last_latency_ms: float = 0.0

# Each individual Gemini call gets at most this many seconds, however large
# the overall budget is, so at least ~1-2s of a 5.5s budget remains for the
# template fallback and response assembly after a Gemini timeout.
_GEMINI_CALL_TIMEOUT_CAP_S = 4.0

# Templates are attempted after a Gemini failure whenever more than this
# much of the budget remains.
_MIN_REMAINING_FOR_TEMPLATES_S = 0.05


def get_last_latency_ms() -> float:
    return _last_latency_ms


class _BudgetExhausted(Exception):
    pass


def _resolve_generate_json():
    """Honour patches applied either to compiler.compile.generate_json or to
    compiler.gemini.generate_json (both are natural monkeypatch targets)."""
    if generate_json is not _ORIGINAL_GENERATE_JSON:
        return generate_json
    try:
        import compiler.gemini as gemini_module

        if gemini_module.generate_json is not _ORIGINAL_GENERATE_JSON:
            return gemini_module.generate_json
    except Exception:
        pass
    return generate_json


def _remaining_s(deadline: float) -> float:
    return deadline - time.perf_counter()


def _check_budget(deadline: float) -> None:
    if _remaining_s(deadline) <= 0:
        raise _BudgetExhausted("budget exhausted")


def _normalize_compiled(raw: Any, rule_meta: dict) -> Optional[dict]:
    """Deep-copy a Gemini result, pin the id, and default freeze to false.

    The section 1.7 example for a HOLD rule shows ``then`` without
    ``freeze``; the compiler contract always carries ``freeze``, so a
    missing freeze (only sensible as false) is normalised here before
    validation.  A freeze actually said in the text still has to survive
    the validator's phrase cross-check.
    """
    if not isinstance(raw, dict):
        return None
    result = copy.deepcopy(raw)
    result["id"] = rule_meta.get("id")
    then = result.get("then")
    if isinstance(then, dict) and "freeze" not in then:
        then["freeze"] = False
    return result


async def compile_ruleset(ruleset: dict, *, budget_ms: int = 5500) -> dict:
    """
    Compile every enabled rule of *ruleset*.

    Returns {"ok": True, "ruleset": {"version", "default", "rules": [...]}}
    or {"ok": False, "reason": str}.  Never raises.
    """
    global _last_latency_ms
    start = time.perf_counter()
    try:
        if not isinstance(ruleset, dict):
            return {"ok": False, "reason": "invalid ruleset structure"}
        version = ruleset.get("version", "")
        default = ruleset.get("default")
        rules = ruleset.get("rules")
        if not isinstance(default, dict) or not default or not isinstance(rules, list):
            return {"ok": False, "reason": "invalid ruleset structure"}
        if budget_ms is None or budget_ms <= 0:
            return {"ok": False, "reason": "budget exhausted"}

        deadline = start + budget_ms / 1000.0
        enabled_rules = [
            r for r in rules
            if isinstance(r, dict) and r.get("enabled", True)
        ]
        for r in enabled_rules:
            if not isinstance(r.get("id"), str) or not r.get("id") or not isinstance(r.get("text"), str):
                return {"ok": False, "reason": f"invalid rule structure: {r.get('id')!r}"}

        async with asyncio.timeout_at(_loop_deadline(deadline)):
            results = await asyncio.gather(
                *(_compile_single_rule(r, deadline=deadline) for r in enabled_rules)
            )

        compiled_rules = []
        for res in results:
            if not res.get("ok"):
                return {"ok": False, "reason": res.get("reason") or "compilation failed"}
            compiled_rules.append(res["rule"])

        return {
            "ok": True,
            "ruleset": {
                "version": version,
                "default": copy.deepcopy(default),
                "rules": compiled_rules,
            },
        }
    except (asyncio.TimeoutError, TimeoutError, _BudgetExhausted):
        return {"ok": False, "reason": "budget exhausted"}
    except Exception as exc:
        return {"ok": False, "reason": f"internal error: {exc}"}
    finally:
        _last_latency_ms = (time.perf_counter() - start) * 1000.0


def _loop_deadline(wall_deadline: float) -> float:
    """Translate a perf_counter deadline to the running loop's clock."""
    try:
        loop = asyncio.get_running_loop()
        return loop.time() + max(0.0, wall_deadline - time.perf_counter())
    except RuntimeError:
        return wall_deadline


async def _compile_single_rule(
    rule: dict,
    remaining_ms: Any = None,
    overall_start: Optional[float] = None,
    deadline: Optional[float] = None,
) -> dict:
    """Compile one rule: cache -> Gemini (+repair) -> templates.

    The (remaining_ms, overall_start) parameters are accepted for
    compatibility with the original helper signature; callers normally pass
    deadline= instead.
    """
    try:
        rule_meta = {
            "id": rule.get("id"),
            "priority": rule.get("priority"),
            "enabled": rule.get("enabled", True),
        }
        text = (rule.get("text") or "").strip()
        if deadline is None:
            if overall_start is not None and remaining_ms is not None:
                deadline = overall_start + float(remaining_ms) / 1000.0
            elif remaining_ms is not None:
                deadline = time.perf_counter() + float(remaining_ms) / 1000.0
            else:
                deadline = time.perf_counter() + 5.5

        _check_budget(deadline)

        cached = get(text)
        if cached is not None:
            cached = _normalize_compiled(cached, rule_meta)
            if cached is not None and not validate_compiled_rule(cached, text, rule_meta):
                return {"ok": True, "rule": cached}

        _check_budget(deadline)
        compiled = await _call_gemini(build_prompt(text, rule_meta), rule_meta, deadline)
        if compiled is not None:
            errors = validate_compiled_rule(compiled, text, rule_meta)
            if not errors:
                put(text, compiled)
                return {"ok": True, "rule": compiled}
            if _remaining_s(deadline) > _MIN_REMAINING_FOR_TEMPLATES_S:
                repair_prompt = (
                    build_prompt(text, rule_meta)
                    + "\n\nPREVIOUS ATTEMPT HAD ERRORS:\n"
                    + "\n".join(f"- {e}" for e in errors)
                    + "\n\nFIX THE ERRORS AND OUTPUT CORRECTED JSON ONLY."
                )
                repaired = await _call_gemini(repair_prompt, rule_meta, deadline)
                if repaired is not None:
                    errors2 = validate_compiled_rule(repaired, text, rule_meta)
                    if not errors2:
                        put(text, repaired)
                        return {"ok": True, "rule": repaired}

        # Template fallback: fast pure-CPU work that must always get its
        # chance after a Gemini failure/timeout while any meaningful time
        # remains.  Never raise budget-exhausted *before* attempting it --
        # doing so turned a slow Gemini call into a spurious 422 even for
        # rule texts the templates compile successfully.
        if _remaining_s(deadline) > _MIN_REMAINING_FOR_TEMPLATES_S:
            templated = compile_with_templates(text, rule_meta)
            if templated is not None:
                templated = _normalize_compiled(templated, rule_meta)
                if templated is not None and not validate_compiled_rule(templated, text, rule_meta):
                    put(text, templated)
                    return {"ok": True, "rule": templated}

        if _remaining_s(deadline) <= _MIN_REMAINING_FOR_TEMPLATES_S:
            raise _BudgetExhausted("budget exhausted")
        return {"ok": False, "reason": f"failed to compile rule {rule_meta.get('id')}"}
    except _BudgetExhausted:
        return {"ok": False, "reason": "budget exhausted"}
    except (asyncio.TimeoutError, TimeoutError):
        return {"ok": False, "reason": "budget exhausted"}
    except Exception:
        # A single bad rule must fail the ruleset, never raise out.
        try:
            return {"ok": False, "reason": f"failed to compile rule {rule.get('id') if isinstance(rule, dict) else '?'}"}
        except Exception:
            return {"ok": False, "reason": "failed to compile rule"}


async def _call_gemini(prompt: str, rule_meta: dict, deadline: float) -> Optional[dict]:
    """One Gemini call (+ one retry when the call itself reports 429/5xx).

    Transport-level retries after 429/5xx also live inside generate_json;
    this single extra attempt covers callers/stubs that report the rate
    limit as a returned error instead of retrying internally.
    """
    fn = _resolve_generate_json()
    for attempt in range(2):
        remaining = _remaining_s(deadline)
        if remaining <= 0:
            return None
        # Cap each Gemini call so it cannot consume the whole budget:
        # at least ~1-2s of a default 5.5s budget stays for templates.
        timeout_s = min(remaining, _GEMINI_CALL_TIMEOUT_CAP_S)
        try:
            async with asyncio.timeout(timeout_s):
                result, error = await fn(prompt, GEMINI_RESPONSE_SCHEMA, timeout_s)
        except (asyncio.TimeoutError, TimeoutError):
            return None
        if error:
            if attempt == 0 and _is_retryable_error(str(error)):
                backoff = 0.4
                remaining = _remaining_s(deadline)
                if remaining <= backoff:
                    return None
                await asyncio.sleep(backoff)
                continue
            return None
        if not isinstance(result, dict):
            return None
        normalized = _normalize_compiled(result, rule_meta)
        if normalized is None or not all(
            k in normalized for k in ("id", "when", "then", "stop")
        ):
            return None
        return normalized
    return None


def _is_retryable_error(error: str) -> bool:
    return bool(re.search(r"\b429\b", error) or re.search(r"\b5\d\d\b", error))
