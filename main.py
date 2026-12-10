"""Night Watch HTTP API (Problem Statement §5, §7, §8, §8.4).

Exposes:
- GET /health -> {"status":"ok"}
- POST /decide -> per-event decision/ack/error response

The compiler is imported lazily inside _compile_ruleset so tests can
monkeypatch main._compile_ruleset without importing the compiler package.
"""

from __future__ import annotations

import asyncio
import json
from typing import Any

from dotenv import load_dotenv
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

import ordering
import pipeline
import validation
from sessions import SessionRegistry

# Load local .env into environment for the compiler (never printed/inspected).
load_dotenv()

app = FastAPI()
registry = SessionRegistry()


@app.get("/health")
async def health() -> dict[str, str]:
    return {"status": "ok"}


async def _compile_ruleset(ruleset: dict, budget_ms: int = 5500) -> dict[str, Any]:
    """Lazy compiler indirection (tests monkeypatch this)."""
    from compiler import compile_ruleset  # lazy import by design

    return await compile_ruleset(ruleset, budget_ms=budget_ms)


def _enrich_compiled_priorities(compiled_ruleset: dict[str, Any], raw_ruleset: dict[str, Any]) -> None:
    """Attach raw-rule priorities to compiled rules (compiler output omits priority).

    Compiled rules carry {id, when, then, stop} (RL §1.1) but evaluator.sort_rules
    expects priority. Match by rule id against the raw ruleset.
    """
    raw_rules = raw_ruleset.get("rules")
    if not isinstance(raw_rules, list):
        raw_rules = []
    prio: dict[str, Any] = {}
    for r in raw_rules:
        if isinstance(r, dict):
            rid = r.get("id")
            if isinstance(rid, str) and rid not in prio:
                prio[rid] = r.get("priority", 0)

    rules = compiled_ruleset.get("rules")
    if not isinstance(rules, list):
        return
    for cr in rules:
        if isinstance(cr, dict):
            rid = cr.get("id")
            cr["priority"] = prio.get(rid, 0) if isinstance(rid, str) else 0


def _error(status: int, code: str) -> JSONResponse:
    return JSONResponse(status_code=status, content={"error": code})


@app.post("/decide")
async def decide(request: Request) -> JSONResponse:
    try:
        # 1. Raw body JSON parse; non-dict -> MALFORMED_JSON.
        try:
            raw = await request.body()
            event = json.loads(raw)
        except Exception:
            return _error(400, "MALFORMED_JSON")
        if not isinstance(event, dict):
            return _error(400, "MALFORMED_JSON")

        # 2. Stateless validation.
        err = validation.validate_event(event)
        if err is not None:
            status, code = err
            return _error(status, code)

        # 3. Session resolution.
        session_id = event["session_id"]
        event_type = event["type"]
        if event_type == "SESSION_START":
            config = event.get("config")
            session = registry.create(session_id, config if isinstance(config, dict) else None)
        else:
            session = registry.get(session_id)
            if session is None:
                return _error(400, "UNKNOWN_SESSION")

        # 4. Account existence check against session accounts.
        acct_err = validation.validate_accounts(event, set(session.accounts))
        if acct_err is not None:
            status, code = acct_err
            return _error(status, code)

        # 5. Ordering + processing.
        loop = asyncio.get_running_loop()
        deadline = loop.time() + 7.5

        async def process_fn(sess: Any, ev: dict[str, Any]) -> tuple[int, dict[str, Any]]:
            etype = ev.get("type")

            if etype in ("SESSION_START", "RULES_UPDATE"):
                if etype == "SESSION_START":
                    raw_ruleset = (ev.get("config") or {}).get("rules")
                else:
                    raw_ruleset = ev.get("rules")

                if not isinstance(raw_ruleset, dict):
                    raw_ruleset = {}

                budget_ms = max(500, int((deadline - asyncio.get_running_loop().time() - 1.0) * 1000))
                result = await _compile_ruleset(raw_ruleset, budget_ms=budget_ms)

                if isinstance(result, dict) and result.get("ok") is True:
                    compiled = result.get("ruleset")
                    if isinstance(compiled, dict):
                        _enrich_compiled_priorities(compiled, raw_ruleset if isinstance(raw_ruleset, dict) else {})
                        default = compiled.get("default")
                        pipeline.apply_ruleset(
                            sess,
                            compiled,
                            default if isinstance(default, dict) else None,
                        )
                    else:
                        # Treat malformed compiler success as failure.
                        if etype == "SESSION_START":
                            sess.ruleset = None
                            raw_default = raw_ruleset.get("default")
                            sess.default_outcome = raw_default if isinstance(raw_default, dict) else None
                        return (422, {"error": "COMPILATION_FAILED"})
                    return pipeline.process_event(sess, ev)

                # Compile failure.
                if etype == "SESSION_START":
                    sess.ruleset = None
                    raw_default = raw_ruleset.get("default") if isinstance(raw_ruleset, dict) else None
                    sess.default_outcome = raw_default if isinstance(raw_default, dict) else None
                # RULES_UPDATE failure: leave previous ruleset untouched.
                return (422, {"error": "COMPILATION_FAILED"})

            # Everything else: normal pipeline.
            return pipeline.process_event(sess, ev)

        status, body = await ordering.submit_event(session, event, process_fn, deadline=deadline)
        if not isinstance(body, dict):
            body = {"error": "INTERNAL"}
            status = 500
        return JSONResponse(status_code=status, content=body)

    except Exception:
        # Never let a request hang or leak a traceback as HTML.
        return _error(500, "INTERNAL")
