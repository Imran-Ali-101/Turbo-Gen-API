"""
Gemini REST integration.

``async generate_json(prompt, schema, timeout_s) -> (dict | None, str | None)``

Reads ``GEMINI_API_KEY`` and ``GEMINI_MODEL`` from the environment on every
call (the model is never hardcoded).  Calls
``POST https://generativelanguage.googleapis.com/v1beta/models/{MODEL}:generateContent``
with header ``x-goog-api-key`` and a JSON body using ``responseMimeType:
application/json`` + ``responseSchema``.  On HTTP 429 or 5xx it retries at
most twice (0.4s / 0.8s backoff) inside the remaining timeout; other errors
return ``(None, reason)``.  One module-level semaphore (2) bounds concurrent
calls for free-tier per-minute limits.  Never raises, never prints the key.
"""

import asyncio
import json
import os
import time
from typing import Optional

import httpx

# One semaphore for all Gemini calls (free-tier per-minute limits).  It is
# (re)created if the running event loop changes, because an asyncio
# primitive contended on one loop cannot be waited on from another; within
# any one loop there is still exactly this single shared semaphore.
_gemini_semaphore = asyncio.Semaphore(2)
_semaphore = _gemini_semaphore
_semaphore_loop = None

MAX_RETRIES = 2
RETRY_BACKOFF = [0.4, 0.8]  # seconds, inside the remaining timeout


def _get_semaphore() -> asyncio.Semaphore:
    global _gemini_semaphore, _semaphore, _semaphore_loop
    try:
        loop = asyncio.get_running_loop()
    except RuntimeError:
        return _gemini_semaphore
    if _semaphore_loop is not loop:
        _semaphore_loop = loop
        _gemini_semaphore = asyncio.Semaphore(2)
        _semaphore = _gemini_semaphore
    return _gemini_semaphore


def _parse_response(data) -> Optional[dict]:
    """Extract candidates[0].content.parts[*].text, join, json.loads."""
    try:
        candidates = data.get("candidates") or []
        if not candidates:
            return None
        content = candidates[0].get("content") or {}
        parts = content.get("parts") or []
        texts = []
        for part in parts:
            if isinstance(part, dict) and isinstance(part.get("text"), str):
                texts.append(part["text"])
        joined = "".join(texts).strip()
        if not joined:
            return None
        parsed = json.loads(joined)
        return parsed if isinstance(parsed, dict) else None
    except Exception:
        return None


async def generate_json(
    prompt: str,
    schema: dict,
    timeout_s: float,
) -> tuple[Optional[dict], Optional[str]]:
    """Call Gemini and return (parsed_json, None) or (None, reason). Never raises."""
    try:
        return await _generate_json_inner(prompt, schema, timeout_s)
    except Exception as exc:
        return None, f"unexpected error: {exc}"


async def _generate_json_inner(
    prompt: str,
    schema: dict,
    timeout_s: float,
) -> tuple[Optional[dict], Optional[str]]:
    api_key = os.environ.get("GEMINI_API_KEY")
    model = os.environ.get("GEMINI_MODEL")
    if not api_key:
        return None, "GEMINI_API_KEY not set"
    if not model:
        return None, "GEMINI_MODEL not set"
    if timeout_s is None or timeout_s <= 0:
        return None, "timeout"

    url = (
        "https://generativelanguage.googleapis.com/v1beta/models/"
        f"{model}:generateContent"
    )
    headers = {
        "x-goog-api-key": api_key,
        "Content-Type": "application/json",
    }
    body = {
        "contents": [{"role": "user", "parts": [{"text": prompt}]}],
        "generationConfig": {
            "temperature": 0,
            "responseMimeType": "application/json",
            "responseSchema": schema,
        },
    }

    start = time.perf_counter()

    def _remaining() -> float:
        return timeout_s - (time.perf_counter() - start)

    semaphore = _get_semaphore()
    try:
        await asyncio.wait_for(semaphore.acquire(), _remaining())
    except (asyncio.TimeoutError, TimeoutError):
        return None, "timeout"
    except Exception as exc:
        return None, f"unexpected error: {exc}"

    try:
        async with httpx.AsyncClient(timeout=timeout_s) as client:
            for attempt in range(MAX_RETRIES + 1):
                remaining = _remaining()
                if remaining <= 0:
                    return None, "timeout"
                try:
                    resp = await client.post(
                        url, headers=headers, json=body, timeout=remaining
                    )
                except httpx.TimeoutException:
                    return None, "timeout"
                except httpx.RequestError as exc:
                    return None, f"request error: {exc}"
                except Exception as exc:
                    return None, f"unexpected error: {exc}"

                if resp.status_code == 200:
                    try:
                        data = resp.json()
                    except Exception:
                        return None, "invalid JSON in Gemini response"
                    parsed = _parse_response(data)
                    if parsed is None:
                        return None, "invalid JSON in Gemini response"
                    return parsed, None

                retryable = resp.status_code == 429 or 500 <= resp.status_code < 600
                if retryable and attempt < MAX_RETRIES:
                    backoff = RETRY_BACKOFF[attempt]
                    if backoff >= _remaining():
                        return None, "timeout"
                    await asyncio.sleep(backoff)
                    continue
                return None, f"gemini error {resp.status_code}: {resp.text[:200]}"
    except (asyncio.TimeoutError, TimeoutError):
        return None, "timeout"
    except Exception as exc:
        return None, f"unexpected error: {exc}"
    finally:
        semaphore.release()

    return None, "max retries exceeded"
