# Night Watch Hackathon — Mission 01
Real-time bank fraud rule engine for the Night Watch hackathon (Mission 01).

## Endpoints

- `GET /health` → **200** `{"status":"ok"}` — implemented.
- `POST /decide` — accepts one event JSON, returns one response JSON (200 with decision body or 400/409/422 error body `{"error": CODE}`).

## Stack

- Python 3.12
- FastAPI
- uvicorn
- 1 worker

### Modules

- `main.py` — HTTP
- `validation.py` — PS §7/§8.4
- `sessions.py` + `ordering.py` — per-session state, seq buffer, 1500 ms gap timeout, duplicate replay, STALE_SEQ/PAYLOAD_MISMATCH
- `pipeline.py` + `ledger.py` — the 7-step money pipeline, holds, capacity per Dhaka hour, verdicts, freeze
- `features.py` + `facts.py` — keyword-table features and built-in facts
- `evaluator.py` — strict JSON types, priority order, stop, combine
- `compiler/` — English → JSON via Gemini + deterministic validation + cache + template fallback + 422

## Local run and test

```bash
git clone https://github.com/Imran-Ali-101/Turbo-Gen-API.git
cd Turbo-Gen-API
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
uvicorn main:app --reload
```

```bash
python3 -m pytest tests/ -q                      # everything (~680 tests, ~9 s)
python3 -m pytest tests/test_api.py -q           # one module
python3 -m pytest tests/ -q -x                   # stop at the first failure
python3 -m pytest tests/ -q --tb=short -k fuzz   # only matching tests
```

### Night 0 replay

```bash
python3 tests/replay_night0.py --base-url http://127.0.0.1:8000 --night night_0.json
```

## Deployment

- Render web service, **ONE** instance.
- Region: Singapore.
- Build: `pip install -r requirements.txt`
- Start: `uvicorn main:app --host 0.0.0.0 --port $PORT --workers 1`
- Health check path: `/health`
- External uptime bot pings `/health` every 5 minutes.
- **Auto-Deploy must be OFF** before submission.
- No redeploys or commits after the deadline.

## Environment variables (NAMES only)

- `GEMINI_API_KEY`
- `GEMINI_MODEL`

Never commit or expose their values.

## Assumptions and open questions

- `combine()` mode **D**: severity DECLINE > HOLD > APPROVE, all matched reasons in evaluation order, de-duplicated — is an **unproven interpretation** the organizers have been asked about.
- Per-request **8 s** budget.
- In-memory sessions with **no eviction** during the 48-hour window.
- Compiled rules get **priorities** attached from the raw ruleset before evaluation.

## AI tools and models used

a) **Runtime:** Gemini, model name read from `GEMINI_MODEL` — **"Gemini 3.5 Flash Lite"**, used only to compile rule text into JSON.

b) **Development:** opencode with the model **"SubQ Savant 1.4 Free"**; Claude (Anthropic) was used to review the plan and the specification.

c) **Worker agents used during implementation** (subagents orchestrated by the lead):

| Model | Provider | Used for |
|---|---|---|
| muse-ember-1.1-free | opencode | ordering engine, rule compiler, compiler budget fix, fuzz suite |
| iceman-free | opencode | ledger/pipeline, features/evaluator, HTTP integration, API tests |
| nemotron-3.5-lightning-free | opencode | skeleton, docs, Night 0 harness |
| nvidia/nemotron-3.5-lightning:free | OpenRouter | initial Night 0 harness |
| nvidia/nemotron-3-ultra-550b-a55b:free | OpenRouter | attempted features/compiler work (hit the provider's daily free limit; re-dispatched) |
| deepseek-v4.1-flash-free | opencode | attempted features work (hit the free-usage limit; re-dispatched) |
| big-pickle | opencode | attempted compiler work (hit the free-usage limit; re-dispatched) |

No other model names.