# Night Watch Hackathon — Mission 01
Real-time bank fraud rule engine for the Night Watch hackathon (Mission 01).

## Endpoints

- `GET /health` → **200** `{"status":"ok"}` — implemented.
- `POST /decide` — **planned**: accepts one bank event JSON, returns one decision JSON.

## Stack

- Python 3.12
- FastAPI
- uvicorn
- 1 worker

## Local run

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
uvicorn main:app --reload
```

## Test

```bash
curl -s http://127.0.0.1:8000/health
```

## Deployment notes

- Render web service, **ONE** instance.
- Region: Singapore.
- Health check path: `/health`.
- External uptime bot pings `/health` every 5 minutes.
- **Auto-Deploy must be OFF** before submission.

## Architecture summary (short bullets; /decide parts marked as planned)

- **Ordering engine** — per-session seq buffer; 1500 ms gap timeout; duplicate replay; STALE_SEQ handling.
- **Ledger** — balances, holds, capacity per Dhaka hour, verdicts, freeze.
- **Features / facts** — windowed history features from the keyword table.
- **Rule compiler** — English → JSON via Gemini + deterministic validation + cache.
- **Evaluator** — strict JSON types, priority order, stop flag.

## Environment variables (NAMES ONLY)

- `GEMINI_API_KEY`
- `GEMINI_MODEL`

Never commit or expose their values.

## Assumptions and open questions

- 8 s per-request budget.
- In-memory per-session state with no session eviction during the 48-hour window.
- `combine()` default mode **D**: severity DECLINE > HOLD > APPROVE, all matched reasons in evaluation order, de-duplicated — is an **unproven interpretation** the organizers have been asked about.

## AI tools and models used

a) **Runtime:** Gemini, model name read from `GEMINI_MODEL` (write **"TODO: fill in"** if the real value is unknown), used only to compile rule text into JSON.

b) **Development:** opencode with the model **"SubQ Savant 1.4 Free"**; Claude (Anthropic) was used to review the plan and the specification.