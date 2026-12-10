"""
Prompt builder for Gemini: embeds the COMPLETE keyword table, §1.7 conventions,
near-duplicate warnings, and few-shot examples from rule_language.txt.
"""

KEYWORD_TABLE = """
EVENT TYPES (event.type values):
- LOGIN: login
- DEVICE_CHANGE: device change
- SIM_SWAP: SIM swap
- PASSWORD_RESET: password reset
- BENEFICIARY_ADD: beneficiary add
- TRANSFER: transfer
- MFS_CASHOUT: MFS cash-out
- CARD_TXN: card payment
- BILL_PAY: bill payment
- SALARY_CREDIT: salary credit
- REMITTANCE_IN: incoming remittance
- ANALYST_VERDICT: analyst verdict

EVENT FIELDS (event.<path>):
- event.type: event type (one of the above)
- event.amount: amount in whole Taka (money events)
- event.account_id: customer's own account (money events)
- event.customer.id: the customer
- event.customer.segment: STUDENT, SALARIED, BUSINESS, ELDERLY, EXPAT_FAMILY, GENERAL
- event.customer.age_band: 18-25, 26-35, 36-45, 46-59, 60+
- event.customer.account_age_days: days since account opened
- event.customer.last_active_days: days since last active before tonight
- event.customer.avg_monthly_out: average monthly outgoing amount in Taka
- event.customer.home_geo: customer's usual city/district
- event.geo: where event was made (transfer, MFS cash-out, login)
- event.device_id: device used (transfer, login, password reset)
- event.rail: transfer rail: NPSB, BEFTN, RTGS, INTERNAL
- event.memo: free text on transfer/MFS cash-out; may be absent/null
- event.counterparty.account_id: payee's account (transfer)
- event.counterparty.bank: payee's bank (transfer)
- event.counterparty.name: payee's name (transfer)
- event.counterparty.first_seen: date customer first paid this payee, or null (transfer)
- event.agent_id: MFS agent (MFS cash-out)
- event.card_id: card used (card payment)
- event.merchant.id: merchant (card payment)
- event.merchant.category: what merchant sells, e.g. GROCERY (card payment)
- event.merchant.country: merchant's country, e.g. BD (card payment)
- event.entry_mode: ONLINE or POS (card payment)
- event.biller_category: e.g. ELECTRICITY (bill payment)
- event.source: who paid the salary (salary credit)
- event.source_country: where remittance came from (incoming remittance)
- event.success: whether login worked (login)
- event.old_device_id: device before change (device change)
- event.new_device_id: device after change (device change)
- event.method: password reset method, e.g. SMS_OTP, CALL_CENTER (password reset)
- event.beneficiary.account_id: account saved as payee (beneficiary add)
- event.beneficiary.bank: saved payee's bank (beneficiary add)
- event.beneficiary.name: saved payee's name (beneficiary add)
- event.ref_seq: seq of earlier event the verdict is about (analyst verdict)
- event.verdict: FRAUD or LEGIT (analyst verdict)

BUILT-IN FACTS:
- account.balance: what customer could still spend from account_id just before this event (money-out only)
- txn.hour: hour in Dhaka when event happened, 0-23 (money-out only)
- txn.geo_is_home: whether geo equals customer.home_geo (money-out with geo; missing otherwise)
- txn.amount_pct_of_monthly_avg: floor(amount × 100 / max(1, avg_monthly_out)) (money-out only)
- counterparty.is_new: whether transfer to payee customer never paid before (first_seen is null) (transfer only)
- counterparty.first_seen_days: days ago customer first paid this payee (transfer only; missing if first_seen null)
- counterparty.confirmed_fraud: whether analysts confirmed payee as fraudster (transfer only)
- counterparty.mins_since_beneficiary_add: full minutes since customer last added this payee as beneficiary (transfer only; missing if never)

FEATURES (f.<name>):
Each feature with {N} stands for one feature per listed window.

- f.agents_90m: number of different event.agent_id values among earlier MFS_CASHOUT of same account_id in 90 minutes before (both ends included). Current event counts if qualifies. 0 if none.
- f.bills_20m: number of earlier BILL_PAY of same account_id in 20 minutes before (both ends included). Current event does NOT count. 0 if none.
- f.card_30m: number of earlier CARD_TXN of same card_id in 30 minutes before (both ends included). Current event does NOT count. 0 if none.
- f.card_cnt_5m: number of earlier CARD_TXN of same card_id in 5 minutes before (both ends included). Current event does NOT count. 0 if none.
- f.card_count_10m: number of earlier CARD_TXN of same card_id in 10 minutes before (both ends included). Current event does NOT count. 0 if none.
- f.card_max_120m: largest event.amount among earlier CARD_TXN of same card_id in 120 minutes before (both ends included). Current event counts if qualifies. Missing if none.
- f.card_max_30m: largest event.amount among earlier CARD_TXN of same card_id in 30 minutes before (both ends included). Current event does NOT count. Missing if none.
- f.card_txn_15m: number of earlier CARD_TXN of same card_id in 15 minutes before (both ends included). Current event does NOT count. 0 if none.
- f.cash_count_60m: number of earlier MFS_CASHOUT of same customer.id in 60 minutes before (both ends included). Current event does NOT count. 0 if none.
- f.cash_max_45m: largest event.amount among earlier MFS_CASHOUT of same account_id in 45 minutes before (both ends included). Current event does NOT count. Missing if none.
- f.cashouts_10m: number of earlier MFS_CASHOUT of same account_id in 10 minutes before (both ends included). Current event does NOT count. 0 if none.
- f.cp_senders_30m: number of different event.account_id values among earlier TRANSFER of same counterparty.account_id in 30 minutes before (both ends included). Current event counts if qualifies. 0 if none.
- f.cust_amt_60m: sum of event.amount over earlier TRANSFER or LOGIN of same customer.id in 60 minutes before (both ends included); events without amount skipped. Current event does NOT count. 0 if none.
- f.dev_big_60m: number of earlier TRANSFER/MFS_CASHOUT of same device_id with amount ≥ 10000 in 60 minutes before (both ends included). Current event does NOT count. 0 if none.
- f.dev_fail_30m: number of earlier LOGIN of same device_id with success=false in 30 minutes before (both ends included). Current event does NOT count. 0 if none.
- f.dev_people_60m: number of different event.customer.id values among earlier LOGIN/TRANSFER of same device_id in 60 minutes before (both ends included). Current event does NOT count. 0 if none.
- f.devices_60m: number of different event.device_id values among earlier LOGIN of same customer.id in 60 minutes before (both ends included). Current event does NOT count. 0 if none.
- f.failed_25m: number of earlier LOGIN of same customer.id with success=false in 25 minutes before (both ends included). Current event does NOT count. 0 if none.
- f.failed_logins_{N}m: number of earlier LOGIN of same customer.id with success=false in N minutes before (both ends included). Current event does NOT count. 0 if none. N ∈ {20, 30, 45, 60}. NO OTHER WINDOW DEFINED.
- f.last_memo: event.memo of latest earlier TRANSFER of same account_id. Missing if none or no memo.
- f.last_out_memo: event.memo of latest earlier TRANSFER/MFS_CASHOUT of same account_id. Missing if none or no memo.
- f.last_reset_method: event.method of latest earlier PASSWORD_RESET of same customer.id. Missing if none or no method.
- f.mins_since_device_change: whole minutes from latest earlier DEVICE_CHANGE of same customer.id to this event. Missing if none.
- f.mins_since_fail: whole minutes from latest earlier failed LOGIN (success=false) of same customer.id to this event. Missing if none.
- f.mins_since_login: whole minutes from latest earlier successful LOGIN (success=true) of same customer.id to this event. Missing if none.
- f.mins_since_out: whole minutes from latest earlier TRANSFER/MFS_CASHOUT/CARD_TXN/BILL_PAY of same account_id to this event. Missing if none.
- f.mins_since_reset: whole minutes from latest earlier PASSWORD_RESET of same customer.id to this event. Missing if none.
- f.mins_since_sim_swap: whole minutes from latest earlier SIM_SWAP of same customer.id to this event. Missing if none.
- f.new_device: event.new_device_id of latest earlier DEVICE_CHANGE of same customer.id. Missing if none or no new_device_id.
- f.out_cnt_60m: number of earlier TRANSFER/MFS_CASHOUT/CARD_TXN/BILL_PAY of same account_id in 60 minutes before (both ends included). Current event does NOT count. 0 if none.
- f.out_count_{N}m: number of earlier TRANSFER/MFS_CASHOUT/CARD_TXN/BILL_PAY of same account_id in N minutes before (both ends included). Current event does NOT count. 0 if none. N ∈ {10, 15, 20, 25, 30}. NO OTHER WINDOW DEFINED.
- f.out_new_sum_90m: sum of event.amount over earlier TRANSFER of same account_id with counterparty.first_seen missing/null in 90 minutes before (both ends included); events without amount skipped. Current event does NOT count. 0 if none.
- f.out_sum_30m_inc: sum of event.amount over earlier TRANSFER/MFS_CASHOUT/CARD_TXN/BILL_PAY of same account_id in 30 minutes before (both ends included); events without amount skipped. Current event COUNTS if qualifies. 0 if none.
- f.out_sum_{N}m: sum of event.amount over earlier TRANSFER/MFS_CASHOUT/CARD_TXN/BILL_PAY of same account_id in N minutes before (both ends included); events without amount skipped. Current event does NOT count. 0 if none. N ∈ {15, 30, 60, 90}. NO OTHER WINDOW DEFINED.
- f.payers_60m: number of different event.account_id values among earlier TRANSFER of same counterparty.account_id in 60 minutes before (both ends included). Current event does NOT count. 0 if none.
- f.senders_15m: number of different event.account_id values among earlier TRANSFER of same counterparty.account_id in 15 minutes before (both ends included). Current event COUNTS if qualifies. 0 if none.
- f.senders_to_cp_60m: number of different event.account_id values among earlier TRANSFER of same counterparty.account_id in 60 minutes before (both ends included). Current event COUNTS if qualifies. 0 if none.
- f.small_card_10m: number of earlier CARD_TXN of same card_id with amount ≤ 100 in 10 minutes before (both ends included). Current event does NOT count. 0 if none.
- f.tr_max_60m: largest event.amount among earlier TRANSFER of same account_id in 60 minutes before (both ends included). Current event does NOT count. Missing if none.

OUTCOME WORDS:
- APPROVE: "approve"
- HOLD: "hold"
- DECLINE: "decline"
- ACCOUNT_TAKEOVER: "account takeover"
- MULE_ACTIVITY: "mule activity"
- SOCIAL_ENGINEERING_SCAM: "social engineering scam"
- CARD_TESTING: "card testing"
- DORMANT_REACTIVATION: "dormant reactivation"
- NONE: "no fraud reason"
- freeze: "freeze the account"
- stop: "don't check any further rules"
- continue: "keep checking the rest"
"""

CONVENTIONS = """
§1.7 CONVENTIONS (must be followed exactly):

NAMES: Never code names. Everything named by its meaning with enough detail that exactly one keyword fits.
  Example: "the number of outgoing payments (transfers, MFS cash-outs, card payments or bill payments) from the same account in the 10 minutes before this one" → f.out_count_10m.
  Outgoing payments ALWAYS said with their four kinds.

NUMBERS: In digits exactly as in the rule: 50000, 60, -5. Never spelled out, rounded, abbreviated (50k, "an hour") or with separators. "Taka" or "minutes" may follow.

OPEN TEXT VALUES: Memo words, names, places, merchant/biller categories, reset methods: in double quotes, exactly, with case, spacing and Bangla kept: "Cash", "GROCERY".

PUBLISHED ENUM VALUES: Rails, segments, age bands, entry modes, verdicts may be said in plain words fitting exactly one value: "sent by RTGS", "elderly customers", "aged 60 or more" for "60+".

TYPES: Booleans are true/false; null is null. When a value's type differs from what the fact holds, the type is named: "the number 1", "the string \"7000\"".

BOUNDARIES (exact phrases, no vague words):
  gte: "X or more", "at least X"
  lte: "X or less", "no more than X"
  gt: "more than X"
  lt: "less than X"
  NEVER: "over", "under", "above", "below", "up to", "within", "between", "around", "about".

NOT AND MISSING:
  neq: "is not equal to", "is something other than"
  not: "it is not the case that …", said once over the whole group it covers
  is_missing: "is missing or null"
  "Unless" is NEVER used.

LISTS:
  Every element, in order: "is one of", "is none of" (also for list of one: "is none of these: \"BD\"").
  "is not equal to" is ONLY ever neq.
  contains_any: "contains any of these, ignoring case: …"
  Empty list/group said as one with what it gives: "one of an empty list of values, which is never true", "all of an empty list of conditions are met, which is always true".

GROUPING: Never bare "A and B or C". Nested all/any said as:
  "both … and …", "either … or …", "all of these: …", "any one of these: …", or spoken list ("three things: …").

NOTHING EXTRA: Every part of the condition is said, and nothing else: no purpose ("this one is about SIM swaps"), no extra condition.

OUTCOME (always said completely, once):
  Decision: "approve it" / "hold it (for the analysts)" / "decline it" — said even when equals default.
  Reason: "as an account takeover", "as mule activity", "as a social engineering scam", "as card testing", "as a dormant reactivation"; NONE: "with no fraud reason".
  Freeze: true → "and freeze the account". Otherwise nothing said.
  Stop: true → "and don't check any further rules". false → "and keep checking the rest". ALWAYS said.
  Words "stop", "block", "reject", "flag", "allow" NEVER used for outcome.
"""

NEAR_DUPLICATE_WARNING = """
IMPORTANT — NEAR-DUPLICATE RULES:
The same logical rule may be rephrased across ruleset updates (e.g., R-1 → R-2).
The compiled JSON MUST be semantically identical even when wording changes.
Key phrases that signal the SAME logic:
- "X minutes ago or less" / "X minutes or less since" → lte X on mins_since feature
- "X or more" / "at least X" → gte X
- "X or less" / "no more than X" → lte X
- "more than X" → gt X, "less than X" → lt X
- "three things come together" / "both ... and ..." / "all of these" → all [...]
- "either ... or ..." / "any one of these" → any [...]
- "it is not the case that ..." → not { ... }
- "never paid before" / "first_seen is null" → counterparty.is_new eq true
"""

FEW_SHOT_EXAMPLES = """
FEW-SHOT EXAMPLES (exact texts from rule_language.txt §1.7 with their exact compiled JSON):

EXAMPLE 1 (Night 0, R-ATO-02, first phrasing):
Text:
"If the customer's SIM was swapped 60 minutes ago or less, and it's a transfer to a payee they have never paid before, and on top of both of those either the amount is 50000 Taka or more or the account has already sent 1 or more outgoing payments (transfers, MFS cash-outs, card payments or bill payments) in the 10 minutes before this one, then decline it as an account takeover, freeze the account, and don't check any further rules."

Compiled JSON:
{
  "id": "R-ATO-02",
  "when": {
    "all": [
      { "fact": "f.mins_since_sim_swap", "op": "lte", "value": 60 },
      { "fact": "counterparty.is_new", "op": "eq", "value": true },
      { "any": [
        { "fact": "event.amount", "op": "gte", "value": 50000 },
        { "fact": "f.out_count_10m", "op": "gte", "value": 1 }
      ]}
    ]
  },
  "then": { "decision": "DECLINE", "reason": "ACCOUNT_TAKEOVER", "freeze": true },
  "stop": true
}

EXAMPLE 2 (Night 0, R-ATO-02, second phrasing — RULES_UPDATE R-2):
Text:
"Decline it as an account takeover and freeze the account when three things come together: the customer's latest SIM swap was 60 minutes ago or less, it's a transfer to a payee this customer has never paid before, and either the amount is at least 50000 Taka or this account already made at least 1 outgoing payment (a transfer, MFS cash-out, card payment or bill payment) in the 10 minutes before this one. Once that matches, don't check any further rules."

Compiled JSON (MUST BE IDENTICAL to Example 1):
{
  "id": "R-ATO-02",
  "when": {
    "all": [
      { "fact": "f.mins_since_sim_swap", "op": "lte", "value": 60 },
      { "fact": "counterparty.is_new", "op": "eq", "value": true },
      { "any": [
        { "fact": "event.amount", "op": "gte", "value": 50000 },
        { "fact": "f.out_count_10m", "op": "gte", "value": 1 }
      ]}
    ]
  },
  "then": { "decision": "DECLINE", "reason": "ACCOUNT_TAKEOVER", "freeze": true },
  "stop": true
}

EXAMPLE 3 (Night 0, R-ATO-03, RULES_UPDATE R-2):
Text:
"If the customer has failed to log in 2 or more times in the 45 minutes before this event, and their SIM was swapped 60 minutes ago or less, hold it for the analysts as an account takeover, and keep checking the rest."

Compiled JSON (rule_language.txt section 1.7 prints this then-object without
freeze because freeze is only said on DECLINE rules; the compiler contract
always carries freeze, normalised to false when not said, so output it):
{
  "id": "R-ATO-03",
  "when": {
    "all": [
      { "fact": "f.failed_logins_45m", "op": "gte", "value": 2 },
      { "fact": "f.mins_since_sim_swap", "op": "lte", "value": 60 }
    ]
  },
  "then": { "decision": "HOLD", "reason": "ACCOUNT_TAKEOVER", "freeze": false },
  "stop": false
}
"""

OUTPUT_INSTRUCTIONS = """
OUTPUT REQUIREMENTS:
- Output ONLY the compiled rule JSON object (no markdown, no explanation, no extra text).
- Use EXACT keyword strings from the keyword table above.
- Undefined names (not in keyword table) stay UNDEFINED — they read as missing facts. Do NOT invent or map them.
  In particular, a feature window the table does not define (e.g. f.out_count_40m when the
  text says 40 minutes) stays exactly as the text says it: NEVER snap it to the nearest
  defined window. The same goes for any undefined name: keep a fact name that preserves the
  undefined meaning instead of substituting a defined keyword.
- All numbers as integers (no quotes). Booleans as true/false (lowercase).
- then.freeze is ALWAYS present as a boolean: true only on a DECLINE rule whose text says
  "freeze the account", otherwise false. is_missing leaves carry "value": null.
- Strings in double quotes exactly as they appear in text (case, spacing, Bangla preserved).
- "the number N" → integer N. "the string \"X\"" → string "X".
- Condition max depth 5.
- Empty all = true, empty any = false.
"""


def build_prompt(text: str, rule_meta: dict) -> str:
    """Build the complete prompt for Gemini."""
    return f"""You are the Night Watch rule compiler. Compile the following rule text into the exact JSON format.

{KEYWORD_TABLE}

{CONVENTIONS}

{NEAR_DUPLICATE_WARNING}

{FEW_SHOT_EXAMPLES}

{OUTPUT_INSTRUCTIONS}

RULE TO COMPILE:
Rule ID: {rule_meta.get('id', 'unknown')}
Priority: {rule_meta.get('priority', 'unknown')}
Enabled: {rule_meta.get('enabled', 'unknown')}

Text:
{text}

COMPILED JSON:"""