"""
Gemini response schema for ONE compiled rule.

Schema strategy (deliberate choice): we use ``responseMimeType:
"application/json"`` together with ``responseSchema`` (the OpenAPI subset:
OBJECT / STRING / INTEGER / BOOLEAN / ARRAY, ``required``, ``properties``,
``enum``) as the primary path.  A fully recursive condition schema would need
``$defs``/``$ref``, which that subset does not support reliably; using it
would force ``responseJsonSchema`` instead.  So this schema expresses the
top-level rule shape precisely (including the decision/reason enums and a
required boolean ``freeze``) and leaves ``when`` as a bounded/loose OBJECT.
The deterministic validator in validate.py enforces the full condition
language (depth, operators, value types, text cross-checks).
"""

GEMINI_RESPONSE_SCHEMA = {
    "type": "OBJECT",
    "properties": {
        "id": {"type": "STRING"},
        "when": {"type": "OBJECT"},  # loose by design; validate.py enforces the language
        "then": {
            "type": "OBJECT",
            "properties": {
                "decision": {"type": "STRING", "enum": ["APPROVE", "HOLD", "DECLINE"]},
                "reason": {
                    "type": "STRING",
                    "enum": [
                        "ACCOUNT_TAKEOVER",
                        "MULE_ACTIVITY",
                        "SOCIAL_ENGINEERING_SCAM",
                        "CARD_TESTING",
                        "DORMANT_REACTIVATION",
                        "NONE",
                    ],
                },
                "freeze": {"type": "BOOLEAN"},
            },
            "required": ["decision", "reason", "freeze"],
        },
        "stop": {"type": "BOOLEAN"},
    },
    "required": ["id", "when", "then", "stop"],
}
