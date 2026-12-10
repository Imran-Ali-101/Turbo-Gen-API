"""
Night Watch Rule Compiler Package.

Public API:
- compile_ruleset(ruleset: dict, *, budget_ms: int = 5500) -> dict
"""

from .compile import compile_ruleset, get_last_latency_ms

__all__ = ["compile_ruleset", "get_last_latency_ms"]