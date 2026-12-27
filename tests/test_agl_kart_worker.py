"""Unit tests for Microsoft Agent Lightning KART-9000 worker skill parser."""
from __future__ import annotations

from agents.agentic_vllm.agl_kart_worker import parse_skill


def test_parse_skill_valid_json() -> None:
    assert parse_skill('{"skill": "COLLECT", "reason": "low ammo"}') == ("COLLECT", True)
    assert parse_skill('```json\n{"skill": "evade", "reason": "low hp"}\n```') == ("EVADE", True)


def test_parse_skill_fallback() -> None:
    assert parse_skill("I should RECOVER right now") == ("RECOVER", False)
    assert parse_skill("nonsense output") == ("ATTACK", False)
