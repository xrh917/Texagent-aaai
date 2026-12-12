"""Shared token-usage helpers for evaluator interaction-cost scoring.

Policy (aligned with GCS):
- Use real token usage only from ``metadata.total_tokens``.
- Do not approximate from prompt/output character counts.
- If usage is missing, mark as ``token_record_status=not_found`` and return
  ``interaction_cost=None``.
"""

from __future__ import annotations

from typing import Any, Dict, Optional


def _safe_optional_float(value: Any) -> Optional[float]:
    if value in (None, ""):
        return None
    try:
        return float(value)
    except Exception:
        return None


def _safe_non_negative_int(value: Any, default: int = 1) -> int:
    try:
        parsed = int(value)
        return parsed if parsed >= 0 else default
    except Exception:
        return default


def compute_interaction_cost_from_metadata(pred: Dict[str, Any]) -> Dict[str, Any]:
    """Compute interaction-cost metrics from prediction metadata.

    Returns:
      {
        "interaction_cost": Optional[float],
        "total_tokens": Optional[float],
        "num_turns": int,
        "token_cost": Optional[float],
        "turn_cost": Optional[float],
        "token_record_status": "usage" | "not_found",
      }
    """
    metadata = (pred or {}).get("metadata", {}) or {}
    num_turns = _safe_non_negative_int(metadata.get("num_turns", 1), default=1)

    total_tokens = _safe_optional_float(metadata.get("total_tokens"))
    if total_tokens is None:
        return {
            "interaction_cost": None,
            "total_tokens": None,
            "num_turns": num_turns,
            "token_cost": None,
            "turn_cost": None,
            "token_record_status": "not_found",
        }

    token_cost = min(1.0, total_tokens / 10000.0)
    turn_cost = min(1.0, num_turns / 10.0)
    interaction_cost = round(0.7 * token_cost + 0.3 * turn_cost, 4)

    return {
        "interaction_cost": interaction_cost,
        "total_tokens": round(total_tokens, 2),
        "num_turns": num_turns,
        "token_cost": round(token_cost, 4),
        "turn_cost": round(turn_cost, 4),
        "token_record_status": "usage",
    }
