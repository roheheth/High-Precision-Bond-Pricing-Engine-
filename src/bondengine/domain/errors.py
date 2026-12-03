"""Typed errors and standardized error codes for BondEngine."""

from __future__ import annotations

from enum import Enum
from typing import Any


class ErrorCode(str, Enum):
    """Machine-readable error codes emitted across domain, pricing, batch, and API layers."""

    INVALID_DATE_ORDER = "INVALID_DATE_ORDER"
    SETTLEMENT_AFTER_MATURITY = "SETTLEMENT_AFTER_MATURITY"
    SETTLEMENT_BEFORE_ISSUE = "SETTLEMENT_BEFORE_ISSUE"
    UNSUPPORTED_DAYCOUNT = "UNSUPPORTED_DAYCOUNT"
    MISSING_REFERENCE_PERIOD = "MISSING_REFERENCE_PERIOD"
    INVALID_REFERENCE_PERIOD = "INVALID_REFERENCE_PERIOD"
    INVALID_FREQUENCY = "INVALID_FREQUENCY"
    INVALID_BUSINESS_DAY_CONVENTION = "INVALID_BUSINESS_DAY_CONVENTION"
    INVALID_TERM_SHEET = "INVALID_TERM_SHEET"
    INVALID_SCHEDULE = "INVALID_SCHEDULE"
    INVALID_AMORTIZATION = "INVALID_AMORTIZATION"
    INVALID_STEP_UP = "INVALID_STEP_UP"
    INVALID_YIELD = "INVALID_YIELD"
    INVALID_PRICE = "INVALID_PRICE"
    NO_YIELD_SOLUTION = "NO_YIELD_SOLUTION"
    INVALID_CURVE = "INVALID_CURVE"
    INVALID_INPUT = "INVALID_INPUT"
    BATCH_SIZE_LIMIT_EXCEEDED = "BATCH_SIZE_LIMIT_EXCEEDED"


class BondEngineError(Exception):
    """Base typed exception carrying an explicit error code, message, and fix hint."""

    def __init__(
        self,
        code: ErrorCode,
        message: str,
        fix_hint: str = "",
        details: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(f"[{code.value}] {message}")
        self.code = code
        self.message = message
        self.fix_hint = fix_hint
        self.details: dict[str, Any] = dict(details) if details is not None else {}

    def to_dict(self) -> dict[str, Any]:
        """Serialize error into a deterministic JSON-compatible structure."""
        return {
            "code": self.code.value,
            "message": self.message,
            "fix_hint": self.fix_hint,
            "details": dict(sorted(self.details.items())),
        }
