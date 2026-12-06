"""Immutable, strictly validated bond term sheet model."""

from __future__ import annotations

import math
from datetime import date, datetime
from enum import IntEnum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator, model_validator

from bondengine.domain.calendar import (
    BusinessDayConvention,
    HolidayCalendar,
    parse_business_day_convention,
)
from bondengine.domain.daycount import DayCountConvention, parse_day_count
from bondengine.domain.errors import BondEngineError, ErrorCode


class Frequency(IntEnum):
    """Coupon compounding / payment frequency per year."""

    ANNUAL = 1
    SEMI_ANNUAL = 2
    QUARTERLY = 4
    MONTHLY = 12


_FREQ_STR_ALIASES: dict[str, Frequency] = {
    "1": Frequency.ANNUAL,
    "ANNUAL": Frequency.ANNUAL,
    "ANN": Frequency.ANNUAL,
    "A": Frequency.ANNUAL,
    "2": Frequency.SEMI_ANNUAL,
    "SEMI": Frequency.SEMI_ANNUAL,
    "SEMI-ANNUAL": Frequency.SEMI_ANNUAL,
    "SEMI_ANNUAL": Frequency.SEMI_ANNUAL,
    "SEMIANNUAL": Frequency.SEMI_ANNUAL,
    "S": Frequency.SEMI_ANNUAL,
    "4": Frequency.QUARTERLY,
    "QUARTERLY": Frequency.QUARTERLY,
    "Q": Frequency.QUARTERLY,
    "12": Frequency.MONTHLY,
    "MONTHLY": Frequency.MONTHLY,
    "M": Frequency.MONTHLY,
}


def parse_frequency(value: int | str | Frequency) -> Frequency:
    """Strictly parse coupon frequency, rejecting booleans and non-integer floats."""
    if isinstance(value, Frequency):
        return value
    if isinstance(value, bool):
        raise BondEngineError(
            ErrorCode.INVALID_FREQUENCY,
            "Boolean value is not a valid coupon frequency.",
            fix_hint="Use 1 (Annual), 2 (Semi-Annual), 4 (Quarterly), or 12 (Monthly).",
        )
    if isinstance(value, int):
        try:
            return Frequency(value)
        except ValueError as exc:
            raise BondEngineError(
                ErrorCode.INVALID_FREQUENCY,
                f"Unsupported coupon frequency integer: {value}.",
                fix_hint="Use 1 (Annual), 2 (Semi-Annual), 4 (Quarterly), or 12 (Monthly).",
            ) from exc
    if isinstance(value, str):
        key = value.strip().upper()
        if key in _FREQ_STR_ALIASES:
            return _FREQ_STR_ALIASES[key]
        raise BondEngineError(
            ErrorCode.INVALID_FREQUENCY,
            f"Unsupported coupon frequency string: {value!r}.",
            fix_hint="Use annual, semi, quarterly, monthly (or 1, 2, 4, 12).",
        )
    raise BondEngineError(
        ErrorCode.INVALID_FREQUENCY,
        f"Unsupported coupon frequency type: {type(value).__name__}.",
        fix_hint="Use 1, 2, 4, or 12.",
    )


def strict_date(value: Any, field_name: str) -> date:
    """Strictly parse a calendar date or YYYY-MM-DD ISO string (rejecting datetime)."""
    if isinstance(value, datetime):
        raise BondEngineError(
            ErrorCode.INVALID_TERM_SHEET,
            f"{field_name} must be a calendar date, not datetime.",
            fix_hint="Pass a datetime.date or YYYY-MM-DD string.",
        )
    if isinstance(value, date):
        return value
    if isinstance(value, str):
        text = value.strip()
        if len(text) != 10:
            raise BondEngineError(
                ErrorCode.INVALID_TERM_SHEET,
                f"{field_name} invalid ISO date {value!r}; expected YYYY-MM-DD.",
                fix_hint="Format dates strictly as YYYY-MM-DD.",
            )
        try:
            return date.fromisoformat(text)
        except ValueError as exc:
            raise BondEngineError(
                ErrorCode.INVALID_TERM_SHEET,
                f"{field_name} invalid calendar date {value!r}: {exc}",
                fix_hint="Verify calendar month and day (e.g., leap years).",
            ) from exc
    raise BondEngineError(
        ErrorCode.INVALID_TERM_SHEET,
        f"{field_name} must be a date or YYYY-MM-DD string, got {type(value).__name__}.",
    )


_strict_date = strict_date


def parse_strict_seed(value: Any, *, field_name: str = "seed", allow_str: bool = False) -> int:
    """Strictly parse RNG seed as integer in [0, 2^32 - 1], rejecting bool/float/malformed values."""
    if isinstance(value, bool):
        raise BondEngineError(
            ErrorCode.INVALID_INPUT,
            f"{field_name} must be an integer in [0, 4294967295], not boolean.",
        )
    if isinstance(value, int):
        parsed = value
    elif allow_str and isinstance(value, str):
        text = value.strip()
        if not text or not (text.isdigit() or (text[0] in ("+", "-") and text[1:].isdigit())):
            raise BondEngineError(
                ErrorCode.INVALID_INPUT,
                f"{field_name} must be an integer in [0, 4294967295], got {value!r}.",
            )
        parsed = int(text)
    else:
        raise BondEngineError(
            ErrorCode.INVALID_INPUT,
            f"{field_name} must be an integer in [0, 4294967295], got {type(value).__name__}.",
        )
    if parsed < 0 or parsed > (2**32 - 1):
        raise BondEngineError(
            ErrorCode.INVALID_INPUT,
            f"{field_name} must be in [0, 4294967295], got {parsed}.",
        )
    return parsed


def _strict_finite_float(value: Any, field_name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise BondEngineError(
            ErrorCode.INVALID_TERM_SHEET,
            f"{field_name} must be a finite number (no bool or string coercion), got {type(value).__name__}.",
            fix_hint=f"Pass a numeric int or float for {field_name}.",
        )
    fval = float(value)
    if not math.isfinite(fval):
        raise BondEngineError(
            ErrorCode.INVALID_TERM_SHEET,
            f"{field_name} must be finite (NaN/Inf rejected), got {value!r}.",
            fix_hint=f"Provide a finite number for {field_name}.",
        )
    return fval


class StepUpCoupon(BaseModel):
    """Scheduled coupon rate change effective from ``effective_date`` onward."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    effective_date: date
    coupon_rate: float

    @field_validator("effective_date", mode="before")
    @classmethod
    def _val_date(cls, v: Any) -> date:
        return _strict_date(v, "step_up.effective_date")

    @field_validator("coupon_rate", mode="before")
    @classmethod
    def _val_rate(cls, v: Any) -> float:
        rate = _strict_finite_float(v, "step_up.coupon_rate")
        if rate < 0.0:
            raise BondEngineError(
                ErrorCode.INVALID_STEP_UP,
                f"Step-up coupon_rate must be >= 0, got {rate}.",
                fix_hint="Use non-negative decimal rates (e.g. 0.085 for 8.5%).",
            )
        return rate


class AmortizationStep(BaseModel):
    """Scheduled principal repayment on ``payment_date``."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    payment_date: date
    principal_amount: float

    @field_validator("payment_date", mode="before")
    @classmethod
    def _val_date(cls, v: Any) -> date:
        return _strict_date(v, "amortization.payment_date")

    @field_validator("principal_amount", mode="before")
    @classmethod
    def _val_principal(cls, v: Any) -> float:
        amt = _strict_finite_float(v, "amortization.principal_amount")
        if amt <= 0.0:
            raise BondEngineError(
                ErrorCode.INVALID_AMORTIZATION,
                f"Amortization principal_amount must be > 0, got {amt}.",
                fix_hint="Each amortization step must repay a positive principal amount.",
            )
        return amt


class BondTermSheet(BaseModel):
    """Immutable, strictly validated bond term sheet."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    identifier: str
    currency: str = "INR"
    face_value: float = 100.0
    coupon_rate: float
    frequency: Frequency
    day_count: DayCountConvention
    issue_date: date
    maturity_date: date
    first_coupon_date: date | None = None
    last_regular_date: date | None = None
    business_day_convention: BusinessDayConvention = BusinessDayConvention.MODIFIED_FOLLOWING
    holiday_calendar: HolidayCalendar = Field(default_factory=HolidayCalendar)
    end_of_month: bool = True
    redemption_percent: float = 100.0
    step_up_schedule: tuple[StepUpCoupon, ...] | None = None
    amortization_schedule: tuple[AmortizationStep, ...] | None = None

    @field_validator("identifier", mode="before")
    @classmethod
    def _val_identifier(cls, v: Any) -> str:
        if not isinstance(v, str) or not v.strip():
            raise BondEngineError(
                ErrorCode.INVALID_TERM_SHEET,
                "identifier must be a non-empty string.",
                fix_hint="Provide a non-empty bond identifier such as 'INE001A07001'.",
            )
        return v.strip()

    @field_validator("currency", mode="before")
    @classmethod
    def _val_currency(cls, v: Any) -> str:
        if not isinstance(v, str) or len(v.strip()) != 3 or not v.strip().isalpha():
            raise BondEngineError(
                ErrorCode.INVALID_TERM_SHEET,
                f"currency must be a 3-letter ISO currency code, got {v!r}.",
                fix_hint="Use a 3-letter code such as 'INR' or 'USD'.",
            )
        return v.strip().upper()

    @field_validator("face_value", mode="before")
    @classmethod
    def _val_face(cls, v: Any) -> float:
        val = _strict_finite_float(v, "face_value")
        if val <= 0.0:
            raise BondEngineError(
                ErrorCode.INVALID_TERM_SHEET,
                f"face_value must be > 0, got {val}.",
                fix_hint="Provide a positive face value (e.g., 100.0 or 1000.0).",
            )
        return val

    @field_validator("coupon_rate", mode="before")
    @classmethod
    def _val_coupon(cls, v: Any) -> float:
        val = _strict_finite_float(v, "coupon_rate")
        if val < 0.0:
            raise BondEngineError(
                ErrorCode.INVALID_TERM_SHEET,
                f"coupon_rate must be >= 0, got {val}.",
                fix_hint="Use decimal coupon rate >= 0 (e.g. 0.0825 for 8.25%).",
            )
        return val

    @field_validator("redemption_percent", mode="before")
    @classmethod
    def _val_redemption(cls, v: Any) -> float:
        val = _strict_finite_float(v, "redemption_percent")
        if val <= 0.0:
            raise BondEngineError(
                ErrorCode.INVALID_TERM_SHEET,
                f"redemption_percent must be > 0, got {val}.",
                fix_hint="Default redemption_percent is 100.0.",
            )
        return val

    @field_validator("frequency", mode="before")
    @classmethod
    def _val_frequency(cls, v: Any) -> Frequency:
        return parse_frequency(v)

    @field_validator("day_count", mode="before")
    @classmethod
    def _val_day_count(cls, v: Any) -> DayCountConvention:
        return parse_day_count(v)

    @field_validator("business_day_convention", mode="before")
    @classmethod
    def _val_bdc(cls, v: Any) -> BusinessDayConvention:
        return parse_business_day_convention(v)

    @field_validator("end_of_month", mode="before")
    @classmethod
    def _val_eom(cls, v: Any) -> bool:
        if not isinstance(v, bool):
            raise BondEngineError(
                ErrorCode.INVALID_TERM_SHEET,
                f"end_of_month must be a boolean, got {type(v).__name__}.",
                fix_hint="Pass True or False without coercion.",
            )
        return v

    @field_validator("issue_date", "maturity_date", mode="before")
    @classmethod
    def _val_required_date(cls, v: Any, info: Any) -> date:
        return _strict_date(v, info.field_name)

    @field_validator("first_coupon_date", "last_regular_date", mode="before")
    @classmethod
    def _val_optional_date(cls, v: Any, info: Any) -> date | None:
        if v is None:
            return None
        return _strict_date(v, info.field_name)

    @field_validator("holiday_calendar", mode="before")
    @classmethod
    def _val_calendar(cls, v: Any) -> HolidayCalendar:
        if isinstance(v, HolidayCalendar):
            return v
        if isinstance(v, dict):
            dates = v.get("holidays", ())
            name = v.get("name", "CUSTOM")
            weekend_days = v.get("weekend_days", (5, 6))
            return HolidayCalendar.from_dates(dates, name=name, weekend_days=weekend_days)
        raise BondEngineError(
            ErrorCode.INVALID_TERM_SHEET,
            f"holiday_calendar must be a HolidayCalendar or dict, got {type(v).__name__}.",
        )

    @model_validator(mode="after")
    def _validate_cross_fields(self) -> BondTermSheet:
        if self.maturity_date <= self.issue_date:
            raise BondEngineError(
                ErrorCode.INVALID_DATE_ORDER,
                f"maturity_date ({self.maturity_date}) must be after issue_date ({self.issue_date}).",
                fix_hint="Ensure maturity_date > issue_date.",
            )
        if self.first_coupon_date is not None:
            if not (self.issue_date < self.first_coupon_date <= self.maturity_date):
                raise BondEngineError(
                    ErrorCode.INVALID_DATE_ORDER,
                    (
                        f"first_coupon_date ({self.first_coupon_date}) must satisfy "
                        f"issue_date ({self.issue_date}) < first_coupon_date <= maturity_date ({self.maturity_date})."
                    ),
                    fix_hint="Place first_coupon_date strictly after issue_date and on or before maturity_date.",
                )
        if self.last_regular_date is not None:
            if not (self.issue_date <= self.last_regular_date < self.maturity_date):
                raise BondEngineError(
                    ErrorCode.INVALID_DATE_ORDER,
                    (
                        f"last_regular_date ({self.last_regular_date}) must satisfy "
                        f"issue_date ({self.issue_date}) <= last_regular_date < maturity_date ({self.maturity_date})."
                    ),
                    fix_hint="Place last_regular_date on or after issue_date and strictly before maturity_date.",
                )
        if self.first_coupon_date is not None and self.last_regular_date is not None:
            if self.first_coupon_date > self.last_regular_date:
                raise BondEngineError(
                    ErrorCode.INVALID_DATE_ORDER,
                    (
                        f"first_coupon_date ({self.first_coupon_date}) cannot be after "
                        f"last_regular_date ({self.last_regular_date})."
                    ),
                    fix_hint="Ensure first_coupon_date <= last_regular_date.",
                )

        if self.step_up_schedule is not None:
            if len(self.step_up_schedule) == 0:
                raise BondEngineError(
                    ErrorCode.INVALID_STEP_UP,
                    "step_up_schedule cannot be empty when provided; pass None if fixed coupon.",
                )
            prev_date: date | None = None
            for step in self.step_up_schedule:
                if not (self.issue_date <= step.effective_date < self.maturity_date):
                    raise BondEngineError(
                        ErrorCode.INVALID_STEP_UP,
                        (
                            f"Step-up effective_date ({step.effective_date}) must satisfy "
                            f"issue_date <= effective_date < maturity_date."
                        ),
                    )
                if prev_date is not None and step.effective_date <= prev_date:
                    raise BondEngineError(
                        ErrorCode.INVALID_STEP_UP,
                        "step_up_schedule effective_date entries must be strictly increasing.",
                    )
                prev_date = step.effective_date

        if self.amortization_schedule is not None:
            if len(self.amortization_schedule) == 0:
                raise BondEngineError(
                    ErrorCode.INVALID_AMORTIZATION,
                    "amortization_schedule cannot be empty when provided; pass None for bullet bond.",
                )
            prev_amort_date: date | None = None
            total_principal = 0.0
            for step in self.amortization_schedule:
                if not (self.issue_date < step.payment_date <= self.maturity_date):
                    raise BondEngineError(
                        ErrorCode.INVALID_AMORTIZATION,
                        (
                            f"Amortization payment_date ({step.payment_date}) must satisfy "
                            f"issue_date < payment_date <= maturity_date."
                        ),
                    )
                if prev_amort_date is not None and step.payment_date <= prev_amort_date:
                    raise BondEngineError(
                        ErrorCode.INVALID_AMORTIZATION,
                        "amortization_schedule payment_date entries must be strictly increasing.",
                    )
                prev_amort_date = step.payment_date
                total_principal += step.principal_amount

            expected_total = self.face_value * (self.redemption_percent / 100.0)
            tol = 1e-9 * max(1.0, expected_total)
            if abs(total_principal - expected_total) > tol:
                raise BondEngineError(
                    ErrorCode.INVALID_AMORTIZATION,
                    (
                        f"Sum of amortization principal payments ({total_principal}) does not equal "
                        f"expected total redemption ({expected_total})."
                    ),
                    fix_hint="Ensure sum of amortization_schedule principal_amount equals face_value * (redemption_percent / 100).",
                )

        return self

    @property
    def is_zero_coupon(self) -> bool:
        """Return True when base coupon is 0 and no positive step-up coupon exists."""
        if self.coupon_rate != 0.0:
            return False
        if self.step_up_schedule is None:
            return True
        return all(step.coupon_rate == 0.0 for step in self.step_up_schedule)


def parse_term_sheet(data: dict[str, Any]) -> BondTermSheet:
    """Validate a raw dictionary into a BondTermSheet, converting Pydantic errors to BondEngineError."""
    if not isinstance(data, dict):
        raise BondEngineError(
            ErrorCode.INVALID_TERM_SHEET,
            f"Term sheet input must be a mapping, got {type(data).__name__}.",
        )
    try:
        return BondTermSheet.model_validate(data)
    except BondEngineError:
        raise
    except ValidationError as exc:
        raise BondEngineError(
            ErrorCode.INVALID_TERM_SHEET,
            f"Term sheet validation failed: {exc.errors()[0].get('msg', str(exc))}",
            fix_hint="Check all required term-sheet fields and types.",
            details={"validation_errors": exc.errors()},
        ) from exc
