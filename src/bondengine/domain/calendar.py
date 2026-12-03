"""Holiday calendars and business-day adjustment conventions."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date, datetime, timedelta
from enum import Enum
from typing import Iterable

from bondengine.domain.errors import BondEngineError, ErrorCode

_MAX_ADJUSTMENT_DAYS = 3660


class BusinessDayConvention(str, Enum):
    """ISDA 2006 Section 4.12 business-day adjustment conventions."""

    FOLLOWING = "Following"
    MODIFIED_FOLLOWING = "Modified Following"
    PRECEDING = "Preceding"
    UNADJUSTED = "Unadjusted"


_BDC_ALIASES: dict[str, BusinessDayConvention] = {
    "FOLLOWING": BusinessDayConvention.FOLLOWING,
    "MODIFIED FOLLOWING": BusinessDayConvention.MODIFIED_FOLLOWING,
    "MODIFIED_FOLLOWING": BusinessDayConvention.MODIFIED_FOLLOWING,
    "MOD FOLLOWING": BusinessDayConvention.MODIFIED_FOLLOWING,
    "MOD FOLL": BusinessDayConvention.MODIFIED_FOLLOWING,
    "PRECEDING": BusinessDayConvention.PRECEDING,
    "UNADJUSTED": BusinessDayConvention.UNADJUSTED,
}


def parse_business_day_convention(value: str | BusinessDayConvention) -> BusinessDayConvention:
    """Parse a business-day convention string or enum without silent fallback."""
    if isinstance(value, BusinessDayConvention):
        return value
    if not isinstance(value, str):
        raise BondEngineError(
            ErrorCode.INVALID_BUSINESS_DAY_CONVENTION,
            f"Business-day convention must be a string, got {type(value).__name__}.",
            fix_hint="Use one of: Following, Modified Following, Preceding, Unadjusted.",
        )
    key = " ".join(value.strip().upper().replace("-", " ").split())
    if key in _BDC_ALIASES:
        return _BDC_ALIASES[key]
    raise BondEngineError(
        ErrorCode.INVALID_BUSINESS_DAY_CONVENTION,
        f"Unsupported business-day convention: {value!r}.",
        fix_hint="Use one of: Following, Modified Following, Preceding, Unadjusted.",
    )


def _coerce_strict_date(value: date | str) -> date:
    """Parse an exact date or YYYY-MM-DD ISO string, rejecting datetime or non-ISO formats."""
    if isinstance(value, datetime):
        raise BondEngineError(
            ErrorCode.INVALID_INPUT,
            "datetime objects are not allowed where a calendar date is required.",
            fix_hint="Pass a datetime.date or an ISO YYYY-MM-DD string.",
        )
    if isinstance(value, date):
        return value
    if isinstance(value, str):
        text = value.strip()
        if len(text) != 10:
            raise BondEngineError(
                ErrorCode.INVALID_INPUT,
                f"Invalid ISO date string {value!r}; expected YYYY-MM-DD.",
                fix_hint="Provide holiday dates in YYYY-MM-DD format.",
            )
        try:
            return date.fromisoformat(text)
        except ValueError as exc:
            raise BondEngineError(
                ErrorCode.INVALID_INPUT,
                f"Invalid calendar date {value!r}: {exc}",
                fix_hint="Provide a valid calendar date in YYYY-MM-DD format.",
            ) from exc
    raise BondEngineError(
        ErrorCode.INVALID_INPUT,
        f"Expected date or YYYY-MM-DD string, got {type(value).__name__}.",
        fix_hint="Pass a datetime.date or YYYY-MM-DD string.",
    )


@dataclass(frozen=True)
class HolidayCalendar:
    """Immutable deterministic business-day calendar.

    Weekend days follow Python's ``date.weekday()`` numbering (Monday=0 .. Sunday=6),
    defaulting to Saturday (5) and Sunday (6).
    """

    name: str = "WEEKEND_ONLY"
    holidays: frozenset[date] = field(default_factory=frozenset)
    weekend_days: frozenset[int] = field(default_factory=lambda: frozenset({5, 6}))

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name.strip():
            raise BondEngineError(
                ErrorCode.INVALID_INPUT,
                "Calendar name must be a non-empty string.",
                fix_hint="Provide a non-empty calendar identifier such as 'IN-MUM' or 'WEEKEND_ONLY'.",
            )
        for day in self.weekend_days:
            if isinstance(day, bool) or not isinstance(day, int) or day < 0 or day > 6:
                raise BondEngineError(
                    ErrorCode.INVALID_INPUT,
                    f"Invalid weekday index {day!r} in weekend_days.",
                    fix_hint="Use integers 0 (Monday) through 6 (Sunday).",
                )
        if len(self.weekend_days) >= 7:
            raise BondEngineError(
                ErrorCode.INVALID_INPUT,
                "weekend_days cannot include all 7 days of the week.",
                fix_hint="Leave at least one business weekday available.",
            )
        for h in self.holidays:
            if isinstance(h, datetime) or not isinstance(h, date):
                raise BondEngineError(
                    ErrorCode.INVALID_INPUT,
                    f"Holiday entry {h!r} must be a datetime.date.",
                    fix_hint="Use HolidayCalendar.from_dates(...) for ISO date strings.",
                )

    @classmethod
    def from_dates(
        cls,
        dates: Iterable[date | str],
        name: str = "CUSTOM",
        weekend_days: Iterable[int] = (5, 6),
    ) -> HolidayCalendar:
        """Construct a HolidayCalendar from an iterable of dates or YYYY-MM-DD strings."""
        parsed_dates = frozenset(_coerce_strict_date(item) for item in dates)
        return cls(
            name=name.strip() if isinstance(name, str) else name,
            holidays=parsed_dates,
            weekend_days=frozenset(weekend_days),
        )

    def is_weekend(self, d: date) -> bool:
        """Return True if ``d`` falls on a configured weekend day."""
        return d.weekday() in self.weekend_days

    def is_holiday(self, d: date) -> bool:
        """Return True if ``d`` is listed in the holiday set."""
        return d in self.holidays

    def is_business_day(self, d: date) -> bool:
        """Return True iff ``d`` is neither a weekend nor a configured holiday."""
        return not self.is_weekend(d) and not self.is_holiday(d)

    def _step_until_business_day(self, start: date, step_days: int) -> date:
        cur = start
        for _ in range(_MAX_ADJUSTMENT_DAYS):
            if self.is_business_day(cur):
                return cur
            cur = cur + timedelta(days=step_days)
        raise BondEngineError(
            ErrorCode.INVALID_INPUT,
            f"No business day found within {_MAX_ADJUSTMENT_DAYS} days of {start.isoformat()}.",
            fix_hint="Check that holiday calendar does not block every consecutive date.",
        )

    def adjust(self, d: date, convention: BusinessDayConvention) -> date:
        """Adjust ``d`` according to the specified business-day convention."""
        if isinstance(d, datetime) or not isinstance(d, date):
            raise BondEngineError(
                ErrorCode.INVALID_INPUT,
                f"Expected datetime.date, got {type(d).__name__}.",
                fix_hint="Pass a valid datetime.date.",
            )
        if convention == BusinessDayConvention.UNADJUSTED:
            return d
        if d.weekday() not in self.weekend_days and d not in self.holidays:
            return d
        if convention == BusinessDayConvention.FOLLOWING:
            return self._step_until_business_day(d, 1)
        if convention == BusinessDayConvention.PRECEDING:
            return self._step_until_business_day(d, -1)
        if convention == BusinessDayConvention.MODIFIED_FOLLOWING:
            adjusted = self._step_until_business_day(d, 1)
            if adjusted.month != d.month:
                return self._step_until_business_day(d, -1)
            return adjusted
        raise BondEngineError(
            ErrorCode.INVALID_BUSINESS_DAY_CONVENTION,
            f"Unsupported business-day convention: {convention!r}.",
        )

    def sorted_holiday_iso(self) -> tuple[str, ...]:
        """Return holidays sorted in ascending ISO order for deterministic serialization."""
        return tuple(d.isoformat() for d in sorted(self.holidays))
