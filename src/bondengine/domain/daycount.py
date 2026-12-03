"""Pure day-count fraction library with explicit standard citations and formulas."""

from __future__ import annotations

import calendar as std_calendar
from dataclasses import dataclass
from datetime import date, datetime
from enum import Enum
from typing import Sequence

from bondengine.domain.errors import BondEngineError, ErrorCode

_VALID_ICMA_FREQUENCIES = frozenset({1, 2, 4, 12})


class DayCountConvention(str, Enum):
    """Supported fixed-income day-count conventions."""

    ACT_365F = "ACT/365F"
    ACT_360 = "ACT/360"
    THIRTY_360_US = "30/360 US"
    THIRTY_E_360 = "30E/360"
    ACT_ACT_ISDA = "ACT/ACT ISDA"
    ACT_ACT_ICMA = "ACT/ACT ICMA"


_DAYCOUNT_ALIASES: dict[str, DayCountConvention] = {
    "ACT/365F": DayCountConvention.ACT_365F,
    "ACT/365 FIXED": DayCountConvention.ACT_365F,
    "ACTUAL/365F": DayCountConvention.ACT_365F,
    "ACTUAL/365 FIXED": DayCountConvention.ACT_365F,
    "ACT/360": DayCountConvention.ACT_360,
    "ACTUAL/360": DayCountConvention.ACT_360,
    "30/360 US": DayCountConvention.THIRTY_360_US,
    "30/360": DayCountConvention.THIRTY_360_US,
    "30/360 BOND BASIS": DayCountConvention.THIRTY_360_US,
    "30E/360": DayCountConvention.THIRTY_E_360,
    "30E/360 EUROBOND": DayCountConvention.THIRTY_E_360,
    "EUROBOND BASIS": DayCountConvention.THIRTY_E_360,
    "ACT/ACT ISDA": DayCountConvention.ACT_ACT_ISDA,
    "ACTUAL/ACTUAL ISDA": DayCountConvention.ACT_ACT_ISDA,
    "ACT/ACT ICMA": DayCountConvention.ACT_ACT_ICMA,
    "ACTUAL/ACTUAL ICMA": DayCountConvention.ACT_ACT_ICMA,
}


@dataclass(frozen=True)
class ICMAReferenceSubperiod:
    """Single notional sub-period used for ACT/ACT ICMA over regular or long-stub spans."""

    sub_start: date
    sub_end: date
    ref_start: date
    ref_end: date


def parse_day_count(value: str | DayCountConvention) -> DayCountConvention:
    """Parse a day-count convention string or enum, rejecting unsupported values."""
    if isinstance(value, DayCountConvention):
        return value
    if not isinstance(value, str):
        raise BondEngineError(
            ErrorCode.UNSUPPORTED_DAYCOUNT,
            f"Day-count convention must be a string, got {type(value).__name__}.",
            fix_hint="Use one of: ACT/365F, ACT/360, 30/360 US, 30E/360, ACT/ACT ISDA, ACT/ACT ICMA.",
        )
    key = " ".join(value.strip().upper().split())
    if key in _DAYCOUNT_ALIASES:
        return _DAYCOUNT_ALIASES[key]
    raise BondEngineError(
        ErrorCode.UNSUPPORTED_DAYCOUNT,
        f"Unsupported day-count convention: {value!r}.",
        fix_hint="Use one of: ACT/365F, ACT/360, 30/360 US, 30E/360, ACT/ACT ISDA, ACT/ACT ICMA.",
    )


def _validate_date_pair(start: date, end: date, label: str = "period") -> None:
    if isinstance(start, datetime) or not isinstance(start, date):
        raise BondEngineError(
            ErrorCode.INVALID_INPUT,
            f"{label} start must be a datetime.date, got {type(start).__name__}.",
            fix_hint="Pass datetime.date instances (not datetime or strings).",
        )
    if isinstance(end, datetime) or not isinstance(end, date):
        raise BondEngineError(
            ErrorCode.INVALID_INPUT,
            f"{label} end must be a datetime.date, got {type(end).__name__}.",
            fix_hint="Pass datetime.date instances (not datetime or strings).",
        )
    if end < start:
        raise BondEngineError(
            ErrorCode.INVALID_DATE_ORDER,
            f"Invalid {label} date order: end {end.isoformat()} precedes start {start.isoformat()}.",
            fix_hint="Ensure start date <= end date.",
            details={"start": start.isoformat(), "end": end.isoformat()},
        )


def _thirty_360_formula(y1: int, m1: int, d1: int, y2: int, m2: int, d2: int) -> float:
    return float(360 * (y2 - y1) + 30 * (m2 - m1) + (d2 - d1)) / 360.0


def year_fraction_act_365f(start: date, end: date) -> float:
    """Actual/365 Fixed (ISDA 2006 Section 4.16(d)).

    Formula:
        dcf = (end - start).days / 365.0
    """
    _validate_date_pair(start, end)
    return float((end - start).days) / 365.0


def year_fraction_act_360(start: date, end: date) -> float:
    """Actual/360 (ISDA 2006 Section 4.16(e)).

    Formula:
        dcf = (end - start).days / 360.0
    """
    _validate_date_pair(start, end)
    return float((end - start).days) / 360.0


def year_fraction_30_360_us(start: date, end: date) -> float:
    """30/360 Bond Basis per ISDA 2006 Section 4.16(f).

    Convention note:
        Implements ISDA 2006 Section 4.16(f) ("30/360" / "Bond Basis"):
        1. If D1 is 31, change D1 to 30.
        2. If D2 is 31 and D1 (after step 1) is 30, change D2 to 30.
        3. dcf = [360*(Y2 - Y1) + 30*(M2 - M1) + (D2 - D1)] / 360.

        Explicitly does NOT apply the SIA/NASD "30U/360" February end-of-month
        adjustment (which adjusts Feb 28/29 to 30); if a desk requires US
        Municipal/SIA Feb-EOM behavior, that is a distinct variant from ISDA 4.16(f).
    """
    _validate_date_pair(start, end)
    d1, m1, y1 = start.day, start.month, start.year
    d2, m2, y2 = end.day, end.month, end.year
    if d1 == 31:
        d1 = 30
    if d2 == 31 and d1 == 30:
        d2 = 30
    return _thirty_360_formula(y1, m1, d1, y2, m2, d2)


def year_fraction_30e_360(start: date, end: date) -> float:
    """30E/360 Eurobond Basis per ISDA 2006 Section 4.16(g).

    Formula:
        1. If D1 is 31, change D1 to 30.
        2. If D2 is 31, change D2 to 30.
        3. dcf = [360*(Y2 - Y1) + 30*(M2 - M1) + (D2 - D1)] / 360.
    """
    _validate_date_pair(start, end)
    d1, m1, y1 = start.day, start.month, start.year
    d2, m2, y2 = end.day, end.month, end.year
    if d1 == 31:
        d1 = 30
    if d2 == 31:
        d2 = 30
    return _thirty_360_formula(y1, m1, d1, y2, m2, d2)


def year_fraction_act_act_isda(start: date, end: date) -> float:
    """Actual/Actual (ISDA) per ISDA 2006 Section 4.16(b).

    Formula:
        Split [start, end) at January 1 of each calendar year y:
            dcf = sum_{y = start.year}^{end.year} (days_in_year_y / basis_y)
        where basis_y = 366 if isleap(y) else 365, and days_in_year_y counts
        calendar days in [max(start, Jan 1 y), min(end, Jan 1 (y+1))).
    """
    _validate_date_pair(start, end)
    if start == end:
        return 0.0
    total = 0.0
    for yr in range(start.year, end.year + 1):
        seg_start = start if yr == start.year else date(yr, 1, 1)
        seg_end = end if yr == end.year else date(yr + 1, 1, 1)
        if seg_end > seg_start:
            basis = 366.0 if std_calendar.isleap(yr) else 365.0
            total += float((seg_end - seg_start).days) / basis
    return total


def year_fraction_act_act_icma(
    start: date,
    end: date,
    ref_start: date | None,
    ref_end: date | None,
    frequency: int | None,
) -> float:
    """Actual/Actual (ICMA) per ICMA Rule 251 and ISDA 2006 Section 4.16(c).

    Formula (for a single regular or short-stub notional reference period):
        dcf = (end - start).days / (frequency * (ref_end - ref_start).days)

    Requires ``ref_start < ref_end``, ``ref_start <= start <= end <= ref_end``,
    and ``frequency`` in {1, 2, 4, 12}. For long stubs spanning multiple notional
    periods, split into notional sub-periods via ``icma_year_fraction_subperiods``.
    """
    _validate_date_pair(start, end)
    if ref_start is None or ref_end is None or frequency is None:
        raise BondEngineError(
            ErrorCode.MISSING_REFERENCE_PERIOD,
            "ACT/ACT ICMA requires ref_start, ref_end, and frequency.",
            fix_hint="Supply notional coupon reference period (ref_start, ref_end) and coupon frequency.",
        )
    if isinstance(frequency, bool) or frequency not in _VALID_ICMA_FREQUENCIES:
        raise BondEngineError(
            ErrorCode.INVALID_FREQUENCY,
            f"ACT/ACT ICMA frequency must be one of {sorted(_VALID_ICMA_FREQUENCIES)}, got {frequency!r}.",
            fix_hint="Use frequency 1 (annual), 2 (semi), 4 (quarterly), or 12 (monthly).",
        )
    _validate_date_pair(ref_start, ref_end, label="reference period")
    if ref_start == ref_end:
        raise BondEngineError(
            ErrorCode.INVALID_REFERENCE_PERIOD,
            "ACT/ACT ICMA reference period must have ref_end > ref_start.",
            fix_hint="Provide a non-degenerate notional coupon reference period.",
        )
    if start < ref_start or end > ref_end:
        raise BondEngineError(
            ErrorCode.INVALID_REFERENCE_PERIOD,
            (
                f"Calculation span [{start.isoformat()}, {end.isoformat()}] extends outside "
                f"single ICMA reference period [{ref_start.isoformat()}, {ref_end.isoformat()}]."
            ),
            fix_hint="Split long stub periods into notional ICMA sub-periods via icma_year_fraction_subperiods.",
        )
    if start == end:
        return 0.0
    ref_days = (ref_end - ref_start).days
    return float((end - start).days) / float(frequency * ref_days)


def icma_year_fraction_subperiods(
    subperiods: Sequence[ICMAReferenceSubperiod],
    frequency: int,
) -> float:
    """Sum ACT/ACT ICMA day-count fractions across one or more notional sub-periods.

    Used by schedule and pricing layers for regular periods, short stubs (1 sub-period),
    and long stubs (2+ sub-periods split per ICMA Rule 251).
    """
    if isinstance(frequency, bool) or frequency not in _VALID_ICMA_FREQUENCIES:
        raise BondEngineError(
            ErrorCode.INVALID_FREQUENCY,
            f"ACT/ACT ICMA frequency must be one of {sorted(_VALID_ICMA_FREQUENCIES)}, got {frequency!r}.",
        )
    total = 0.0
    for sub in subperiods:
        total += year_fraction_act_act_icma(
            sub.sub_start,
            sub.sub_end,
            ref_start=sub.ref_start,
            ref_end=sub.ref_end,
            frequency=frequency,
        )
    return total


def year_fraction(
    start: date,
    end: date,
    convention: DayCountConvention,
    ref_start: date | None = None,
    ref_end: date | None = None,
    frequency: int | None = None,
) -> float:
    """Pure dispatcher returning the year fraction in [start, end) under ``convention``."""
    conv = parse_day_count(convention)
    if conv == DayCountConvention.ACT_365F:
        return year_fraction_act_365f(start, end)
    if conv == DayCountConvention.ACT_360:
        return year_fraction_act_360(start, end)
    if conv == DayCountConvention.THIRTY_360_US:
        return year_fraction_30_360_us(start, end)
    if conv == DayCountConvention.THIRTY_E_360:
        return year_fraction_30e_360(start, end)
    if conv == DayCountConvention.ACT_ACT_ISDA:
        return year_fraction_act_act_isda(start, end)
    if conv == DayCountConvention.ACT_ACT_ICMA:
        return year_fraction_act_act_icma(
            start,
            end,
            ref_start=ref_start,
            ref_end=ref_end,
            frequency=frequency,
        )
    raise BondEngineError(
        ErrorCode.UNSUPPORTED_DAYCOUNT,
        f"Unsupported day-count convention: {convention!r}.",
    )
