"""Unit tests for typed errors and holiday calendar / business-day conventions."""

from datetime import date

import pytest

from bondengine.domain.calendar import (
    BusinessDayConvention,
    HolidayCalendar,
    parse_business_day_convention,
)
from bondengine.domain.errors import BondEngineError, ErrorCode


@pytest.mark.unit
def test_error_serialization_is_deterministic() -> None:
    err = BondEngineError(
        ErrorCode.INVALID_DATE_ORDER,
        "maturity precedes issue",
        fix_hint="Swap dates.",
        details={"b": 2, "a": 1},
    )
    payload = err.to_dict()
    assert payload["code"] == "INVALID_DATE_ORDER"
    assert payload["message"] == "maturity precedes issue"
    assert payload["fix_hint"] == "Swap dates."
    assert list(payload["details"].keys()) == ["a", "b"]


@pytest.mark.unit
def test_calendar_business_day_adjustments() -> None:
    # 2026-01-31 is Saturday; 2026-02-01 is Sunday; 2026-02-02 is Monday.
    # Month-end flip test for Modified Following: Saturday Jan 31 -> Friday Jan 30.
    cal = HolidayCalendar.from_dates(["2026-01-26"], name="IN-MUM")

    assert cal.is_holiday(date(2026, 1, 26))
    assert cal.is_weekend(date(2026, 1, 31))
    assert not cal.is_business_day(date(2026, 1, 26))
    assert cal.is_business_day(date(2026, 1, 30))

    sat_jan_31 = date(2026, 1, 31)
    assert cal.adjust(sat_jan_31, BusinessDayConvention.UNADJUSTED) == sat_jan_31
    assert cal.adjust(sat_jan_31, BusinessDayConvention.FOLLOWING) == date(2026, 2, 2)
    assert cal.adjust(sat_jan_31, BusinessDayConvention.PRECEDING) == date(2026, 1, 30)
    assert cal.adjust(sat_jan_31, BusinessDayConvention.MODIFIED_FOLLOWING) == date(2026, 1, 30)

    # Holiday on Monday Jan 26 following weekend Jan 24-25 -> Tuesday Jan 27 for Following/ModFoll
    sat_jan_24 = date(2026, 1, 24)
    assert cal.adjust(sat_jan_24, BusinessDayConvention.FOLLOWING) == date(2026, 1, 27)
    assert cal.adjust(sat_jan_24, BusinessDayConvention.MODIFIED_FOLLOWING) == date(2026, 1, 27)
    assert cal.adjust(sat_jan_24, BusinessDayConvention.PRECEDING) == date(2026, 1, 23)


@pytest.mark.unit
def test_calendar_rejects_invalid_inputs() -> None:
    with pytest.raises(BondEngineError) as exc_info:
        parse_business_day_convention("Next Tuesday")
    assert exc_info.value.code == ErrorCode.INVALID_BUSINESS_DAY_CONVENTION

    with pytest.raises(BondEngineError) as exc_info2:
        HolidayCalendar.from_dates(["2026-02-30"])
    assert exc_info2.value.code == ErrorCode.INVALID_INPUT

    with pytest.raises(BondEngineError) as exc_info3:
        HolidayCalendar(weekend_days=frozenset({0, 1, 2, 3, 4, 5, 6}))
    assert exc_info3.value.code == ErrorCode.INVALID_INPUT
