"""Golden vector tests for all six day-count conventions (ISDA 2006 / ICMA Rule 251)."""

from datetime import date

import pytest

from bondengine.domain.daycount import (
    DayCountConvention,
    ICMAReferenceSubperiod,
    icma_year_fraction_subperiods,
    parse_day_count,
    year_fraction,
)
from bondengine.domain.errors import BondEngineError, ErrorCode


@pytest.mark.golden
def test_act_365f_and_act_360_golden_vectors() -> None:
    # Non-leap full year (365 days) and leap full year (366 days)
    assert year_fraction(date(2023, 1, 1), date(2024, 1, 1), DayCountConvention.ACT_365F) == pytest.approx(
        1.0, abs=1e-15
    )
    assert year_fraction(date(2024, 1, 1), date(2025, 1, 1), DayCountConvention.ACT_365F) == pytest.approx(
        366.0 / 365.0, abs=1e-15
    )
    assert year_fraction(date(2024, 1, 1), date(2024, 7, 1), DayCountConvention.ACT_360) == pytest.approx(
        182.0 / 360.0, abs=1e-15
    )


@pytest.mark.golden
def test_thirty_360_us_isda_4_16_f_golden_vectors() -> None:
    # ISDA 2006 Section 4.16(f) Bond Basis edge cases
    cases = [
        # (start, end, expected_numerator)
        (date(2026, 1, 1), date(2026, 7, 1), 180),
        (date(2026, 1, 31), date(2026, 3, 31), 60),   # d1=31->30, d2=31->30 (since d1==30)
        (date(2026, 1, 30), date(2026, 3, 31), 60),   # d1=30, d2=31->30
        (date(2026, 1, 29), date(2026, 3, 31), 62),   # d1=29, d2=31 stays 31!
        (date(2026, 2, 28), date(2026, 3, 31), 33),   # ISDA 4.16(f): no Feb EOM adjustment -> 30 + (31-28) = 33
        (date(2024, 2, 29), date(2024, 3, 31), 32),   # Leap Feb 29 -> Mar 31 = 30 + (31-29) = 32
        (date(2026, 4, 30), date(2026, 5, 31), 30),   # d1=30, d2=31->30
    ]
    for start, end, expected_num in cases:
        got = year_fraction(start, end, DayCountConvention.THIRTY_360_US)
        assert got == pytest.approx(expected_num / 360.0, abs=1e-15), f"Failed for {start} -> {end}"


@pytest.mark.golden
def test_thirty_e_360_eurobond_golden_vectors() -> None:
    # ISDA 2006 Section 4.16(g) Eurobond Basis
    cases = [
        (date(2026, 1, 31), date(2026, 3, 31), 60),
        (date(2026, 1, 29), date(2026, 3, 31), 61),   # d2=31 ALWAYS becomes 30 in 30E/360
        (date(2026, 2, 28), date(2026, 3, 31), 32),   # 30 + (30 - 28) = 32
        (date(2024, 2, 29), date(2024, 3, 31), 31),   # 30 + (30 - 29) = 31
    ]
    for start, end, expected_num in cases:
        got = year_fraction(start, end, DayCountConvention.THIRTY_E_360)
        assert got == pytest.approx(expected_num / 360.0, abs=1e-15), f"Failed for {start} -> {end}"


@pytest.mark.golden
def test_act_act_isda_golden_vectors() -> None:
    # Full non-leap year, full leap year, and cross-year split
    assert year_fraction(date(2023, 1, 1), date(2024, 1, 1), DayCountConvention.ACT_ACT_ISDA) == pytest.approx(
        1.0, abs=1e-15
    )
    assert year_fraction(date(2024, 1, 1), date(2025, 1, 1), DayCountConvention.ACT_ACT_ISDA) == pytest.approx(
        1.0, abs=1e-15
    )
    # 2023-11-01 to 2024-05-01: 61 days in 2023 (365-day year) + 121 days in 2024 (366-day leap year)
    expected = 61.0 / 365.0 + 121.0 / 366.0
    got = year_fraction(date(2023, 11, 1), date(2024, 5, 1), DayCountConvention.ACT_ACT_ISDA)
    assert got == pytest.approx(expected, abs=1e-15)

    # Multi-year spanning 2023..2025: 1.0 + 1.0 (2024 leap) + 31/365
    expected_multi = 1.0 + 1.0 + 31.0 / 365.0
    got_multi = year_fraction(date(2023, 1, 1), date(2025, 2, 1), DayCountConvention.ACT_ACT_ISDA)
    assert got_multi == pytest.approx(expected_multi, abs=1e-15)


@pytest.mark.golden
def test_act_act_icma_golden_vectors() -> None:
    # Regular semiannual period: always exactly 1 / freq = 0.5
    assert year_fraction(
        date(2024, 1, 1),
        date(2024, 7, 1),
        DayCountConvention.ACT_ACT_ICMA,
        ref_start=date(2024, 1, 1),
        ref_end=date(2024, 7, 1),
        frequency=2,
    ) == pytest.approx(0.5, abs=1e-15)

    # Short stub accrued within leap-year semiannual period (182 days in ref period)
    assert year_fraction(
        date(2024, 2, 1),
        date(2024, 7, 1),
        DayCountConvention.ACT_ACT_ICMA,
        ref_start=date(2024, 1, 1),
        ref_end=date(2024, 7, 1),
        frequency=2,
    ) == pytest.approx(151.0 / (2.0 * 182.0), abs=1e-15)

    # Long first stub split per ICMA Rule 251: [2023-11-01, 2024-07-01] with regular semi ending 2024-07-01
    subs = (
        ICMAReferenceSubperiod(
            sub_start=date(2023, 11, 1),
            sub_end=date(2024, 1, 1),
            ref_start=date(2023, 7, 1),
            ref_end=date(2024, 1, 1),
        ),
        ICMAReferenceSubperiod(
            sub_start=date(2024, 1, 1),
            sub_end=date(2024, 7, 1),
            ref_start=date(2024, 1, 1),
            ref_end=date(2024, 7, 1),
        ),
    )
    expected_long = 61.0 / (2.0 * 184.0) + 0.5
    assert icma_year_fraction_subperiods(subs, frequency=2) == pytest.approx(expected_long, abs=1e-15)


@pytest.mark.unit
def test_daycount_error_cases() -> None:
    with pytest.raises(BondEngineError) as e1:
        parse_day_count("ACT/366")
    assert e1.value.code == ErrorCode.UNSUPPORTED_DAYCOUNT

    with pytest.raises(BondEngineError) as e2:
        year_fraction(date(2026, 5, 1), date(2026, 4, 1), DayCountConvention.ACT_365F)
    assert e2.value.code == ErrorCode.INVALID_DATE_ORDER

    with pytest.raises(BondEngineError) as e3:
        year_fraction(date(2026, 1, 1), date(2026, 6, 1), DayCountConvention.ACT_ACT_ICMA)
    assert e3.value.code == ErrorCode.MISSING_REFERENCE_PERIOD

    with pytest.raises(BondEngineError) as e4:
        year_fraction(
            date(2025, 11, 1),
            date(2026, 7, 1),
            DayCountConvention.ACT_ACT_ICMA,
            ref_start=date(2026, 1, 1),
            ref_end=date(2026, 7, 1),
            frequency=2,
        )
    assert e4.value.code == ErrorCode.INVALID_REFERENCE_PERIOD
