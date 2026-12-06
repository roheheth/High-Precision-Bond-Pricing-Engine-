"""Hypothesis property-based tests for day-count and schedule invariants."""

from datetime import date, timedelta

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from bondengine.domain.calendar import BusinessDayConvention, HolidayCalendar
from bondengine.domain.daycount import DayCountConvention, year_fraction
from bondengine.domain.schedule import generate_schedule
from bondengine.domain.termsheet import AmortizationStep, BondTermSheet, Frequency

_VALID_DATES = st.dates(min_value=date(1990, 1, 1), max_value=date(2100, 12, 31))
_FREQUENCIES = st.sampled_from(list(Frequency))
_DAY_COUNTS = st.sampled_from(list(DayCountConvention))
_BDCS = st.sampled_from(list(BusinessDayConvention))


@pytest.mark.property
@given(d1=_VALID_DATES, d2=_VALID_DATES, d3=_VALID_DATES)
@settings(max_examples=150)
def test_daycount_non_negative_zero_and_isda_additivity(d1: date, d2: date, d3: date) -> None:
    a, b, c = sorted((d1, d2, d3))
    for conv in (
        DayCountConvention.ACT_365F,
        DayCountConvention.ACT_360,
        DayCountConvention.THIRTY_360_US,
        DayCountConvention.THIRTY_E_360,
        DayCountConvention.ACT_ACT_ISDA,
    ):
        assert year_fraction(a, a, conv) == 0.0
        yf_ab = year_fraction(a, b, conv)
        yf_ac = year_fraction(a, c, conv)
        assert yf_ab >= 0.0
        assert yf_ac >= 0.0
        if conv in (
            DayCountConvention.ACT_365F,
            DayCountConvention.ACT_360,
            DayCountConvention.ACT_ACT_ISDA,
        ):
            yf_bc = year_fraction(b, c, conv)
            assert yf_ab <= yf_ac + 1e-15
            assert abs((yf_ab + yf_bc) - yf_ac) < 1e-13


@pytest.mark.property
@given(
    issue=st.dates(min_value=date(2000, 1, 1), max_value=date(2040, 12, 31)),
    span_days=st.integers(min_value=1, max_value=36500),
    freq=_FREQUENCIES,
    dc=_DAY_COUNTS,
    bdc=_BDCS,
    eom=st.booleans(),
    coupon_rate=st.sampled_from([0.0, 0.045, 0.0825]),
    face=st.floats(min_value=10.0, max_value=1e7, allow_nan=False, allow_infinity=False),
)
@settings(max_examples=120, deadline=None)
def test_schedule_dates_strictly_increasing_and_tiling(
    issue: date,
    span_days: int,
    freq: Frequency,
    dc: DayCountConvention,
    bdc: BusinessDayConvention,
    eom: bool,
    coupon_rate: float,
    face: float,
) -> None:
    maturity = issue + timedelta(days=span_days)
    ts = BondTermSheet(
        identifier="PROP-BOND",
        face_value=face,
        coupon_rate=coupon_rate,
        frequency=freq,
        day_count=dc,
        issue_date=issue,
        maturity_date=maturity,
        business_day_convention=bdc,
        holiday_calendar=HolidayCalendar(),
        end_of_month=eom,
    )
    sched = generate_schedule(ts)

    # 1. Unadjusted boundary dates strictly increasing, starting at issue and ending at maturity
    assert sched.unadjusted_dates[0] == issue
    assert sched.unadjusted_dates[-1] == maturity
    for i in range(len(sched.unadjusted_dates) - 1):
        assert sched.unadjusted_dates[i] < sched.unadjusted_dates[i + 1]

    # 2. Accrual periods tile [issue_date, maturity_date] with zero gaps and zero overlaps
    assert sched.periods[0].accrual_start == issue
    assert sched.periods[-1].accrual_end == maturity
    for i, period in enumerate(sched.periods):
        assert period.accrual_start < period.accrual_end
        assert period.day_count_fraction > 0.0
        if i > 0:
            assert sched.periods[i - 1].accrual_end == period.accrual_start

    # 3. Invariant 8: sum of principal payments equals face
    total_principal = sum(p.principal_payment for p in sched.periods)
    assert total_principal == pytest.approx(face, rel=1e-12, abs=1e-9)


@pytest.mark.property
@given(
    issue=st.dates(min_value=date(2020, 1, 1), max_value=date(2030, 12, 31)),
    n_periods=st.integers(min_value=2, max_value=12),
    freq=st.sampled_from([Frequency.ANNUAL, Frequency.SEMI_ANNUAL, Frequency.QUARTERLY]),
)
@settings(max_examples=80)
def test_amortizing_schedule_principal_sum_invariant(
    issue: date,
    n_periods: int,
    freq: Frequency,
) -> None:
    # Build an amortizing bond with exact step dates aligned to months
    months = 12 // freq.value
    total_months = (issue.year * 12 + (issue.month - 1)) + n_periods * months
    mat_y, mat_m0 = divmod(total_months, 12)
    import calendar

    mat_d = min(issue.day, calendar.monthrange(mat_y, mat_m0 + 1)[1])
    maturity = date(mat_y, mat_m0 + 1, mat_d)

    base = BondTermSheet(
        identifier="AMORT-PROBE",
        face_value=1000.0,
        coupon_rate=0.08,
        frequency=freq,
        day_count=DayCountConvention.ACT_365F,
        issue_date=issue,
        maturity_date=maturity,
    )
    base_sched = generate_schedule(base)
    k = len(base_sched.periods)
    step_amt = 1000.0 / k
    steps = tuple(
        AmortizationStep(
            payment_date=p.accrual_end,
            principal_amount=(1000.0 - step_amt * (k - 1)) if idx == k - 1 else step_amt,
        )
        for idx, p in enumerate(base_sched.periods)
    )
    amort_ts = BondTermSheet(
        identifier="AMORT-BOND",
        face_value=1000.0,
        coupon_rate=0.08,
        frequency=freq,
        day_count=DayCountConvention.ACT_365F,
        issue_date=issue,
        maturity_date=maturity,
        amortization_schedule=steps,
    )
    sched = generate_schedule(amort_ts)
    assert sum(p.principal_payment for p in sched.periods) == pytest.approx(1000.0, abs=1e-9)
    for i in range(len(sched.periods) - 1):
        assert sched.periods[i].notional_start - sched.periods[i].principal_payment == pytest.approx(
            sched.periods[i + 1].notional_start, abs=1e-9
        )
