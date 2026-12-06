"""Invariant and Hypothesis property tests for pricing, yield solver, curve parity, and Decimal oracle."""

import math
from datetime import date, timedelta

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from bondengine.domain.calendar import BusinessDayConvention, HolidayCalendar
from bondengine.domain.daycount import DayCountConvention
from bondengine.domain.schedule import generate_schedule
from bondengine.domain.termsheet import BondTermSheet, Frequency
from bondengine.oracle.decimal_pricer import decimal_price_from_curve, decimal_price_from_yield
from bondengine.pricing.cashflows import build_cash_flows
from bondengine.pricing.curve import CurveInterpolation, ZeroCurve
from bondengine.pricing.pricer import Compounding, price_from_curve, price_from_yield
from bondengine.pricing.yield_solver import yield_from_price, z_spread


def _sample_bond(
    day_count: DayCountConvention = DayCountConvention.ACT_365F,
    frequency: Frequency = Frequency.SEMI_ANNUAL,
    coupon_rate: float = 0.0825,
    face_value: float = 100.0,
    issue_date: date = date(2024, 1, 15),
    maturity_date: date = date(2030, 1, 15),
    first_coupon_date: date | None = None,
    last_regular_date: date | None = None,
) -> BondTermSheet:
    return BondTermSheet(
        identifier="INV-BOND",
        face_value=face_value,
        coupon_rate=coupon_rate,
        frequency=frequency,
        day_count=day_count,
        issue_date=issue_date,
        maturity_date=maturity_date,
        first_coupon_date=first_coupon_date,
        last_regular_date=last_regular_date,
        business_day_convention=BusinessDayConvention.MODIFIED_FOLLOWING,
        holiday_calendar=HolidayCalendar(),
    )


@pytest.mark.invariant
@pytest.mark.property
@given(
    span_years=st.integers(min_value=1, max_value=30),
    offset_days=st.integers(min_value=0, max_value=300),
    coupon_rate=st.floats(min_value=0.0, max_value=0.20, allow_nan=False, allow_infinity=False),
    y=st.floats(min_value=-0.05, max_value=0.40, allow_nan=False, allow_infinity=False),
    freq=st.sampled_from(list(Frequency)),
    dc=st.sampled_from(list(DayCountConvention)),
    comp=st.sampled_from(list(Compounding)),
)
@settings(max_examples=80, deadline=None)
def test_invariant_1_round_trip_and_9_decimal_oracle_parity(
    span_years: int,
    offset_days: int,
    coupon_rate: float,
    y: float,
    freq: Frequency,
    dc: DayCountConvention,
    comp: Compounding,
) -> None:
    issue = date(2024, 3, 15)
    maturity = date(2024 + span_years, 3, 15)
    settlement = min(issue + timedelta(days=offset_days), maturity - timedelta(days=1))
    ts = _sample_bond(
        day_count=dc,
        frequency=freq,
        coupon_rate=coupon_rate,
        issue_date=issue,
        maturity_date=maturity,
    )
    res = price_from_yield(ts, settlement, y, compounding=comp)
    oracle = decimal_price_from_yield(ts, settlement, y, compounding=comp)

    # Invariant 9: float64 matches Decimal oracle within 1e-9 on price
    assert abs(res.dirty_price - float(oracle.dirty_price)) < 1e-9
    assert abs(res.clean_price - float(oracle.clean_price)) < 1e-9
    assert abs(res.accrued_interest - float(oracle.accrued_interest)) < 1e-9

    # Invariant 1: yield(price(y)) == y within 1e-10
    solved = yield_from_price(ts, settlement, res.clean_price, is_clean=True, compounding=comp)
    assert abs(solved.yield_value - y) < 1e-10


@pytest.mark.invariant
@pytest.mark.property
@given(
    y1=st.floats(min_value=-0.05, max_value=0.25, allow_nan=False, allow_infinity=False),
    delta=st.floats(min_value=1e-5, max_value=0.25, allow_nan=False, allow_infinity=False),
    coupon_rate=st.floats(min_value=0.01, max_value=0.15, allow_nan=False, allow_infinity=False),
)
@settings(max_examples=60)
def test_invariant_2_price_strictly_decreases_as_yield_rises(
    y1: float,
    delta: float,
    coupon_rate: float,
) -> None:
    ts = _sample_bond(coupon_rate=coupon_rate)
    settlement = date(2026, 5, 20)
    p1 = price_from_yield(ts, settlement, y1)
    p2 = price_from_yield(ts, settlement, y1 + delta)
    assert p1.dirty_price > p2.dirty_price
    assert p1.clean_price > p2.clean_price


@pytest.mark.invariant
@pytest.mark.parametrize(
    "dc",
    [
        DayCountConvention.THIRTY_360_US,
        DayCountConvention.THIRTY_E_360,
        DayCountConvention.ACT_ACT_ICMA,
    ],
)
@pytest.mark.parametrize("freq", [Frequency.ANNUAL, Frequency.SEMI_ANNUAL, Frequency.QUARTERLY, Frequency.MONTHLY])
def test_invariant_3_par_bond_on_coupon_date(dc: DayCountConvention, freq: Frequency) -> None:
    coupon = 0.075
    ts = _sample_bond(
        day_count=dc,
        frequency=freq,
        coupon_rate=coupon,
        face_value=100.0,
        issue_date=date(2026, 1, 15),
        maturity_date=date(2031, 1, 15),
    )
    sched = generate_schedule(ts)
    for period in sched.periods:
        res = price_from_yield(ts, period.accrual_start, coupon, compounding=Compounding.PERIODIC, schedule=sched)
        assert res.accrued_interest == 0.0
        assert res.clean_price == pytest.approx(100.0, abs=1e-12)
        assert res.dirty_price == pytest.approx(100.0, abs=1e-12)


@pytest.mark.invariant
def test_invariant_4_dirty_equals_clean_plus_accrued_bounds() -> None:
    ts = _sample_bond(day_count=DayCountConvention.ACT_365F, frequency=Frequency.SEMI_ANNUAL, coupon_rate=0.08)
    sched = generate_schedule(ts)
    for period in sched.periods:
        coupon_amt = period.notional_start * period.coupon_rate * period.day_count_fraction
        # On coupon date
        r0 = price_from_yield(ts, period.accrual_start, 0.09, schedule=sched)
        assert r0.accrued_interest == 0.0
        assert r0.dirty_price == pytest.approx(r0.clean_price + r0.accrued_interest, abs=1e-13)

        # Day after coupon date
        d_after = period.accrual_start + timedelta(days=1)
        if d_after < period.accrual_end:
            r1 = price_from_yield(ts, d_after, 0.09, schedule=sched)
            assert 0.0 < r1.accrued_interest < coupon_amt
            assert r1.dirty_price == pytest.approx(r1.clean_price + r1.accrued_interest, abs=1e-13)

        # Day before next coupon date
        d_before = period.accrual_end - timedelta(days=1)
        if d_before > period.accrual_start:
            r2 = price_from_yield(ts, d_before, 0.09, schedule=sched)
            assert 0.0 <= r2.accrued_interest < coupon_amt
            assert r2.dirty_price == pytest.approx(r2.clean_price + r2.accrued_interest, abs=1e-13)


@pytest.mark.invariant
def test_invariant_5_zero_coupon_price_equals_face_times_df() -> None:
    ts = _sample_bond(
        day_count=DayCountConvention.ACT_365F,
        frequency=Frequency.SEMI_ANNUAL,
        coupon_rate=0.0,
        face_value=1000.0,
        issue_date=date(2025, 1, 1),
        maturity_date=date(2030, 1, 1),
    )
    settlement = date(2026, 7, 1)
    y = 0.065
    for comp in Compounding:
        res = price_from_yield(ts, settlement, y, compounding=comp)
        assert res.accrued_interest == 0.0
        assert res.clean_price == pytest.approx(res.dirty_price, abs=1e-14)
        assert len(res.audit_trail) == 1
        df = res.audit_trail[0].discount_factor
        assert res.dirty_price == pytest.approx(1000.0 * df, abs=1e-12)


@pytest.mark.invariant
def test_invariant_6_zero_yield_undiscounted_cash_flow_sum() -> None:
    ts = _sample_bond(
        day_count=DayCountConvention.ACT_365F,
        frequency=Frequency.QUARTERLY,
        coupon_rate=0.09,
        face_value=500.0,
        issue_date=date(2025, 1, 15),
        first_coupon_date=date(2025, 3, 15),
        maturity_date=date(2027, 3, 15),
    )
    settlement = date(2025, 2, 10)
    cf = build_cash_flows(ts, settlement)
    expected_sum = sum(item.total_amount for item in cf.items)
    for comp in Compounding:
        res = price_from_yield(ts, settlement, 0.0, compounding=comp)
        assert res.dirty_price == pytest.approx(expected_sum, abs=1e-12)


@pytest.mark.invariant
def test_invariant_12_flat_curve_equals_yield_pricing_and_zspread() -> None:
    ts = _sample_bond(
        day_count=DayCountConvention.ACT_365F,
        frequency=Frequency.SEMI_ANNUAL,
        coupon_rate=0.0825,
        issue_date=date(2025, 1, 15),
        maturity_date=date(2032, 1, 15),
    )
    settlement = date(2026, 12, 3)
    y_periodic = 0.0861
    # Convert semiannual periodic yield to equivalent continuous zero rate
    y_cont = 2.0 * math.log(1.0 + y_periodic / 2.0)

    for interp in CurveInterpolation:
        flat_curve = ZeroCurve.from_points(
            [(0.5, y_cont), (2.0, y_cont), (10.0, y_cont)],
            as_of_date=settlement,
            name="FLAT",
            interpolation=interp,
        )
        p_yield = price_from_yield(ts, settlement, y_periodic, compounding=Compounding.PERIODIC)
        p_curve = price_from_curve(ts, settlement, flat_curve)
        oracle_curve = decimal_price_from_curve(ts, settlement, flat_curve)

        assert p_curve.dirty_price == pytest.approx(p_yield.dirty_price, abs=1e-12)
        assert p_curve.clean_price == pytest.approx(p_yield.clean_price, abs=1e-12)
        assert abs(p_curve.dirty_price - float(oracle_curve.dirty_price)) < 1e-9

    # Z-spread round trip over non-flat curve
    sloped = ZeroCurve.from_points(
        [(0.5, 0.06), (2.0, 0.068), (5.0, 0.074), (10.0, 0.078)],
        as_of_date=settlement,
        name="SLOPED",
        interpolation=CurveInterpolation.LOG_LINEAR_DF,
    )
    true_z = 0.0125  # 125 bps
    p_with_z = price_from_curve(ts, settlement, sloped, spread=true_z)
    solved_z = z_spread(ts, settlement, p_with_z.clean_price, sloped, is_clean=True)
    assert solved_z.z_spread == pytest.approx(true_z, abs=1e-10)
