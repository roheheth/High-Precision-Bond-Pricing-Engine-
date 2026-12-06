"""Hypothesis property tests verifying scalar-vs-batch parity (<1e-12) across complex bonds."""

from __future__ import annotations

from datetime import date, timedelta

from hypothesis import given, settings
from hypothesis import strategies as st
import pytest

from bondengine.batch.engine import BatchBondRequest, run_batch
from bondengine.domain.calendar import BusinessDayConvention, HolidayCalendar
from bondengine.domain.daycount import DayCountConvention
from bondengine.domain.termsheet import AmortizationStep, BondTermSheet, Frequency, StepUpCoupon
from bondengine.pricing.pricer import Compounding, price_from_yield
from bondengine.risk.analytics import compute_risk_metrics


@pytest.mark.property
@settings(max_examples=40, deadline=None)
@given(
    dc=st.sampled_from(list(DayCountConvention)),
    freq=st.sampled_from([Frequency.ANNUAL, Frequency.SEMI_ANNUAL, Frequency.QUARTERLY]),
    comp=st.sampled_from(list(Compounding)),
    redemption_pct=st.sampled_from([100.0, 105.0, 95.0]),
    discount_on_pay=st.booleans(),
    yield_basis=st.sampled_from(["period_count", "day_count"]),
    eom=st.booleans(),
    y=st.floats(min_value=-0.02, max_value=0.25, allow_nan=False, allow_infinity=False),
    settle_offset=st.integers(min_value=1, max_value=700),
)
def test_scalar_vs_batch_parity_stub_amort_stepup(
    dc: DayCountConvention,
    freq: Frequency,
    comp: Compounding,
    redemption_pct: float,
    discount_on_pay: bool,
    yield_basis: str,
    eom: bool,
    y: float,
    settle_offset: int,
) -> None:
    issue = date(2025, 1, 15)
    first_cpn = date(2025, 9, 30)
    last_reg = date(2028, 9, 30)
    maturity = date(2029, 1, 15)
    settle = issue + timedelta(days=settle_offset)
    total_red = 100.0 * (redemption_pct / 100.0)

    ts = BondTermSheet(
        identifier="PROP-COMPLEX",
        face_value=100.0,
        coupon_rate=0.075,
        frequency=freq,
        day_count=dc,
        issue_date=issue,
        first_coupon_date=first_cpn,
        last_regular_date=last_reg,
        maturity_date=maturity,
        business_day_convention=BusinessDayConvention.FOLLOWING,
        holiday_calendar=HolidayCalendar.from_dates([date(2027, 9, 30), date(2028, 3, 31)]),
        end_of_month=eom,
        redemption_percent=redemption_pct,
        step_up_schedule=(StepUpCoupon(effective_date=date(2026, 9, 30), coupon_rate=0.095),),
        amortization_schedule=(
            AmortizationStep(payment_date=date(2027, 9, 30), principal_amount=round(total_red * 0.4, 8)),
            AmortizationStep(payment_date=maturity, principal_amount=round(total_red - round(total_red * 0.4, 8), 8)),
        ),
    )

    p_s = price_from_yield(
        ts,
        settle,
        y,
        compounding=comp,
        discount_on_payment_date=discount_on_pay,
        yield_time_basis=yield_basis,  # type: ignore[arg-type]
    )
    r_s = compute_risk_metrics(
        ts,
        settle,
        y,
        compounding=comp,
        discount_on_payment_date=discount_on_pay,
        yield_time_basis=yield_basis,  # type: ignore[arg-type]
    )
    b = run_batch(
        [
            BatchBondRequest(
                row_index=0,
                term_sheet=ts,
                settlement_date=settle,
                yield_value=y,
                compounding=comp,
                discount_on_payment_date=discount_on_pay,
                yield_time_basis=yield_basis,
            )
        ]
    )
    assert b.succeeded == 1
    row = b.results[0]
    assert row.clean_price == pytest.approx(p_s.clean_price, abs=1e-12)
    assert row.accrued_interest == pytest.approx(p_s.accrued_interest, abs=1e-12)
    assert row.dirty_price == pytest.approx(p_s.dirty_price, abs=1e-12)
    assert row.modified_duration == pytest.approx(r_s.modified_duration, abs=1e-12)
    assert row.convexity == pytest.approx(r_s.convexity, abs=1e-12)
    assert row.dv01_per_100_face == pytest.approx(r_s.dv01_per_100_face, abs=1e-12)
