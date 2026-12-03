"""Invariant and property tests for analytical risk, bump parity, and price-yield elasticity."""

from datetime import date, timedelta

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from bondengine.domain.daycount import DayCountConvention
from bondengine.domain.termsheet import AmortizationStep, BondTermSheet, Frequency
from bondengine.elasticity.price_yield import compute_price_yield_elasticity
from bondengine.pricing.pricer import Compounding
from bondengine.risk.analytics import compute_risk_metrics
from bondengine.risk.bump import verify_risk_with_bump


@pytest.mark.invariant
@pytest.mark.property
@given(
    span_years=st.integers(min_value=1, max_value=25),
    offset_days=st.integers(min_value=0, max_value=250),
    coupon_rate=st.floats(min_value=0.0, max_value=0.18, allow_nan=False, allow_infinity=False),
    y=st.floats(min_value=-0.02, max_value=0.35, allow_nan=False, allow_infinity=False),
    freq=st.sampled_from(list(Frequency)),
    comp=st.sampled_from(list(Compounding)),
    face=st.sampled_from([100.0, 1000.0]),
)
@settings(max_examples=60)
def test_invariant_7_analytic_vs_bump_and_convexity_sign(
    span_years: int,
    offset_days: int,
    coupon_rate: float,
    y: float,
    freq: Frequency,
    comp: Compounding,
    face: float,
) -> None:
    issue = date(2025, 2, 1)
    maturity = date(2025 + span_years, 2, 1)
    settlement = min(issue + timedelta(days=offset_days), maturity - timedelta(days=1))
    ts = BondTermSheet(
        identifier="RISK-INV",
        face_value=face,
        coupon_rate=coupon_rate,
        frequency=freq,
        day_count=DayCountConvention.ACT_365F,
        issue_date=issue,
        maturity_date=maturity,
    )
    cmp = verify_risk_with_bump(ts, settlement, y, compounding=comp, bump_bp=1.0)
    assert cmp.passed, (
        f"Bump mismatch: mod_dur_diff={cmp.mod_dur_abs_diff}, "
        f"cvx_diff={cmp.convexity_abs_diff}, dv01_diff={cmp.dv01_abs_diff}"
    )
    assert cmp.analytic.macaulay_duration > 0.0
    assert cmp.analytic.convexity > 0.0
    assert cmp.analytic.dv01_per_100_face > 0.0


@pytest.mark.invariant
def test_bump_parity_on_stubs_and_amortizing() -> None:
    ts = BondTermSheet(
        identifier="AMORT-STUB-RISK",
        face_value=1000.0,
        coupon_rate=0.08,
        frequency=Frequency.SEMI_ANNUAL,
        day_count=DayCountConvention.ACT_ACT_ICMA,
        issue_date=date(2025, 11, 1),
        first_coupon_date=date(2026, 6, 30),
        last_regular_date=date(2028, 12, 31),
        maturity_date=date(2029, 3, 15),
        amortization_schedule=(
            AmortizationStep(payment_date=date(2027, 6, 30), principal_amount=250.0),
            AmortizationStep(payment_date=date(2028, 6, 30), principal_amount=250.0),
            AmortizationStep(payment_date=date(2029, 3, 15), principal_amount=500.0),
        ),
    )
    cmp = verify_risk_with_bump(ts, date(2026, 1, 15), 0.085)
    assert cmp.passed
    assert cmp.analytic.convexity > 0.0


@pytest.mark.invariant
def test_price_yield_elasticity_and_approximation_error_growth() -> None:
    ts = BondTermSheet(
        identifier="ELAST-PY",
        face_value=100.0,
        coupon_rate=0.0825,
        frequency=Frequency.SEMI_ANNUAL,
        day_count=DayCountConvention.ACT_365F,
        issue_date=date(2024, 1, 15),
        maturity_date=date(2034, 1, 15),
    )
    settlement = date(2026, 12, 3)
    y = 0.0861
    risk = compute_risk_metrics(ts, settlement, y)
    res = compute_price_yield_elasticity(
        ts,
        settlement,
        y,
        shock_bps=(0.0, 25.0, 100.0, 200.0, 300.0, -25.0, -100.0, -200.0, -300.0),
    )
    assert res.elasticity == pytest.approx(-risk.modified_duration * y, abs=1e-14)
    assert res.elasticity < 0.0

    pts = {p.shock_bp: p for p in res.shock_curve}
    assert pts[0.0].duration_only_error == pytest.approx(0.0, abs=1e-14)
    assert pts[0.0].duration_convexity_error == pytest.approx(0.0, abs=1e-14)

    # Error strictly grows with positive shock magnitude, and dur+cvx beats dur-only
    for s_small, s_large in ((25.0, 100.0), (100.0, 200.0), (200.0, 300.0)):
        assert pts[s_small].duration_only_error < pts[s_large].duration_only_error
        assert pts[s_small].duration_convexity_error < pts[s_large].duration_convexity_error

    for s in (25.0, 100.0, 200.0, 300.0, -25.0, -100.0, -200.0, -300.0):
        assert pts[s].duration_convexity_error < pts[s].duration_only_error
