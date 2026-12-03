"""Unit and adversarial edge-case tests for pricing, yield solver, curves, and rounding."""

from datetime import date

import pytest

from bondengine.domain.daycount import DayCountConvention
from bondengine.domain.errors import BondEngineError, ErrorCode
from bondengine.domain.termsheet import BondTermSheet, Frequency
from bondengine.oracle.decimal_pricer import decimal_price_from_yield
from bondengine.pricing.curve import CurveInterpolation, ZeroCurve
from bondengine.pricing.pricer import (
    Compounding,
    RoundingMode,
    price_from_curve,
    price_from_yield,
    round_price,
)
from bondengine.pricing.yield_solver import yield_from_price


def _bond(**overrides) -> BondTermSheet:
    kwargs = dict(
        identifier="ADV-BOND",
        face_value=100.0,
        coupon_rate=0.08,
        frequency=Frequency.SEMI_ANNUAL,
        day_count=DayCountConvention.ACT_365F,
        issue_date=date(2026, 1, 15),
        maturity_date=date(2031, 1, 15),
    )
    kwargs.update(overrides)
    return BondTermSheet(**kwargs)


@pytest.mark.unit
def test_adversarial_settlement_boundaries() -> None:
    ts = _bond()

    with pytest.raises(BondEngineError) as e_before:
        price_from_yield(ts, date(2026, 1, 14), 0.08)
    assert e_before.value.code == ErrorCode.SETTLEMENT_BEFORE_ISSUE

    with pytest.raises(BondEngineError) as e_after:
        price_from_yield(ts, date(2031, 1, 16), 0.08)
    assert e_after.value.code == ErrorCode.SETTLEMENT_AFTER_MATURITY

    # Settlement on maturity -> matured (0 future flows, 0 prices, NO_YIELD_SOLUTION on solver)
    matured = price_from_yield(ts, date(2031, 1, 15), 0.08)
    assert matured.dirty_price == 0.0
    assert matured.clean_price == 0.0
    assert matured.accrued_interest == 0.0
    assert matured.audit_trail == ()

    with pytest.raises(BondEngineError) as e_mat:
        yield_from_price(ts, date(2031, 1, 15), 100.0)
    assert e_mat.value.code == ErrorCode.NO_YIELD_SOLUTION


@pytest.mark.unit
def test_adversarial_negative_near_zero_and_100pct_yields_and_100yr_bond() -> None:
    ts_100y = _bond(
        issue_date=date(2026, 1, 15),
        maturity_date=date(2126, 1, 15),
        coupon_rate=0.06,
        day_count=DayCountConvention.ACT_ACT_ICMA,
    )
    settlement = date(2026, 4, 10)
    for y in (-0.03, -1e-9, 0.0, 1e-9, 0.99, 1.0):
        res = price_from_yield(ts_100y, settlement, y)
        oracle = decimal_price_from_yield(ts_100y, settlement, y)
        assert abs(res.dirty_price - float(oracle.dirty_price)) < 1e-9
        solved = yield_from_price(ts_100y, settlement, res.clean_price, is_clean=True)
        assert abs(solved.yield_value - y) < 1e-10


@pytest.mark.unit
def test_adversarial_stub_pricing_and_impossible_yield_target() -> None:
    ts_stub = _bond(
        issue_date=date(2025, 11, 1),
        first_coupon_date=date(2026, 6, 30),
        last_regular_date=date(2029, 12, 31),
        maturity_date=date(2030, 3, 15),
        day_count=DayCountConvention.ACT_ACT_ICMA,
    )
    # Settle inside long first stub and inside short last stub
    for settle in (date(2025, 12, 15), date(2030, 1, 20)):
        res = price_from_yield(ts_stub, settle, 0.075)
        oracle = decimal_price_from_yield(ts_stub, settle, 0.075)
        assert abs(res.dirty_price - float(oracle.dirty_price)) < 1e-9
        solved = yield_from_price(ts_stub, settle, res.dirty_price, is_clean=False)
        assert abs(solved.yield_value - 0.075) < 1e-10

    with pytest.raises(BondEngineError) as e_imp:
        yield_from_price(ts_stub, date(2026, 2, 1), -5.0, is_clean=False)
    assert e_imp.value.code == ErrorCode.NO_YIELD_SOLUTION

    with pytest.raises(BondEngineError) as e_nan:
        yield_from_price(ts_stub, date(2026, 2, 1), float("nan"))
    assert e_nan.value.code == ErrorCode.INVALID_PRICE


@pytest.mark.unit
def test_curve_loading_interpolation_and_hash_determinism(tmp_path) -> None:
    csv_file = tmp_path / "curve.csv"
    csv_file.write_text("tenor,rate\n0.25,0.060\n1.0,0.065\n5.0,0.072\n", encoding="utf-8")

    c_lin = ZeroCurve.from_csv(csv_file, as_of_date="2026-12-03", name="INR-TEST")
    c_lin2 = ZeroCurve.from_csv(csv_file, as_of_date=date(2026, 12, 3), name="INR-TEST")
    assert c_lin.content_hash == c_lin2.content_hash

    c_log = c_lin.with_interpolation(CurveInterpolation.LOG_LINEAR_DF)
    assert c_log.content_hash != c_lin.content_hash
    assert c_log.discount_factor(0.0) == 1.0
    assert c_log.discount_factor(1.0) == pytest.approx(c_lin.discount_factor(1.0), abs=1e-15)

    # JSON round trip
    c_json = ZeroCurve.from_json(
        {
            "name": "INR-TEST",
            "as_of_date": "2026-12-03",
            "interpolation": "linear_zero",
            "points": [{"tenor": 0.25, "rate": 0.060}, {"tenor": 1.0, "rate": 0.065}, {"tenor": 5.0, "rate": 0.072}],
        }
    )
    assert c_json.content_hash == c_lin.content_hash

    # Unsorted tenors rejected
    with pytest.raises(BondEngineError) as e_curve:
        ZeroCurve.from_points([(2.0, 0.07), (1.0, 0.06)], as_of_date="2026-12-03")
    assert e_curve.value.code == ErrorCode.INVALID_CURVE

    # Price from curve echoes curve content hash
    ts = _bond()
    res = price_from_curve(ts, date(2026, 12, 3), c_lin)
    assert res.curve_hash == c_lin.content_hash


@pytest.mark.unit
def test_quoted_price_rounding_modes() -> None:
    assert round_price(98.73425, 4, RoundingMode.HALF_UP) == 98.7343
    assert round_price(98.73425, 4, RoundingMode.HALF_EVEN) == 98.7342


@pytest.mark.unit
def test_brent_fallback_and_amortizing_stepup_oracle_parity() -> None:
    from bondengine.domain.termsheet import AmortizationStep, StepUpCoupon

    # Force Brent fallback with extreme initial guess near domain edge on a 100-year bond
    ts_100y = _bond(
        issue_date=date(2026, 1, 15),
        maturity_date=date(2126, 1, 15),
        coupon_rate=0.05,
        day_count=DayCountConvention.ACT_ACT_ICMA,
    )
    settlement = date(2026, 4, 10)
    target = price_from_yield(ts_100y, settlement, 0.12)
    solved = yield_from_price(
        ts_100y,
        settlement,
        target.clean_price,
        is_clean=True,
        initial_guess=-1.999999,
    )
    assert solved.method == "brent"
    assert abs(solved.yield_value - 0.12) < 1e-11

    # Step-up + amortizing bond Decimal oracle parity
    ts_complex = _bond(
        face_value=1000.0,
        coupon_rate=0.06,
        issue_date=date(2026, 1, 15),
        maturity_date=date(2029, 1, 15),
        step_up_schedule=(StepUpCoupon(effective_date=date(2027, 7, 15), coupon_rate=0.085),),
        amortization_schedule=(
            AmortizationStep(payment_date=date(2027, 1, 15), principal_amount=250.0),
            AmortizationStep(payment_date=date(2028, 1, 15), principal_amount=250.0),
            AmortizationStep(payment_date=date(2029, 1, 15), principal_amount=500.0),
        ),
    )
    p_flt = price_from_yield(ts_complex, date(2026, 9, 1), 0.078)
    p_dec = decimal_price_from_yield(ts_complex, date(2026, 9, 1), 0.078)
    assert abs(p_flt.dirty_price - float(p_dec.dirty_price)) < 1e-9
    assert abs(p_flt.clean_price - float(p_dec.clean_price)) < 1e-9

