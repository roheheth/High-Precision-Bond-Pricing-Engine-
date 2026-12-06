"""Regression tests for Task 9 fixes: amortization redemption, relative tol, pre_error, verifier, solver branches."""

from __future__ import annotations

from datetime import date
import json

import pytest
from fastapi.testclient import TestClient

from bondengine.api.app import app
from bondengine.api.verifier import run_invariant_suite
from bondengine.batch.engine import BatchBondRequest, run_batch
from bondengine.batch.io import load_batch_csv, load_batch_ndjson
from bondengine.domain.daycount import DayCountConvention
from bondengine.domain.errors import BondEngineError, ErrorCode
from bondengine.domain.schedule import generate_schedule
from bondengine.domain.termsheet import AmortizationStep, BondTermSheet, Frequency
from bondengine.oracle.decimal_pricer import decimal_price_from_yield
from bondengine.pricing.curve import ZeroCurve
from bondengine.pricing.pricer import Compounding, price_from_curve, price_from_yield
from bondengine.pricing.yield_solver import _brent_solve, _find_bracket, yield_from_price, z_spread


@pytest.mark.unit
@pytest.mark.parametrize("redemption_pct", [105.0, 95.0])
def test_9a_amortization_with_non_par_redemption_scalar_batch_oracle(redemption_pct: float) -> None:
    face = 100.0
    step_prin = (face * (redemption_pct / 100.0)) / 2.0
    ts = BondTermSheet(
        identifier=f"AMORT-{int(redemption_pct)}",
        face_value=face,
        coupon_rate=0.08,
        frequency=Frequency.ANNUAL,
        day_count=DayCountConvention.ACT_365F,
        issue_date=date(2025, 1, 15),
        maturity_date=date(2027, 1, 15),
        redemption_percent=redemption_pct,
        amortization_schedule=(
            AmortizationStep(payment_date=date(2026, 1, 15), principal_amount=step_prin),
            AmortizationStep(payment_date=date(2027, 1, 15), principal_amount=step_prin),
        ),
    )
    sched = generate_schedule(ts)
    assert sched.periods[0].notional_start == pytest.approx(100.0, abs=1e-12)
    # 50% of principal retired -> remaining notional must be exactly 50.0 (not 100 - step_prin)
    assert sched.periods[1].notional_start == pytest.approx(50.0, abs=1e-12)

    for settle in (date(2025, 7, 15), date(2026, 7, 15)):
        p_s = price_from_yield(ts, settle, 0.075)
        p_d = decimal_price_from_yield(ts, settle, 0.075)
        b = run_batch([BatchBondRequest(row_index=0, term_sheet=ts, settlement_date=settle, yield_value=0.075)])
        assert b.succeeded == 1
        assert abs(p_s.dirty_price - float(p_d.dirty_price)) < 1e-9
        assert abs(b.results[0].dirty_price - p_s.dirty_price) < 1e-12
        assert abs(b.results[0].clean_price - p_s.clean_price) < 1e-12


@pytest.mark.unit
@pytest.mark.parametrize("face_value", [1e3, 1e9, 1e12])
def test_9b_relative_yield_solver_tolerance_large_faces(face_value: float) -> None:
    ts = BondTermSheet(
        identifier=f"BIG-{int(face_value)}",
        face_value=face_value,
        coupon_rate=0.075,
        frequency=Frequency.SEMI_ANNUAL,
        day_count=DayCountConvention.ACT_365F,
        issue_date=date(2024, 1, 15),
        maturity_date=date(2034, 1, 15),
    )
    settle = date(2026, 12, 3)
    target_y = 0.0825
    priced = price_from_yield(ts, settle, target_y, compounding=Compounding.PERIODIC)

    solved = yield_from_price(ts, settle, priced.clean_price, is_clean=True)
    assert solved.yield_value == pytest.approx(target_y, abs=1e-11)

    b_res = run_batch(
        [
            BatchBondRequest(
                row_index=0,
                term_sheet=ts,
                settlement_date=settle,
                target_price=priced.clean_price,
                is_clean_price=True,
            )
        ]
    )
    assert b_res.succeeded == 1
    assert b_res.results[0].yield_value == pytest.approx(target_y, abs=1e-11)

    curve = ZeroCurve.from_points([(0.5, 0.07), (10.0, 0.08)], as_of_date=settle)
    c_price = price_from_curve(ts, settle, curve, spread=0.0125)
    zs = z_spread(ts, settle, c_price.clean_price, curve, is_clean=True)
    assert zs.z_spread == pytest.approx(0.0125, abs=1e-11)


@pytest.mark.unit
def test_9c_pre_error_preserves_csv_and_ndjson_parse_error(tmp_path) -> None:
    csv_file = tmp_path / "bad.csv"
    csv_file.write_text(
        "identifier,face_value,coupon_rate,frequency,day_count,issue_date,maturity_date,settlement_date,yield_value\n"
        "BAD-FLOAT,not_a_number,0.08,2,ACT/365F,2024-01-15,2030-01-15,2026-12-03,0.08\n"
        "GOOD-ROW,100,0.08,2,ACT/365F,2024-01-15,2030-01-15,2026-12-03,0.08\n",
        encoding="utf-8",
    )
    reqs = load_batch_csv(csv_file)
    res = run_batch(reqs)
    assert res.failed == 1 and res.succeeded == 1
    err = res.results[0].error
    assert err is not None
    assert "Invalid float value" in err["message"]
    assert "Field required" not in err["message"]

    nd_file = tmp_path / "bad.ndjson"
    nd_file.write_text("{not valid json\n", encoding="utf-8")
    nd_reqs = load_batch_ndjson(nd_file)
    nd_res = run_batch(nd_reqs)
    assert nd_res.failed == 1
    assert nd_res.results[0].error is not None
    assert "Malformed NDJSON line" in nd_res.results[0].error["message"]

    client = TestClient(app)
    r_api = client.post(
        "/batch",
        files={"file": ("bad.csv", csv_file.read_bytes(), "text/csv")},
    )
    assert r_api.status_code == 200
    body = r_api.json()
    assert "Invalid float value" in body["results"][0]["error"]["message"]


@pytest.mark.invariant
def test_9d_verifier_covers_stubs_amort_stepup_zero_and_par_conventions() -> None:
    report = run_invariant_suite(seed=101)
    assert report["overall_passed"] is True
    invs = {inv["id"]: inv for inv in report["invariants"]}
    assert "30/360 US, 30E/360, ACT/ACT ICMA" in invs[3]["name"]
    # 30 base probes + 4 extra complex archetypes (stub ICMA EOM, step-up holiday, amortizing, zero-coupon)
    assert invs[1]["cases_tested"] >= 34


@pytest.mark.unit
def test_9e_solver_brent_fallback_and_edge_branches() -> None:
    ts = BondTermSheet(
        identifier="BRENT-LONG",
        face_value=100.0,
        coupon_rate=0.09,
        frequency=Frequency.ANNUAL,
        day_count=DayCountConvention.ACT_365F,
        issue_date=date(2020, 1, 15),
        maturity_date=date(2070, 1, 15),
    )
    settle = date(2026, 12, 3)

    # Extreme negative yield (continuous compounding -> OverflowError during left bracket/Newton triggers binary shrink + Brent)
    target_y = -0.35
    p_ext = price_from_yield(ts, settle, target_y, compounding=Compounding.CONTINUOUS)
    solved = yield_from_price(
        ts,
        settle,
        p_ext.dirty_price,
        is_clean=False,
        compounding=Compounding.CONTINUOUS,
        initial_guess=0.50,
    )
    assert solved.yield_value == pytest.approx(target_y, abs=1e-9)

    # Very high yield (far right bracket expansion -> Brent)
    p_hi_y = price_from_yield(ts, settle, 2.5, compounding=Compounding.PERIODIC)
    solved_hi = yield_from_price(
        ts,
        settle,
        p_hi_y.dirty_price,
        is_clean=False,
        compounding=Compounding.PERIODIC,
        initial_guess=-0.9,
    )
    assert solved_hi.yield_value == pytest.approx(2.5, abs=1e-9)

    # Z-spread Brent fallback from huge spread
    curve = ZeroCurve.from_points([(1.0, 0.06), (50.0, 0.07)], as_of_date=settle)
    p_z = price_from_curve(ts, settle, curve, spread=0.60)
    zs = z_spread(ts, settle, p_z.dirty_price, curve, is_clean=False)
    assert zs.z_spread == pytest.approx(0.60, abs=1e-9)

    # Error branches
    with pytest.raises(BondEngineError) as e_mat:
        yield_from_price(ts, ts.maturity_date, 100.0)
    assert e_mat.value.code == ErrorCode.NO_YIELD_SOLUTION

    with pytest.raises(BondEngineError) as e_nan:
        yield_from_price(ts, settle, float("nan"))
    assert e_nan.value.code == ErrorCode.INVALID_PRICE

    with pytest.raises(BondEngineError) as e_z_neg:
        z_spread(ts, settle, -5.0, curve, is_clean=False)
    assert e_z_neg.value.code == ErrorCode.NO_YIELD_SOLUTION

    with pytest.raises(BondEngineError) as e_z_nan:
        z_spread(ts, settle, float("nan"), curve)
    assert e_z_nan.value.code == ErrorCode.INVALID_PRICE

    with pytest.raises(BondEngineError) as e_z_mat:
        z_spread(ts, ts.maturity_date, 100.0, curve, allow_curve_date_mismatch=True)
    assert e_z_mat.value.code == ErrorCode.NO_YIELD_SOLUTION

    # Unbracketable price on short PERIODIC bond (P(1e4) > 1.0) -> NO_YIELD_SOLUTION
    ts_short = BondTermSheet(
        identifier="SHORT-1D",
        face_value=100.0,
        coupon_rate=0.05,
        frequency=Frequency.ANNUAL,
        day_count=DayCountConvention.ACT_365F,
        issue_date=date(2026, 1, 15),
        maturity_date=date(2026, 12, 4),
    )
    with pytest.raises(BondEngineError) as e_unbr:
        yield_from_price(ts_short, settle, 1.0, is_clean=False, compounding=Compounding.PERIODIC)
    assert e_unbr.value.code == ErrorCode.NO_YIELD_SOLUTION

    # Long bond (100y) continuous negative yield -> Newton/bracket OverflowError -> binary-shrink + Brent
    ts_100y = BondTermSheet(
        identifier="BRENT-100Y",
        face_value=100.0,
        coupon_rate=0.05,
        frequency=Frequency.ANNUAL,
        day_count=DayCountConvention.ACT_365F,
        issue_date=date(2025, 1, 15),
        maturity_date=date(2125, 1, 15),
    )
    p_cont_neg = price_from_yield(ts_100y, date(2026, 12, 3), -4.0, compounding=Compounding.CONTINUOUS)
    sol_100y = yield_from_price(
        ts_100y,
        date(2026, 12, 3),
        p_cont_neg.dirty_price,
        is_clean=False,
        compounding=Compounding.CONTINUOUS,
        initial_guess=0.05,
    )
    assert sol_100y.yield_value == pytest.approx(-4.0, abs=1e-7)

    # Z-spread negative spread forcing z_next < -5.0 break -> Brent fallback
    p_z_neg = price_from_curve(ts, settle, curve, spread=-0.5)
    zs_neg = z_spread(ts, settle, p_z_neg.dirty_price, curve, is_clean=False)
    assert zs_neg.method == "brent"
    assert zs_neg.z_spread == pytest.approx(-0.5, abs=1e-9)

    # Unbracketable Z-spread (price larger than sum of undiscounted flows at z=-20? Impossible if f(-20) finite -> use direct constant fn)
    assert _find_bracket(lambda x: 1.0, 0.0, -1.0) is None
    assert _find_bracket(lambda x: (1e300 if x < 0.0 else x - 1.0), 0.5, -10.0) is not None

    # Direct Brent exact endpoints, iteration cap, Annual compounding, and _find_bracket overflow-shrink
    p_ann = price_from_yield(ts, settle, 0.075, compounding=Compounding.ANNUAL)
    sol_ann = yield_from_price(ts, settle, p_ann.dirty_price, is_clean=False, compounding=Compounding.ANNUAL)
    assert sol_ann.yield_value == pytest.approx(0.075, abs=1e-11)

    assert _brent_solve(lambda x: x - 2.0, 2.0, 5.0, 0.0, 3.0) == (2.0, 0, 0.0)
    assert _brent_solve(lambda x: x - 5.0, 2.0, 5.0, -3.0, 0.0) == (5.0, 0, 0.0)
    _, it_cap, _ = _brent_solve(
        lambda x: (x - 1.234567) ** 5 - 0.01,
        0.0,
        5.0,
        (0.0 - 1.234567) ** 5 - 0.01,
        (5.0 - 1.234567) ** 5 - 0.01,
        tol=1e-15,
        max_iter=1,
    )
    assert it_cap == 1
    assert _find_bracket(lambda x: x * 0.0, 0.0, -1.0) == (0.0, 0.0, 0.0, 0.0)

    def _overflow_left(x: float) -> float:
        if x < -0.10:
            raise OverflowError("too large")
        return 1.0 if x < -0.075 else -1.0

    br_ov_l = _find_bracket(_overflow_left, y_init=0.0, domain_min=-2.0)
    assert br_ov_l is not None and br_ov_l[2] >= 0.0

    def _overflow_right(x: float) -> float:
        if x > 0.2:
            raise OverflowError("too negative")
        return 1.0

    assert _find_bracket(_overflow_right, y_init=0.05, domain_min=-1.0) is None
