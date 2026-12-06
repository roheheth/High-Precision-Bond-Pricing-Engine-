"""Tests for curve as_of_date validation and date-based act365f curve time basis (Task 4)."""

from __future__ import annotations

from datetime import date

import pytest
from fastapi.testclient import TestClient

from bondengine.api.app import app
from bondengine.api.verifier import run_invariant_suite
from bondengine.batch.engine import BatchBondRequest, run_batch
from bondengine.domain.errors import BondEngineError, ErrorCode
from bondengine.domain.termsheet import parse_term_sheet
from bondengine.oracle.decimal_pricer import decimal_price_from_curve
from bondengine.pricing.curve import ZeroCurve
from bondengine.pricing.pricer import price_from_curve
from bondengine.pricing.yield_solver import z_spread


def _sample_bond_with_holiday() -> tuple:
    # 2027-06-15 falls on Tuesday; set 2027-06-15 as a holiday so Following moves pay_date to 2027-06-16
    ts = parse_term_sheet(
        {
            "identifier": "TEST-CRV-4",
            "face_value": 100.0,
            "coupon_rate": 0.08,
            "frequency": 2,
            "day_count": "30/360 US",
            "issue_date": "2026-06-15",
            "maturity_date": "2028-06-15",
            "business_day_convention": "Following",
            "holiday_calendar": {"holidays": ["2027-06-15"]},
        }
    )
    settle = date(2026, 12, 3)
    curve = ZeroCurve.from_points(
        [(0.5, 0.065), (1.0, 0.070), (2.0, 0.075), (5.0, 0.080)],
        as_of_date="2026-12-03",
        name="CURVE-2026",
    )
    return ts, settle, curve


def test_curve_as_of_date_mismatch_raises_and_override_works() -> None:
    ts, settle, _ = _sample_bond_with_holiday()
    stale_curve = ZeroCurve.from_points(
        [(0.5, 0.065), (2.0, 0.075)],
        as_of_date="2020-01-01",
        name="STALE-CURVE",
    )

    with pytest.raises(BondEngineError) as exc_info:
        price_from_curve(ts, settle, stale_curve)
    assert exc_info.value.code == ErrorCode.INVALID_CURVE
    assert exc_info.value.fix_hint is not None

    with pytest.raises(BondEngineError) as z_exc:
        z_spread(ts, settle, 100.0, stale_curve)
    assert z_exc.value.code == ErrorCode.INVALID_CURVE

    # Override succeeds on scalar and z_spread
    res = price_from_curve(ts, settle, stale_curve, allow_curve_date_mismatch=True)
    assert res.time_basis == "period_count"
    zs = z_spread(ts, settle, res.clean_price, stale_curve, allow_curve_date_mismatch=True)
    assert abs(zs.z_spread) < 1e-12

    # Batch isolates mismatch into per-row error unless allow_curve_date_mismatch=True
    req = BatchBondRequest(row_index=0, term_sheet=ts, settlement_date=settle)
    b_err = run_batch([req], curve=stale_curve)
    assert b_err.failed == 1
    assert b_err.results[0].status == "error"
    assert b_err.results[0].error is not None
    assert b_err.results[0].error["code"] == ErrorCode.INVALID_CURVE.value

    b_ok = run_batch([req], curve=stale_curve, allow_curve_date_mismatch=True)
    assert b_ok.succeeded == 1
    assert abs(b_ok.results[0].clean_price - res.clean_price) < 1e-12


def test_curve_time_basis_act365f_parity_and_audit_trail() -> None:
    ts, settle, curve = _sample_bond_with_holiday()

    p_per = price_from_curve(ts, settle, curve, time_basis="period_count")
    p_act = price_from_curve(ts, settle, curve, time_basis="act365f")

    assert p_per.time_basis == "period_count"
    assert p_act.time_basis == "act365f"
    assert all(row.time_basis == "period_count" for row in p_per.audit_trail)
    assert all(row.time_basis == "act365f" for row in p_act.audit_trail)

    # Under 30/360 US + holiday Following shift, act365f payment-date times differ predictably from period_count
    assert abs(p_act.clean_price - p_per.clean_price) > 1e-4

    # Check exact (payment_date - curve.as_of_date) / 365.0 on holiday-adjusted coupon 2027-06-15 -> 2027-06-16
    shifted_rows = [r for r in p_act.audit_trail if r.accrual_end == date(2027, 6, 15)]
    assert len(shifted_rows) == 1
    assert shifted_rows[0].payment_date == date(2027, 6, 16)
    expected_t = (date(2027, 6, 16) - curve.as_of_date).days / 365.0
    assert abs(shifted_rows[0].time_in_years - expected_t) < 1e-14

    # Oracle & batch parity under act365f (< 1e-12)
    oracle = decimal_price_from_curve(ts, settle, curve, time_basis="act365f")
    assert abs(p_act.clean_price - float(oracle.clean_price)) < 1e-12
    assert abs(p_act.dirty_price - float(oracle.dirty_price)) < 1e-12

    batch = run_batch(
        [BatchBondRequest(row_index=0, term_sheet=ts, settlement_date=settle)],
        curve=curve,
        time_basis="act365f",
    )
    assert batch.succeeded == 1
    assert batch.results[0].time_basis == "act365f"
    assert abs(batch.results[0].clean_price - p_act.clean_price) < 1e-12

    # z_spread round-trip under act365f
    target_clean = p_act.clean_price - 0.75
    zs = z_spread(ts, settle, target_clean, curve, is_clean=True, time_basis="act365f")
    repriced = price_from_curve(ts, settle, curve, spread=zs.z_spread, time_basis="act365f")
    assert abs(repriced.clean_price - target_clean) < 1e-10


def test_api_curve_validation_and_time_basis() -> None:
    ts, settle, _ = _sample_bond_with_holiday()
    client = TestClient(app)
    ts_payload = {
        "identifier": ts.identifier,
        "face_value": 100.0,
        "coupon_rate": 0.08,
        "frequency": 2,
        "day_count": "30/360 US",
        "issue_date": "2026-06-15",
        "maturity_date": "2028-06-15",
        "business_day_convention": "Following",
        "holiday_calendar": {"holidays": ["2027-06-15"]},
    }
    stale_curve = {
        "name": "STALE",
        "as_of_date": "2020-01-01",
        "points": [{"tenor": 0.5, "rate": 0.065}, {"tenor": 2.0, "rate": 0.075}],
    }
    resp_err = client.post(
        "/price",
        json={"term_sheet": ts_payload, "settlement_date": settle.isoformat(), "curve": stale_curve},
    )
    assert resp_err.status_code in (400, 422)
    assert resp_err.json()["error"]["code"] == ErrorCode.INVALID_CURVE.value

    resp_ok = client.post(
        "/price",
        json={
            "term_sheet": ts_payload,
            "settlement_date": settle.isoformat(),
            "curve": stale_curve,
            "allow_curve_date_mismatch": True,
            "time_basis": "act365f",
        },
    )
    assert resp_ok.status_code == 200
    body = resp_ok.json()
    assert body["time_basis"] == "act365f"
    assert all(row["time_basis"] == "act365f" for row in body["audit_trail"])


def test_flat_curve_invariant_passes_under_period_count() -> None:
    report = run_invariant_suite(seed=101)
    assert report["overall_passed"] is True
