"""Unit and parity tests for yield_time_basis ('period_count' vs 'day_count') (Task 6)."""

from __future__ import annotations

from datetime import date

import pytest
from fastapi.testclient import TestClient

from bondengine.api.app import app
from bondengine.batch.engine import BatchBondRequest, run_batch
from bondengine.domain.daycount import DayCountConvention
from bondengine.domain.errors import BondEngineError, ErrorCode
from bondengine.domain.termsheet import BondTermSheet, Frequency
from bondengine.oracle.decimal_pricer import decimal_price_from_yield
from bondengine.pricing.cashflows import build_cash_flows
from bondengine.pricing.pricer import Compounding, price_from_yield
from bondengine.pricing.yield_solver import yield_from_price
from bondengine.risk.analytics import compute_risk_metrics
from bondengine.risk.bump import verify_risk_with_bump


@pytest.mark.unit
def test_yield_time_basis_day_count_scalar_batch_oracle_parity() -> None:
    ts = BondTermSheet(
        identifier="YTB-360",
        face_value=1000.0,
        coupon_rate=0.075,
        frequency=Frequency.ANNUAL,
        day_count=DayCountConvention.ACT_360,
        issue_date=date(2025, 1, 15),
        maturity_date=date(2030, 1, 15),
    )
    settle = date(2026, 12, 3)
    y = 0.082

    p_per = price_from_yield(ts, settle, y, compounding=Compounding.PERIODIC)
    p_per_explicit = price_from_yield(
        ts, settle, y, compounding=Compounding.PERIODIC, yield_time_basis="period_count"
    )
    assert p_per.clean_price == p_per_explicit.clean_price

    p_dc = price_from_yield(
        ts, settle, y, compounding=Compounding.PERIODIC, yield_time_basis="day_count"
    )
    # Under ACT/360 annual, year_fraction(settle, accrual_end) is ~365/360x period_count -> ~1.0/100 diff (~10 on 1000 face)
    assert abs(p_dc.clean_price - p_per.clean_price) > 0.5
    assert p_dc.accrued_interest == p_per.accrued_interest

    # Oracle parity < 1e-12
    oracle = decimal_price_from_yield(
        ts, settle, y, compounding=Compounding.PERIODIC, yield_time_basis="day_count"
    )
    assert abs(p_dc.clean_price - float(oracle.clean_price)) < 1e-11
    assert abs(p_dc.dirty_price - float(oracle.dirty_price)) < 1e-11

    # Batch parity < 1e-12
    b_res = run_batch(
        [
            BatchBondRequest(
                row_index=0,
                term_sheet=ts,
                settlement_date=settle,
                yield_value=y,
                compounding=Compounding.PERIODIC,
                yield_time_basis="day_count",
            )
        ]
    )
    assert b_res.succeeded == 1
    assert b_res.results[0].clean_price == pytest.approx(p_dc.clean_price, abs=1e-12)
    assert b_res.results[0].dirty_price == pytest.approx(p_dc.dirty_price, abs=1e-12)

    # Yield solver & bump risk parity under day_count
    solved = yield_from_price(
        ts, settle, p_dc.clean_price, is_clean=True, yield_time_basis="day_count"
    )
    assert abs(solved.yield_value - y) < 1e-12

    b_solve = run_batch(
        [
            BatchBondRequest(
                row_index=0,
                term_sheet=ts,
                settlement_date=settle,
                target_price=p_dc.clean_price,
                is_clean_price=True,
                yield_time_basis="day_count",
            )
        ]
    )
    assert b_solve.results[0].yield_value == pytest.approx(y, abs=1e-12)

    risk = compute_risk_metrics(ts, settle, y, yield_time_basis="day_count")
    assert risk.modified_duration == pytest.approx(b_res.results[0].modified_duration, abs=1e-12)
    bump = verify_risk_with_bump(ts, settle, y, yield_time_basis="day_count")
    assert bump.passed


@pytest.mark.unit
def test_yield_time_basis_icma_uses_period_count_and_rejects_invalid() -> None:
    ts_icma = BondTermSheet(
        identifier="YTB-ICMA",
        face_value=100.0,
        coupon_rate=0.07,
        frequency=Frequency.SEMI_ANNUAL,
        day_count=DayCountConvention.ACT_ACT_ICMA,
        issue_date=date(2025, 1, 15),
        maturity_date=date(2030, 1, 15),
    )
    settle = date(2026, 12, 3)
    p_per = price_from_yield(ts_icma, settle, 0.075, yield_time_basis="period_count")
    p_dc = price_from_yield(ts_icma, settle, 0.075, yield_time_basis="day_count")
    assert p_per.clean_price == p_dc.clean_price

    with pytest.raises(BondEngineError) as exc_info:
        build_cash_flows(ts_icma, settle, yield_time_basis="bogus")  # type: ignore[arg-type]
    assert exc_info.value.code == ErrorCode.INVALID_INPUT


@pytest.mark.api
def test_api_yield_time_basis_roundtrip() -> None:
    client = TestClient(app)
    ts_payload = {
        "identifier": "API-YTB",
        "face_value": 100.0,
        "coupon_rate": 0.08,
        "frequency": 2,
        "day_count": "ACT/365F",
        "issue_date": "2025-01-15",
        "maturity_date": "2030-01-15",
    }
    r1 = client.post(
        "/price",
        json={
            "term_sheet": ts_payload,
            "settlement_date": "2026-12-03",
            "yield_value": 0.075,
            "yield_time_basis": "day_count",
        },
    )
    assert r1.status_code == 200
    clean_dc = r1.json()["clean_price"]

    r2 = client.post(
        "/yield",
        json={
            "term_sheet": ts_payload,
            "settlement_date": "2026-12-03",
            "price": clean_dc,
            "is_clean": True,
            "yield_time_basis": "day_count",
        },
    )
    assert r2.status_code == 200
    assert r2.json()["yield_value"] == pytest.approx(0.075, abs=1e-10)
