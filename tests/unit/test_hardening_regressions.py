"""Phase 7 hardening regression tests (written before fixes)."""

import os
import subprocess
import sys
from datetime import date

import pytest
from fastapi.testclient import TestClient

from bondengine.api.app import app
from bondengine.domain.daycount import DayCountConvention
from bondengine.domain.errors import ErrorCode
from bondengine.domain.termsheet import BondTermSheet, Frequency
from bondengine.oracle.decimal_pricer import decimal_price_from_yield
from bondengine.pricing.pricer import Compounding, RoundingMode, price_from_yield, round_price
from bondengine.pricing.yield_solver import yield_from_price
from bondengine.risk.bump import verify_risk_with_bump


@pytest.mark.unit
def test_defect_log1p_precision_near_zero_yield_huge_face() -> None:
    ts = BondTermSheet(
        identifier="HUGE-100Y",
        face_value=1_000_000.0,
        coupon_rate=0.05,
        frequency=Frequency.SEMI_ANNUAL,
        day_count=DayCountConvention.ACT_ACT_ICMA,
        issue_date=date(2026, 1, 15),
        maturity_date=date(2126, 1, 15),
    )
    settle = date(2026, 1, 15)
    for y in (1e-14, -1e-14, 1e-13):
        p_flt = price_from_yield(ts, settle, y)
        p_dec = decimal_price_from_yield(ts, settle, y)
        assert abs(p_flt.dirty_price - float(p_dec.dirty_price)) < 1e-9


@pytest.mark.unit
def test_defect_bump_near_domain_boundary() -> None:
    ts = BondTermSheet(
        identifier="NEAR-BOUND",
        face_value=100.0,
        coupon_rate=0.05,
        frequency=Frequency.ANNUAL,
        day_count=DayCountConvention.ACT_365F,
        issue_date=date(2026, 1, 1),
        maturity_date=date(2028, 1, 1),
    )
    # y = -0.99995 is valid (> -1.0), but y - 1bp = -1.00005 < -1.0
    cmp = verify_risk_with_bump(
        ts,
        date(2026, 6, 1),
        y=-0.99995,
        compounding=Compounding.ANNUAL,
        bump_bp=1.0,
    )
    assert cmp.passed


@pytest.mark.unit
def test_defect_yield_solver_extreme_negative_yield_bracket_overflow() -> None:
    ts = BondTermSheet(
        identifier="DEEP-NEG-100Y",
        face_value=100.0,
        coupon_rate=0.05,
        frequency=Frequency.SEMI_ANNUAL,
        day_count=DayCountConvention.ACT_ACT_ICMA,
        issue_date=date(2026, 1, 15),
        maturity_date=date(2126, 1, 15),
    )
    settle = date(2026, 1, 15)
    # Yield = -1.85 on semi-annual 100y bond -> huge finite dirty price (~1e230)
    target = price_from_yield(ts, settle, -1.85, compounding=Compounding.PERIODIC)
    solved = yield_from_price(ts, settle, target.dirty_price, is_clean=False, compounding=Compounding.PERIODIC)
    assert abs(solved.yield_value - (-1.85)) < 1e-9


@pytest.mark.unit
def test_defect_cli_no_runpy_runtime_warning() -> None:
    env = dict(os.environ)
    env["PYTHONPATH"] = "src"
    proc = subprocess.run(
        [sys.executable, "-W", "error::RuntimeWarning", "-m", "bondengine.cli.main", "verify", "--json"],
        capture_output=True,
        text=True,
        env=env,
    )
    assert proc.returncode == 0, f"stderr: {proc.stderr}"


@pytest.mark.unit
def test_defect_round_price_no_negative_zero() -> None:
    res = round_price(-1e-12, 4, RoundingMode.HALF_UP)
    assert str(res) == "0.0"


@pytest.mark.api
def test_defect_batch_malformed_json_and_non_utf8_upload_return_typed_errors() -> None:
    client = TestClient(app)

    r_bad_json = client.post(
        "/batch",
        content=b"{not valid json",
        headers={"Content-Type": "application/json"},
    )
    assert r_bad_json.status_code in (400, 422)
    assert r_bad_json.json()["error"]["code"] == ErrorCode.INVALID_INPUT.value

    r_bad_schema = client.post(
        "/batch",
        json={"items": []},  # violates min_length=1
    )
    assert r_bad_schema.status_code in (400, 422)
    assert r_bad_schema.json()["error"]["code"] == ErrorCode.INVALID_INPUT.value

    r_bad_bytes = client.post(
        "/batch",
        files={"file": ("bad.csv", b"\xff\xfe\x00\x80", "text/csv")},
    )
    assert r_bad_bytes.status_code == 400
    assert r_bad_bytes.json()["error"]["code"] == ErrorCode.INVALID_INPUT.value
