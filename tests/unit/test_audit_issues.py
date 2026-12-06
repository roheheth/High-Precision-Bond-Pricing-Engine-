"""Reproduction and verification tests for the 7 audit issues."""

from __future__ import annotations

from datetime import date
import json

import pytest

from bondengine.domain.daycount import DayCountConvention
from bondengine.domain.schedule import generate_schedule
from bondengine.domain.termsheet import AmortizationStep, BondTermSheet, Frequency
from bondengine.pricing.cashflows import build_cash_flows
from bondengine.pricing.pricer import Compounding, price_from_curve, price_from_yield
from bondengine.pricing.yield_solver import yield_from_price, z_spread
from bondengine.batch.engine import BatchBondRequest, run_batch
from bondengine.domain.errors import BondEngineError, ErrorCode
from bondengine.pricing.curve import ZeroCurve


@pytest.mark.unit
def test_issue1_separates_principal_retired_from_cash_paid_at_redemption() -> None:
    # 1. Premium redemption 105 with 52.5 / 52.5 amortization
    ts_105 = BondTermSheet(
        identifier="ISS1-105",
        face_value=100.0,
        coupon_rate=0.08,
        frequency=Frequency.ANNUAL,
        day_count=DayCountConvention.THIRTY_360_US,
        issue_date=date(2025, 1, 15),
        maturity_date=date(2027, 1, 15),
        redemption_percent=105.0,
        amortization_schedule=(
            AmortizationStep(payment_date=date(2026, 1, 15), principal_amount=52.5),
            AmortizationStep(payment_date=date(2027, 1, 15), principal_amount=52.5),
        ),
    )
    sched_105 = generate_schedule(ts_105)
    assert sched_105.periods[0].notional_start == pytest.approx(100.0, abs=1e-12)
    assert sched_105.periods[1].notional_start == pytest.approx(50.0, abs=1e-12)
    assert sched_105.periods[0].principal_retired == pytest.approx(50.0, abs=1e-12)
    assert sched_105.periods[0].principal_payment == pytest.approx(52.5, abs=1e-12)

    cf_105 = build_cash_flows(ts_105, date(2025, 1, 15))
    assert cf_105.items[0].notional_start == pytest.approx(100.0, abs=1e-12)
    assert cf_105.items[0].coupon_amount == pytest.approx(8.0, abs=1e-12)
    assert cf_105.items[0].principal_amount == pytest.approx(52.5, abs=1e-12)
    assert cf_105.items[0].principal_retired == pytest.approx(50.0, abs=1e-12)
    assert cf_105.items[1].notional_start == pytest.approx(50.0, abs=1e-12)
    assert cf_105.items[1].coupon_amount == pytest.approx(4.0, abs=1e-12)
    assert cf_105.items[1].principal_retired == pytest.approx(50.0, abs=1e-12)
    assert sum(it.principal_retired for it in cf_105.items) == pytest.approx(100.0, abs=1e-12)
    assert sum(it.principal_amount for it in cf_105.items) == pytest.approx(105.0, abs=1e-12)

    # 2. Par (100%), discount (95%), three-step (105%), and bullet (105%) final redemption
    for red_pct, cash_steps, expected_retired in [
        (100.0, (50.0, 50.0), (50.0, 50.0)),
        (95.0, (47.5, 47.5), (50.0, 50.0)),
        (105.0, (35.0, 35.0, 35.0), (100.0 / 3.0, 100.0 / 3.0, 100.0 / 3.0)),
    ]:
        years = len(cash_steps)
        amort = tuple(
            AmortizationStep(payment_date=date(2025 + k + 1, 1, 15), principal_amount=amt)
            for k, amt in enumerate(cash_steps)
        )
        ts = BondTermSheet(
            identifier=f"ISS1-{int(red_pct)}-{years}",
            face_value=100.0,
            coupon_rate=0.06,
            frequency=Frequency.ANNUAL,
            day_count=DayCountConvention.THIRTY_360_US,
            issue_date=date(2025, 1, 15),
            maturity_date=date(2025 + years, 1, 15),
            redemption_percent=red_pct,
            amortization_schedule=amort,
        )
        cf = build_cash_flows(ts, date(2025, 1, 15))
        assert sum(it.principal_retired for it in cf.items) == pytest.approx(100.0, abs=1e-12)
        assert sum(it.principal_amount for it in cf.items) == pytest.approx(red_pct, abs=1e-12)
        for item, exp_ret in zip(cf.items, expected_retired):
            assert item.principal_retired == pytest.approx(exp_ret, abs=1e-12)

    # Bullet final redemption at 105%
    ts_bullet = BondTermSheet(
        identifier="ISS1-BULLET-105",
        face_value=100.0,
        coupon_rate=0.06,
        frequency=Frequency.ANNUAL,
        day_count=DayCountConvention.THIRTY_360_US,
        issue_date=date(2025, 1, 15),
        maturity_date=date(2027, 1, 15),
        redemption_percent=105.0,
    )
    cf_b = build_cash_flows(ts_bullet, date(2025, 1, 15))
    assert cf_b.items[0].principal_retired == 0.0
    assert cf_b.items[1].principal_amount == pytest.approx(105.0, abs=1e-12)
    assert cf_b.items[1].principal_retired == pytest.approx(100.0, abs=1e-12)


@pytest.mark.unit
@pytest.mark.parametrize("face_value", [1e-3, 1.0, 1e6, 1e9, 1e12, 1e15])
def test_issue2_relative_solver_tolerance_all_face_scales(face_value: float) -> None:
    ts = BondTermSheet(
        identifier=f"ISS2-{face_value:.0e}",
        face_value=face_value,
        coupon_rate=0.08,
        frequency=Frequency.SEMI_ANNUAL,
        day_count=DayCountConvention.ACT_365F,
        issue_date=date(2024, 1, 15),
        maturity_date=date(2026, 1, 15),
    )
    settle = date(2025, 1, 15)
    # Near coupon rate so small-face absolute floor bugs stop prematurely at high yield error
    true_y = 0.080000001
    p_clean = price_from_yield(ts, settle, true_y).clean_price

    sol = yield_from_price(ts, settle, p_clean, is_clean=True)
    assert sol.yield_value == pytest.approx(true_y, abs=1e-12)

    b = run_batch([BatchBondRequest(row_index=0, term_sheet=ts, settlement_date=settle, target_price=p_clean, is_clean_price=True)])
    assert b.succeeded == 1
    assert b.results[0].yield_value == pytest.approx(true_y, abs=1e-12)

    curve = ZeroCurve.from_points([(0.5, 0.07), (2.0, 0.075)], as_of_date=settle)
    target_z = 0.000000001
    from bondengine.pricing.pricer import price_from_curve

    p_c = price_from_curve(ts, settle, curve, spread=target_z)
    zs = z_spread(ts, settle, p_c.clean_price, curve, is_clean=True)
    assert zs.z_spread == pytest.approx(target_z, abs=1e-11)


@pytest.mark.unit
def test_issue2_unsolvable_still_raises_no_yield_solution() -> None:
    ts = BondTermSheet(
        identifier="ISS2-UNSOLV",
        face_value=1e12,
        coupon_rate=0.05,
        frequency=Frequency.ANNUAL,
        day_count=DayCountConvention.ACT_365F,
        issue_date=date(2026, 1, 15),
        maturity_date=date(2026, 12, 4),
    )
    with pytest.raises(BondEngineError) as exc:
        yield_from_price(ts, date(2026, 12, 3), 1e10, is_clean=False, compounding=Compounding.PERIODIC)
    assert exc.value.code == ErrorCode.NO_YIELD_SOLUTION


@pytest.mark.unit
def test_issue3_ndjson_malformed_rows_preserve_distinct_parse_errors(tmp_path) -> None:
    from fastapi.testclient import TestClient
    from bondengine.api.app import app
    from bondengine.batch.io import load_batch_ndjson

    good_row = json.dumps(
        {
            "term_sheet": {
                "identifier": "GOOD-1",
                "face_value": 100.0,
                "coupon_rate": 0.08,
                "frequency": 2,
                "day_count": "ACT/365F",
                "issue_date": "2024-01-15",
                "maturity_date": "2028-01-15",
            },
            "settlement_date": "2026-12-03",
            "yield_value": 0.08,
        }
    )
    missing_req = json.dumps({"term_sheet": {"identifier": "MISSING-FIELD"}, "settlement_date": "2026-12-03", "yield_value": 0.08})
    nd_lines = [
        good_row,
        "not json at all",
        '{"identifier": "TRUNC"',
        "42",
        "[1, 2, 3]",
        "",
        missing_req,
        good_row,
    ]
    nd_text = "\n".join(nd_lines) + "\n"
    nd_path = tmp_path / "mixed.ndjson"
    nd_path.write_text(nd_text, encoding="utf-8")

    for source in ("cli_io", "api"):
        if source == "cli_io":
            res = run_batch(load_batch_ndjson(nd_path))
            rows = res.results
            assert res.total_rows == 8
            assert res.succeeded == 2
            assert res.failed == 6
            row_dicts = [
                {"row_index": r.row_index, "status": r.status, "error": r.error}
                for r in rows
            ]
        else:
            client = TestClient(app)
            resp = client.post(
                "/batch",
                files={"file": ("mixed.ndjson", nd_text.encode("utf-8"), "application/x-ndjson")},
            )
            assert resp.status_code == 200
            body = resp.json()
            assert body["total_rows"] == 8
            assert body["succeeded"] == 2
            assert body["failed"] == 6
            row_dicts = body["results"]

        assert [r["row_index"] for r in row_dicts] == list(range(8))
        assert row_dicts[0]["status"] == "ok"
        assert row_dicts[7]["status"] == "ok"

        # 1. not json at all -> JSON parse error with line/column, NOT Field required
        m1 = row_dicts[1]["error"]["message"]
        assert "Field required" not in m1
        assert "JSON" in m1 and "line" in m1.lower() and "column" in m1.lower()

        # 2. truncated JSON -> distinct JSON parse error
        m2 = row_dicts[2]["error"]["message"]
        assert "Field required" not in m2
        assert "JSON" in m2 and "column" in m2.lower()

        # 3. JSON scalar (42) -> expected object error, NOT Field required
        m3 = row_dicts[3]["error"]["message"]
        assert "Field required" not in m3
        assert "object" in m3.lower()

        # 4. JSON array ([1, 2, 3]) -> expected object error, NOT Field required
        m4 = row_dicts[4]["error"]["message"]
        assert "Field required" not in m4
        assert "object" in m4.lower()

        # 5. empty line -> distinct empty line error
        m5 = row_dicts[5]["error"]["message"]
        assert "Field required" not in m5
        assert "empty" in m5.lower()

        # 6. valid JSON missing a required field -> MUST still produce "Field required"
        m6 = row_dicts[6]["error"]["message"]
        assert "Field required" in m6


@pytest.mark.unit
def test_issue6_no_cross_module_private_imports_or_schedule_duplication() -> None:
    import ast
    from pathlib import Path

    violations: list[str] = []
    for py_path in sorted(Path("src/bondengine").rglob("*.py")):
        tree = ast.parse(py_path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.module and node.module.startswith("bondengine"):
                for alias in node.names:
                    if alias.name.startswith("_") and not (alias.name.startswith("__") and alias.name.endswith("__")):
                        violations.append(f"{py_path}:{node.lineno}: {node.module}.{alias.name}")
    assert not violations, f"Cross-module private imports found: {violations}"

    engine_src = Path("src/bondengine/batch/engine.py").read_text(encoding="utf-8")
    assert "build_cash_flows(" in engine_src
    assert "generate_schedule(" in engine_src


@pytest.mark.unit
def test_issue4_oracle_is_independent_and_imports_no_production_schedule_or_daycount() -> None:
    import ast
    from pathlib import Path

    forbidden_prefixes = (
        "bondengine.domain.schedule",
        "bondengine.domain.daycount",
        "bondengine.domain.calendar",
        "bondengine.pricing.cashflows",
        "bondengine.pricing.pricer",
    )
    violations: list[str] = []
    for py_path in sorted(Path("src/bondengine/oracle").rglob("*.py")):
        tree = ast.parse(py_path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.module:
                if any(node.module.startswith(pref) for pref in forbidden_prefixes):
                    violations.append(f"{py_path}:{node.lineno}: from {node.module} import ...")
            elif isinstance(node, ast.Import):
                for alias in node.names:
                    if any(alias.name.startswith(pref) for pref in forbidden_prefixes):
                        violations.append(f"{py_path}:{node.lineno}: import {alias.name}")
    assert not violations, f"Oracle imports forbidden production schedule/daycount code: {violations}"


@pytest.mark.golden
def test_issue4_oracle_vs_engine_grid_and_randomized_cross_check() -> None:
    import random
    from datetime import timedelta
    from bondengine.domain.calendar import BusinessDayConvention, HolidayCalendar
    from bondengine.domain.termsheet import StepUpCoupon
    from bondengine.oracle.decimal_pricer import (
        decimal_price_from_curve,
        decimal_price_from_yield,
        oracle_build_cash_flows,
    )

    hol = HolidayCalendar.from_dates(
        [date(2026, 6, 15), date(2027, 1, 15), date(2027, 6, 30), date(2028, 3, 31)],
        name="IN-MUM",
    )

    # 1. Systematic grid over all 6 day counts x 4 BDCs x 2 time bases x discount_on_payment_date
    for dc in DayCountConvention:
        for bdc in BusinessDayConvention:
            for disc_pay in (False, True):
                for ytb in ("period_count", "day_count"):
                    ts = BondTermSheet(
                        identifier=f"GRID-{dc.value}-{bdc.value}",
                        face_value=100.0,
                        coupon_rate=0.08,
                        frequency=Frequency.SEMI_ANNUAL,
                        day_count=dc,
                        issue_date=date(2025, 11, 1),
                        first_coupon_date=date(2026, 6, 15),
                        last_regular_date=date(2028, 12, 15),
                        maturity_date=date(2029, 3, 15),
                        business_day_convention=bdc,
                        holiday_calendar=hol,
                        end_of_month=True,
                        redemption_percent=105.0,
                        step_up_schedule=(StepUpCoupon(effective_date=date(2027, 6, 15), coupon_rate=0.095),),
                        amortization_schedule=(
                            AmortizationStep(payment_date=date(2027, 6, 15), principal_amount=52.5),
                            AmortizationStep(payment_date=date(2029, 3, 15), principal_amount=52.5),
                        ),
                    )
                    settle = date(2026, 12, 3)
                    y = 0.085
                    eng = price_from_yield(
                        ts, settle, y, compounding=Compounding.PERIODIC,
                        discount_on_payment_date=disc_pay, yield_time_basis=ytb,
                    )
                    ora = decimal_price_from_yield(
                        ts, settle, y, compounding="periodic",
                        discount_on_payment_date=disc_pay, yield_time_basis=ytb,
                    )
                    assert abs(eng.clean_price - float(ora.clean_price)) < 1e-11
                    assert abs(eng.accrued_interest - float(ora.accrued_interest)) < 1e-12
                    assert abs(eng.dirty_price - float(ora.dirty_price)) < 1e-11

                    cf_eng = build_cash_flows(
                        ts, settle, discount_on_payment_date=disc_pay, yield_time_basis=ytb
                    )
                    cf_ora = oracle_build_cash_flows(
                        ts, settle, discount_on_payment_date=disc_pay, yield_time_basis=ytb
                    )
                    assert len(cf_eng.items) == len(cf_ora.items)
                    for it_e, it_o in zip(cf_eng.items, cf_ora.items):
                        assert it_e.payment_date == it_o.payment_date
                        assert abs(it_e.total_amount - float(it_o.total_amount)) < 1e-12
                        assert abs(it_e.principal_retired - float(it_o.principal_retired)) < 1e-12

    # 2. Seeded randomized portfolio including long/short stubs, off-grid amort, and curve pricing
    rng = random.Random(20261206)
    dcs = list(DayCountConvention)
    freqs = list(Frequency)
    bdcs = list(BusinessDayConvention)
    comps = list(Compounding)

    for idx in range(60):
        dc = dcs[idx % len(dcs)]
        freq = freqs[idx % len(freqs)]
        bdc = bdcs[idx % len(bdcs)]
        comp = comps[idx % len(comps)]
        red_pct = (95.0, 100.0, 105.0)[idx % 3]
        face = (100.0, 1000.0)[idx % 2]
        issue = date(2024, 1, 15) + timedelta(days=rng.randint(0, 60))
        maturity = date(issue.year + rng.randint(2, 6), issue.month, min(issue.day, 28))
        settle = issue + timedelta(days=rng.randint(1, (maturity - issue).days - 2))
        disc_pay = bool(idx % 2)
        y = rng.uniform(0.01, 0.14)

        total_red = face * (red_pct / 100.0)
        mid_pay = date(issue.year + 1, 6, 15)
        amort = (
            (
                AmortizationStep(payment_date=mid_pay, principal_amount=round(total_red * 0.4, 8)),
                AmortizationStep(payment_date=maturity, principal_amount=round(total_red - round(total_red * 0.4, 8), 8)),
            )
            if (idx % 4 == 0 and issue < mid_pay < maturity)
            else None
        )
        ts = BondTermSheet(
            identifier=f"ORA-RND-{idx}",
            face_value=face,
            coupon_rate=round(rng.uniform(0.03, 0.10), 4),
            frequency=freq,
            day_count=dc,
            issue_date=issue,
            maturity_date=maturity,
            business_day_convention=bdc,
            holiday_calendar=hol,
            redemption_percent=red_pct,
            amortization_schedule=amort,
        )
        eng_y = price_from_yield(ts, settle, y, compounding=comp, discount_on_payment_date=disc_pay)
        ora_y = decimal_price_from_yield(ts, settle, y, compounding=comp, discount_on_payment_date=disc_pay)
        assert abs(eng_y.clean_price - float(ora_y.clean_price)) < 1e-9
        assert abs(eng_y.accrued_interest - float(ora_y.accrued_interest)) < 1e-10

        curve = ZeroCurve.from_points([(0.5, 0.065), (3.0, 0.072), (10.0, 0.078)], as_of_date=settle)
        for tb in ("period_count", "act365f"):
            eng_c = price_from_curve(ts, settle, curve, discount_on_payment_date=disc_pay, time_basis=tb)
            ora_c = decimal_price_from_curve(ts, settle, curve, discount_on_payment_date=disc_pay, time_basis=tb)
            assert abs(eng_c.dirty_price - float(ora_c.dirty_price)) < 1e-9


@pytest.mark.api
def test_issue5_verify_covers_all_6_daycounts_bdc_calendars_and_premium_amort() -> None:
    from bondengine.api.verifier import run_invariant_suite

    report = run_invariant_suite(seed=101)
    assert report["overall_passed"] is True
    assert "archetype_coverage" in report
    cov = report["archetype_coverage"]
    assert cov["par_day_counts_tested"] == 6
    assert cov["business_day_conventions_tested"] == 4
    assert cov["premium_amortization_probes"] >= 1
    assert cov["independent_oracle_checks"] >= 38

    invs = {inv["id"]: inv for inv in report["invariants"]}
    # #03 tests all 6 day counts (par where DCF == 1/freq, oracle parity on actual-day variations)
    assert invs[3]["cases_tested"] >= 24
    assert "6 day counts" in invs[3]["name"]


@pytest.mark.unit
def test_issue7_ci_straddling_regime_is_inconclusive_and_small_n_warns() -> None:
    import numpy as np

    from bondengine.elasticity.demand_fit import fit_demand_elasticity

    # Build a small noisy dataset around epsilon=-1.0 so the bootstrap CI straddles -1.0
    rng = np.random.default_rng(7)
    prices = np.linspace(95.0, 105.0, 12)
    noise = rng.normal(0.0, 0.045, size=len(prices))
    quantities = 1000.0 * ((prices / 100.0) ** -1.05) * np.exp(noise)

    fit = fit_demand_elasticity(prices.tolist(), quantities.tolist(), seed=42, n_bootstrap=500)
    assert fit.ci_low < -1.0 < fit.ci_high
    assert fit.regime == "inconclusive"
    assert fit.low_confidence is True
    assert fit.warnings
    assert fit.estimator == "log_log_ols"
    assert any("endogeneity" in msg.lower() or "associational" in msg.lower() for msg in fit.limitations)


@pytest.mark.api
def test_issue7_engine_anchored_formula_band_and_synthetic_sample_labeling() -> None:
    from fastapi.testclient import TestClient

    from bondengine.api.app import app
    from bondengine.batch.io import generate_demand_history
    from bondengine.elasticity.demand_fit import fit_demand_elasticity

    pts = generate_demand_history(n_obs=120, seed=42, true_epsilon=-1.65)
    prices = [p for p, _ in pts]
    quantities = [q for _, q in pts]

    # Unanchored fit marks band illustrative around sample median
    unanchored = fit_demand_elasticity(prices, quantities, seed=42)
    assert unanchored.regime == "elastic"
    assert unanchored.low_confidence is False
    assert unanchored.anchor_source == "sample_median_illustrative"
    assert unanchored.suggested_price_band[0] < unanchored.anchor_price <= unanchored.suggested_price_band[1]

    # Engine-anchored fit anchors band around supplied reference_price instead of raw sample quartiles
    anchored = fit_demand_elasticity(prices, quantities, seed=42, reference_price=101.25)
    assert anchored.anchor_source == "engine_price"
    assert anchored.anchor_price == pytest.approx(101.25, abs=1e-12)
    assert anchored.suggested_price_band[0] < 101.25 <= anchored.suggested_price_band[1]
    assert anchored.revenue_band_formula

    client = TestClient(app)
    resp = client.get("/samples/demand")
    assert resp.status_code == 200
    body = resp.json()
    assert body["is_synthetic"] is True
    assert "synthetic" in body["dataset_label"].lower()
    assert body["estimator"] == "log_log_ols"

    # Also test API POST /elasticity/demand with engine-computed reference_price and bond payload
    post_resp = client.post(
        "/elasticity/demand",
        json={"prices": prices, "quantities": quantities, "seed": 42, "reference_price": 100.5},
    )
    assert post_resp.status_code == 200
    post_body = post_resp.json()
    assert post_body["anchor_source"] == "engine_price"
    assert post_body["anchor_price"] == pytest.approx(100.5, abs=1e-12)

    bond_resp = client.post(
        "/elasticity/demand",
        json={
            "prices": prices,
            "quantities": quantities,
            "seed": 42,
            "bond": {
                "term_sheet": {
                    "identifier": "DEM-ANCHOR",
                    "face_value": 100.0,
                    "coupon_rate": 0.08,
                    "frequency": 2,
                    "day_count": "30/360 US",
                    "issue_date": "2025-01-15",
                    "maturity_date": "2030-01-15",
                },
                "settlement_date": "2026-01-15",
                "yield_value": 0.08,
            },
        },
    )
    assert bond_resp.status_code == 200
    assert bond_resp.json()["anchor_source"] == "engine_price"
    assert bond_resp.json()["anchor_price"] == pytest.approx(100.0, abs=1e-10)

