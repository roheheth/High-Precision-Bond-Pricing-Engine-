"""Invariant tests for batch vector-vs-scalar parity (1e-12), determinism, order, and isolation."""

import json
import os
import subprocess
import sys
from datetime import date

import pytest

from bondengine.batch.engine import BatchBondRequest, run_batch
from bondengine.batch.io import generate_sample_bonds, generate_sample_curve, write_batch_ndjson
from bondengine.domain.daycount import DayCountConvention
from bondengine.domain.errors import ErrorCode
from bondengine.domain.termsheet import AmortizationStep, BondTermSheet, Frequency, StepUpCoupon
from bondengine.pricing.curve import CurveInterpolation
from bondengine.pricing.pricer import Compounding, price_from_curve, price_from_yield
from bondengine.pricing.yield_solver import yield_from_price
from bondengine.risk.analytics import compute_risk_metrics


def _diverse_requests() -> list[BatchBondRequest]:
    settle = date(2026, 12, 3)
    sheets = [
        BondTermSheet(
            identifier="FIXED-365",
            face_value=100.0,
            coupon_rate=0.0825,
            frequency=Frequency.SEMI_ANNUAL,
            day_count=DayCountConvention.ACT_365F,
            issue_date=date(2024, 1, 15),
            maturity_date=date(2031, 1, 15),
        ),
        BondTermSheet(
            identifier="ZERO-360",
            face_value=1000.0,
            coupon_rate=0.0,
            frequency=Frequency.ANNUAL,
            day_count=DayCountConvention.ACT_360,
            issue_date=date(2025, 6, 1),
            maturity_date=date(2030, 6, 1),
        ),
        BondTermSheet(
            identifier="STEPUP-ICMA",
            face_value=100.0,
            coupon_rate=0.065,
            frequency=Frequency.QUARTERLY,
            day_count=DayCountConvention.ACT_ACT_ICMA,
            issue_date=date(2025, 11, 1),
            first_coupon_date=date(2026, 6, 30),
            last_regular_date=date(2029, 12, 31),
            maturity_date=date(2030, 3, 15),
            step_up_schedule=(StepUpCoupon(effective_date=date(2027, 6, 30), coupon_rate=0.085),),
        ),
        BondTermSheet(
            identifier="AMORT-ISDA",
            face_value=1000.0,
            coupon_rate=0.075,
            frequency=Frequency.ANNUAL,
            day_count=DayCountConvention.ACT_ACT_ISDA,
            issue_date=date(2026, 1, 15),
            maturity_date=date(2029, 1, 15),
            amortization_schedule=(
                AmortizationStep(payment_date=date(2027, 1, 15), principal_amount=300.0),
                AmortizationStep(payment_date=date(2028, 1, 15), principal_amount=300.0),
                AmortizationStep(payment_date=date(2029, 1, 15), principal_amount=400.0),
            ),
        ),
        BondTermSheet(
            identifier="MONTHLY-30360",
            face_value=100.0,
            coupon_rate=0.09,
            frequency=Frequency.MONTHLY,
            day_count=DayCountConvention.THIRTY_360_US,
            issue_date=date(2026, 3, 31),
            maturity_date=date(2028, 3, 31),
        ),
    ]
    reqs: list[BatchBondRequest] = []
    yields = [0.0861, 0.068, 0.079, 0.081, 0.095]
    comps = [
        Compounding.PERIODIC,
        Compounding.ANNUAL,
        Compounding.CONTINUOUS,
        Compounding.PERIODIC,
        Compounding.PERIODIC,
    ]
    for i, (ts, y, comp) in enumerate(zip(sheets, yields, comps)):
        reqs.append(BatchBondRequest(row_index=i, term_sheet=ts, settlement_date=settle, yield_value=y, compounding=comp))
    return reqs


@pytest.mark.invariant
def test_invariant_9_scalar_vs_vector_parity_yield_curve_and_solve() -> None:
    reqs = _diverse_requests()

    # 1. Yield pricing + risk parity
    batch_res = run_batch(reqs)
    assert batch_res.failed == 0
    for req, row in zip(reqs, batch_res.results):
        assert isinstance(req.term_sheet, BondTermSheet)
        assert isinstance(req.settlement_date, date)
        assert req.yield_value is not None
        s_price = price_from_yield(req.term_sheet, req.settlement_date, req.yield_value, compounding=req.compounding)
        s_risk = compute_risk_metrics(req.term_sheet, req.settlement_date, req.yield_value, compounding=req.compounding)
        assert row.clean_price == pytest.approx(s_price.clean_price, abs=1e-12)
        assert row.accrued_interest == pytest.approx(s_price.accrued_interest, abs=1e-12)
        assert row.dirty_price == pytest.approx(s_price.dirty_price, abs=1e-12)
        assert row.macaulay_duration == pytest.approx(s_risk.macaulay_duration, abs=1e-12)
        assert row.modified_duration == pytest.approx(s_risk.modified_duration, abs=1e-12)
        assert row.convexity == pytest.approx(s_risk.convexity, abs=1e-12)
        assert row.dv01_per_100_face == pytest.approx(s_risk.dv01_per_100_face, abs=1e-12)

    # 2. Curve pricing parity (both interpolations)
    base_curve = generate_sample_curve()
    curve_reqs = [
        BatchBondRequest(row_index=i, term_sheet=r.term_sheet, settlement_date=r.settlement_date)
        for i, r in enumerate(reqs)
    ]
    for interp in CurveInterpolation:
        curve = base_curve.with_interpolation(interp)
        c_res = run_batch(curve_reqs, curve=curve)
        assert c_res.failed == 0
        for req, row in zip(curve_reqs, c_res.results):
            assert isinstance(req.term_sheet, BondTermSheet)
            assert isinstance(req.settlement_date, date)
            s_curve = price_from_curve(req.term_sheet, req.settlement_date, curve)
            assert row.clean_price == pytest.approx(s_curve.clean_price, abs=1e-12)
            assert row.dirty_price == pytest.approx(s_curve.dirty_price, abs=1e-12)
            assert row.curve_hash == curve.content_hash

    # 3. Yield solving parity
    solve_reqs = [
        BatchBondRequest(
            row_index=i,
            term_sheet=r.term_sheet,
            settlement_date=r.settlement_date,
            target_price=batch_res.results[i].clean_price,
            is_clean_price=True,
            compounding=r.compounding,
        )
        for i, r in enumerate(reqs)
    ]
    s_res = run_batch(solve_reqs)
    assert s_res.failed == 0
    for req, orig_req, row in zip(solve_reqs, reqs, s_res.results):
        assert isinstance(req.term_sheet, BondTermSheet)
        assert isinstance(req.settlement_date, date)
        assert req.target_price is not None
        assert orig_req.yield_value is not None
        scalar_solve = yield_from_price(
            req.term_sheet, req.settlement_date, req.target_price, is_clean=True, compounding=req.compounding
        )
        assert row.yield_value == pytest.approx(orig_req.yield_value, abs=1e-10)
        assert row.yield_value == pytest.approx(scalar_solve.yield_value, abs=1e-12)


@pytest.mark.invariant
def test_invariant_10_determinism_across_runs_and_simd(tmp_path) -> None:
    reqs = generate_sample_bonds(200, seed=555)
    r1 = run_batch(reqs)
    r2 = run_batch(reqs)
    assert r1.output_hash == r2.output_hash

    p1 = tmp_path / "out1.ndjson"
    p2 = tmp_path / "out2.ndjson"
    write_batch_ndjson(r1, p1)
    write_batch_ndjson(r2, p2)
    assert p1.read_bytes() == p2.read_bytes()

    # Cross-SIMD determinism via isolated subprocesses running the 1,000-bond sample
    script = (
        "import json, sys; from pathlib import Path; sys.path.insert(0, 'src'); "
        "from bondengine.batch.io import generate_sample_bonds, load_batch_csv; "
        "from bondengine.batch.engine import run_batch; "
        "sample = Path('data/sample_bonds.csv'); "
        "reqs = load_batch_csv(sample) if sample.exists() else generate_sample_bonds(1000); "
        "res = run_batch(reqs); "
        "print(json.dumps({'hash': res.output_hash, 'raw_hash': res.raw_hash, 'succeeded': res.succeeded}))"
    )
    simd_variants = [
        "",
        "AVX512F AVX512CD AVX512_SKX AVX512_CLX AVX512_CNL AVX512_ICL AVX512_SPR",
        "AVX2 FMA3 AVX F16C",
        "AVX512F AVX512CD AVX512_SKX AVX512_CLX AVX512_CNL AVX512_ICL AVX512_SPR AVX2 FMA3 AVX F16C",
    ]
    hashes: list[str] = []
    for disabled in simd_variants:
        env = dict(os.environ)
        if disabled:
            env["NPY_DISABLE_CPU_FEATURES"] = disabled
        else:
            env.pop("NPY_DISABLE_CPU_FEATURES", None)
        proc = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, check=True, env=env)
        data = json.loads(proc.stdout.strip())
        assert data["succeeded"] == 1000
        hashes.append(data["hash"])
    assert len(set(hashes)) == 1


@pytest.mark.invariant
def test_batch_determinism_across_blas_thread_env() -> None:
    """Verify identical outputs across BLAS/OMP thread env settings (informational; elementwise NumPy ignores BLAS)."""
    script = (
        "import json, sys; sys.path.insert(0, 'src'); "
        "from dataclasses import asdict; "
        "from bondengine.batch.io import generate_sample_bonds; "
        "from bondengine.batch.engine import run_batch; "
        "res = run_batch(generate_sample_bonds(150, seed=555)); "
        "payload = {'hash': res.output_hash, 'rows': [asdict(r) for r in res.results]}; "
        "print(json.dumps(payload, sort_keys=True))"
    )
    outputs = []
    for threads in ("1", "4"):
        env = dict(os.environ)
        env["OMP_NUM_THREADS"] = threads
        env["OPENBLAS_NUM_THREADS"] = threads
        env["MKL_NUM_THREADS"] = threads
        proc = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, check=True, env=env)
        outputs.append(proc.stdout)
    assert outputs[0] == outputs[1]


@pytest.mark.invariant
def test_invariant_11_batch_preserves_order_and_isolates_bad_rows() -> None:
    good = _diverse_requests()[0]
    reqs = [
        BatchBondRequest(row_index=0, term_sheet=good.term_sheet, settlement_date=good.settlement_date, yield_value=0.08),
        BatchBondRequest(
            row_index=1,
            term_sheet={
                "identifier": "BAD-DATE-ORDER",
                "face_value": 100.0,
                "coupon_rate": 0.08,
                "frequency": 2,
                "day_count": "ACT/365F",
                "issue_date": "2030-01-01",
                "maturity_date": "2025-01-01",
            },
            settlement_date="2026-12-03",
            yield_value=0.08,
        ),
        BatchBondRequest(
            row_index=2,
            term_sheet=good.term_sheet,
            settlement_date=date(2035, 1, 1),  # after maturity
            yield_value=0.08,
        ),
        BatchBondRequest(
            row_index=3,
            term_sheet=good.term_sheet,
            settlement_date=good.settlement_date,
            yield_value=float("nan"),
        ),
        BatchBondRequest(
            row_index=4,
            term_sheet=good.term_sheet,
            settlement_date=good.settlement_date,
            target_price=-10.0,  # impossible price -> NO_YIELD_SOLUTION
            is_clean_price=False,
        ),
        BatchBondRequest(row_index=5, term_sheet=good.term_sheet, settlement_date=good.settlement_date, yield_value=0.09),
    ]

    res = run_batch(reqs)
    assert res.total_rows == 6
    assert res.succeeded == 2
    assert res.failed == 4
    assert [r.row_index for r in res.results] == [0, 1, 2, 3, 4, 5]
    assert res.results[0].status == "ok"
    assert res.results[1].status == "error" and res.results[1].error["code"] == ErrorCode.INVALID_DATE_ORDER.value
    assert res.results[2].status == "error" and res.results[2].error["code"] == ErrorCode.SETTLEMENT_AFTER_MATURITY.value
    assert res.results[3].status == "error" and res.results[3].error["code"] == ErrorCode.INVALID_YIELD.value
    assert res.results[4].status == "error" and res.results[4].error["code"] == ErrorCode.NO_YIELD_SOLUTION.value
    assert res.results[5].status == "ok"
    assert res.results[0].clean_price > res.results[5].clean_price
