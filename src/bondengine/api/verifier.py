"""In-process deterministic invariant verification runner for /verify and CLI verify."""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from datetime import date, timedelta
from typing import Callable

import numpy as np

from bondengine.batch.engine import BatchBondRequest, run_batch
from bondengine.batch.io import generate_sample_bonds, generate_sample_curve
from bondengine.domain.calendar import BusinessDayConvention, HolidayCalendar
from bondengine.domain.daycount import DayCountConvention, year_fraction
from bondengine.domain.errors import ErrorCode
from bondengine.domain.schedule import generate_schedule
from bondengine.domain.termsheet import AmortizationStep, BondTermSheet, Frequency, StepUpCoupon, parse_strict_seed
from bondengine.oracle.decimal_pricer import decimal_price_from_yield
from bondengine.pricing.cashflows import build_cash_flows
from bondengine.pricing.curve import CurveInterpolation, ZeroCurve
from bondengine.pricing.pricer import Compounding, price_from_curve, price_from_yield
from bondengine.pricing.yield_solver import yield_from_price
from bondengine.risk.bump import verify_risk_with_bump


@dataclass(frozen=True)
class InvariantCheckResult:
    """Result for a single PRD invariant check."""

    id: int
    name: str
    passed: bool
    cases_tested: int
    runtime_ms: float
    details: str


def _make_probe_bonds(n: int = 30, seed: int = 101) -> list[tuple[BondTermSheet, date, float]]:
    rng = np.random.default_rng(seed)
    dcs = list(DayCountConvention)
    freqs = list(Frequency)
    out: list[tuple[BondTermSheet, date, float]] = []
    for i in range(n):
        dc = dcs[i % len(dcs)]
        freq = freqs[i % len(freqs)]
        issue = date(2024, 1, 15) + timedelta(days=int(rng.integers(0, 120)))
        years = int(rng.integers(2, 15))
        maturity = date(issue.year + years, issue.month, min(issue.day, 28))
        settle = issue + timedelta(days=int(rng.integers(0, (maturity - issue).days - 1)))
        cpn = round(float(rng.uniform(0.02, 0.12)), 4)
        ytm = round(float(rng.uniform(-0.01, 0.18)), 4)
        ts = BondTermSheet(
            identifier=f"VRF-{i}",
            face_value=100.0 if i % 2 == 0 else 1000.0,
            coupon_rate=cpn,
            frequency=freq,
            day_count=dc,
            issue_date=issue,
            maturity_date=maturity,
        )
        out.append((ts, settle, ytm))

    # Append structural archetype probes: ICMA stubbed EOM, step-up with holidays, amortizing, zero-coupon
    out.extend(
        [
            (
                BondTermSheet(
                    identifier="VRF-STUB-ICMA-EOM",
                    face_value=100.0,
                    coupon_rate=0.075,
                    frequency=Frequency.SEMI_ANNUAL,
                    day_count=DayCountConvention.ACT_ACT_ICMA,
                    issue_date=date(2025, 11, 1),
                    first_coupon_date=date(2026, 6, 30),
                    last_regular_date=date(2029, 12, 31),
                    maturity_date=date(2030, 3, 15),
                    end_of_month=True,
                ),
                date(2026, 12, 3),
                0.081,
            ),
            (
                BondTermSheet(
                    identifier="VRF-STEPUP-HOL",
                    face_value=100.0,
                    coupon_rate=0.065,
                    frequency=Frequency.QUARTERLY,
                    day_count=DayCountConvention.THIRTY_360_US,
                    issue_date=date(2025, 1, 15),
                    maturity_date=date(2029, 1, 15),
                    business_day_convention=BusinessDayConvention.FOLLOWING,
                    holiday_calendar=HolidayCalendar.from_dates([date(2027, 1, 15), date(2028, 7, 15)]),
                    step_up_schedule=(StepUpCoupon(effective_date=date(2027, 1, 15), coupon_rate=0.085),),
                ),
                date(2026, 12, 3),
                0.078,
            ),
            (
                BondTermSheet(
                    identifier="VRF-AMORT",
                    face_value=1000.0,
                    coupon_rate=0.075,
                    frequency=Frequency.ANNUAL,
                    day_count=DayCountConvention.ACT_ACT_ISDA,
                    issue_date=date(2025, 6, 15),
                    maturity_date=date(2028, 6, 15),
                    amortization_schedule=(
                        AmortizationStep(payment_date=date(2026, 6, 15), principal_amount=300.0),
                        AmortizationStep(payment_date=date(2027, 6, 15), principal_amount=300.0),
                        AmortizationStep(payment_date=date(2028, 6, 15), principal_amount=400.0),
                    ),
                ),
                date(2026, 12, 3),
                0.082,
            ),
            (
                BondTermSheet(
                    identifier="VRF-ZERO",
                    face_value=100.0,
                    coupon_rate=0.0,
                    frequency=Frequency.ANNUAL,
                    day_count=DayCountConvention.ACT_365F,
                    issue_date=date(2025, 1, 15),
                    maturity_date=date(2030, 1, 15),
                ),
                date(2026, 12, 3),
                0.069,
            ),
            (
                BondTermSheet(
                    identifier="VRF-AMORT-PREM",
                    face_value=100.0,
                    coupon_rate=0.08,
                    frequency=Frequency.ANNUAL,
                    day_count=DayCountConvention.THIRTY_360_US,
                    issue_date=date(2026, 1, 15),
                    maturity_date=date(2028, 1, 15),
                    redemption_percent=105.0,
                    amortization_schedule=(
                        AmortizationStep(payment_date=date(2027, 1, 15), principal_amount=52.5),
                        AmortizationStep(payment_date=date(2028, 1, 15), principal_amount=52.5),
                    ),
                ),
                date(2026, 6, 15),
                0.085,
            ),
            (
                BondTermSheet(
                    identifier="VRF-AMORT-DISC",
                    face_value=100.0,
                    coupon_rate=0.075,
                    frequency=Frequency.ANNUAL,
                    day_count=DayCountConvention.THIRTY_E_360,
                    issue_date=date(2026, 1, 15),
                    maturity_date=date(2028, 1, 15),
                    redemption_percent=95.0,
                    amortization_schedule=(
                        AmortizationStep(payment_date=date(2027, 1, 15), principal_amount=47.5),
                        AmortizationStep(payment_date=date(2028, 1, 15), principal_amount=47.5),
                    ),
                ),
                date(2026, 6, 15),
                0.082,
            ),
            (
                BondTermSheet(
                    identifier="VRF-BDC-MODFOL",
                    face_value=100.0,
                    coupon_rate=0.07,
                    frequency=Frequency.SEMI_ANNUAL,
                    day_count=DayCountConvention.ACT_365F,
                    issue_date=date(2025, 1, 15),
                    maturity_date=date(2029, 1, 15),
                    business_day_convention=BusinessDayConvention.MODIFIED_FOLLOWING,
                    holiday_calendar=HolidayCalendar.from_dates([date(2027, 1, 15), date(2028, 7, 15)]),
                ),
                date(2026, 12, 3),
                0.075,
            ),
            (
                BondTermSheet(
                    identifier="VRF-BDC-PREC",
                    face_value=100.0,
                    coupon_rate=0.07,
                    frequency=Frequency.SEMI_ANNUAL,
                    day_count=DayCountConvention.ACT_360,
                    issue_date=date(2025, 1, 15),
                    maturity_date=date(2029, 1, 15),
                    business_day_convention=BusinessDayConvention.PRECEDING,
                    holiday_calendar=HolidayCalendar.from_dates([date(2027, 1, 15), date(2028, 7, 15)]),
                ),
                date(2026, 12, 3),
                0.076,
            ),
            (
                BondTermSheet(
                    identifier="VRF-STUB-LONG-FIRST",
                    face_value=100.0,
                    coupon_rate=0.08,
                    frequency=Frequency.SEMI_ANNUAL,
                    day_count=DayCountConvention.ACT_ACT_ICMA,
                    issue_date=date(2025, 11, 1),
                    first_coupon_date=date(2026, 7, 15),
                    maturity_date=date(2029, 7, 15),
                ),
                date(2026, 4, 15),
                0.079,
            ),
            (
                BondTermSheet(
                    identifier="VRF-STUB-SHORT-LAST",
                    face_value=100.0,
                    coupon_rate=0.0725,
                    frequency=Frequency.SEMI_ANNUAL,
                    day_count=DayCountConvention.ACT_ACT_ICMA,
                    issue_date=date(2025, 1, 15),
                    last_regular_date=date(2029, 1, 15),
                    maturity_date=date(2029, 4, 15),
                ),
                date(2026, 12, 3),
                0.074,
            ),
        ]
    )
    return out


def run_invariant_suite(seed: int = 101) -> dict[str, object]:
    """Execute deterministic empirical checks covering all 13 PRD invariants."""
    seed = parse_strict_seed(seed)
    t_suite_start = time.perf_counter()
    probes = _make_probe_bonds(n=30, seed=seed)
    checks: list[InvariantCheckResult] = []

    def _run_check(inv_id: int, name: str, fn: Callable[[], tuple[bool, int, str]]) -> None:
        t0 = time.perf_counter()
        try:
            ok, count, detail = fn()
        except Exception as exc:
            ok, count, detail = False, 0, f"Exception: {exc}"
        ms = (time.perf_counter() - t0) * 1000.0
        checks.append(
            InvariantCheckResult(
                id=inv_id,
                name=name,
                passed=ok,
                cases_tested=count,
                runtime_ms=round(ms, 3),
                details=detail,
            )
        )

    # 1. Round trip yield(price(y)) == y within 1e-10
    def inv1() -> tuple[bool, int, str]:
        max_err = 0.0
        for ts, settle, y in probes:
            p = price_from_yield(ts, settle, y)
            solved = yield_from_price(ts, settle, p.clean_price, is_clean=True)
            max_err = max(max_err, abs(solved.yield_value - y))
        return max_err < 1e-10, len(probes), f"max |y_solved - y| = {max_err:.2e}"

    # 2. Price strictly decreases as yield rises
    def inv2() -> tuple[bool, int, str]:
        for ts, settle, y in probes:
            p1 = price_from_yield(ts, settle, y).dirty_price
            p2 = price_from_yield(ts, settle, y + 0.01).dirty_price
            if not (p1 > p2):
                return False, len(probes), f"Monotonicity violated for {ts.identifier}"
        return True, len(probes), "All P(y) > P(y + 100bp)"

    # 3. Par: yield == coupon on coupon date across all 6 day counts
    # Level-period conventions (30/360 US, 30E/360, ACT/ACT ICMA) give clean == 100.0;
    # actual-day conventions (ACT/365F, ACT/360, ACT/ACT ISDA) accrue 0 on coupon dates
    # and match the independent 50-digit Decimal oracle (with ACT/360 strictly > 100).
    def inv3() -> tuple[bool, int, str]:
        count = 0
        max_par_err = 0.0
        max_ora_err = 0.0
        max_accrued = 0.0
        for dc in DayCountConvention:
            for freq in Frequency:
                ts = BondTermSheet(
                    identifier=f"PAR-{dc.name}-{freq.name}",
                    face_value=100.0,
                    coupon_rate=0.08,
                    frequency=freq,
                    day_count=dc,
                    issue_date=date(2026, 1, 15),
                    maturity_date=date(2030, 1, 15),
                )
                p = price_from_yield(ts, date(2026, 1, 15), 0.08, compounding=Compounding.PERIODIC)
                p_ora = decimal_price_from_yield(ts, date(2026, 1, 15), 0.08, compounding=Compounding.PERIODIC)
                max_ora_err = max(max_ora_err, abs(p.clean_price - float(p_ora.clean_price)))
                max_accrued = max(max_accrued, abs(p.accrued_interest))
                if dc in (DayCountConvention.THIRTY_360_US, DayCountConvention.THIRTY_E_360, DayCountConvention.ACT_ACT_ICMA):
                    max_par_err = max(max_par_err, abs(p.clean_price - 100.0))
                elif dc == DayCountConvention.ACT_360 and p.clean_price <= 100.0:
                    return False, count, f"ACT/360 coupon-date price expected > 100, got {p.clean_price}"
                count += 1
        # Non-leap annual ACT/365F (exact 365/365 period) also equals 100.0 on coupon date
        ts_365 = BondTermSheet(
            identifier="PAR-ACT365F-NONLEAP",
            face_value=100.0,
            coupon_rate=0.08,
            frequency=Frequency.ANNUAL,
            day_count=DayCountConvention.ACT_365F,
            issue_date=date(2025, 1, 15),
            maturity_date=date(2027, 1, 15),
        )
        p_365 = price_from_yield(ts_365, date(2025, 1, 15), 0.08, compounding=Compounding.PERIODIC)
        max_par_err = max(max_par_err, abs(p_365.clean_price - 100.0))
        count += 1
        ok = max_par_err < 1e-12 and max_ora_err < 1e-9 and max_accrued < 1e-12
        return ok, count, f"max |level clean - 100| = {max_par_err:.2e}, max |oracle| = {max_ora_err:.2e}"

    # 4. Dirty = clean + accrued; accrued in [0, coupon) and 0 on coupon date
    def inv4() -> tuple[bool, int, str]:
        count = 0
        for ts, settle, y in probes:
            sched = generate_schedule(ts)
            p_mid = price_from_yield(ts, settle, y, schedule=sched)
            if abs(p_mid.dirty_price - (p_mid.clean_price + p_mid.accrued_interest)) >= 1e-11:
                return False, count, "dirty != clean + accrued"
            p_cpn = price_from_yield(ts, sched.periods[0].accrual_start, y, schedule=sched)
            if p_cpn.accrued_interest != 0.0:
                return False, count, "accrued != 0 on coupon date"
            count += 2
        return True, count, "Dirty=Clean+Accrued and 0 on coupon dates"

    # 5. Zero-coupon price = face * DF
    def inv5() -> tuple[bool, int, str]:
        ts = BondTermSheet(
            identifier="ZC",
            face_value=1000.0,
            coupon_rate=0.0,
            frequency=Frequency.SEMI_ANNUAL,
            day_count=DayCountConvention.ACT_365F,
            issue_date=date(2025, 1, 1),
            maturity_date=date(2030, 1, 1),
        )
        max_err = 0.0
        for y in (0.01, 0.06, 0.12):
            p = price_from_yield(ts, date(2026, 7, 1), y)
            max_err = max(max_err, abs(p.dirty_price - 1000.0 * p.audit_trail[0].discount_factor))
        return max_err < 1e-12, 3, f"max |P - F*DF| = {max_err:.2e}"

    # 6. Zero yield: price = sum of undiscounted cash flows
    def inv6() -> tuple[bool, int, str]:
        max_err = 0.0
        for ts, settle, _ in probes[:10]:
            cf = build_cash_flows(ts, settle)
            expected = sum(item.total_amount for item in cf.items)
            got = price_from_yield(ts, settle, 0.0).dirty_price
            max_err = max(max_err, abs(got - expected))
        return max_err < 1e-11, 10, f"max |P(0) - sum(CF)| = {max_err:.2e}"

    # 7. Analytic duration/convexity/DV01 match bump-and-reprice
    def inv7() -> tuple[bool, int, str]:
        for ts, settle, y in probes[:15]:
            cmp = verify_risk_with_bump(ts, settle, y)
            if not cmp.passed:
                return False, 15, f"Bump mismatch on {ts.identifier}"
        return True, 15, "All analytic vs central-diff bump checks within tolerance"

    # 8. Sum of principal retired == face AND sum of principal cash == face * redemption_percent / 100
    def inv8() -> tuple[bool, int, str]:
        max_retired_err = 0.0
        max_cash_err = 0.0
        for ts, _, _ in probes:
            sched = generate_schedule(ts)
            expected_cash = ts.face_value * (ts.redemption_percent / 100.0)
            max_retired_err = max(max_retired_err, abs(sum(p.principal_retired for p in sched.periods) - ts.face_value))
            max_cash_err = max(max_cash_err, abs(sum(p.principal_payment for p in sched.periods) - expected_cash))
        ok = max_retired_err < 1e-9 and max_cash_err < 1e-9
        return ok, len(probes), f"max |sum(retired) - face|={max_retired_err:.2e}, |sum(cash) - red|={max_cash_err:.2e}"

    # 9. Scalar vs vector (1e-12) AND independent Decimal oracle (1e-9), incl. payment-date BDC shifts
    oracle_checks_done = 0

    def inv9() -> tuple[bool, int, str]:
        nonlocal oracle_checks_done
        reqs = [BatchBondRequest(row_index=i, term_sheet=ts, settlement_date=s, yield_value=y) for i, (ts, s, y) in enumerate(probes)]
        batch = run_batch(reqs)
        max_sv = 0.0
        max_dec = 0.0
        checked = 0
        for (ts, s, y), row in zip(probes, batch.results):
            p_s = price_from_yield(ts, s, y)
            p_d = decimal_price_from_yield(ts, s, y)
            max_sv = max(max_sv, abs((row.dirty_price or 0.0) - p_s.dirty_price))
            max_dec = max(max_dec, abs(p_s.dirty_price - float(p_d.dirty_price)))
            checked += 1
        # Also verify discount_on_payment_date=True across all 4 BDCs + holidays
        bdc_cal = HolidayCalendar.from_dates([date(2027, 1, 15), date(2028, 7, 15)])
        bdc_reqs = [
            BatchBondRequest(
                row_index=i,
                term_sheet=BondTermSheet(
                    identifier=f"VRF-BDC-PAYDATE-{i}",
                    face_value=100.0,
                    coupon_rate=0.075,
                    frequency=Frequency.SEMI_ANNUAL,
                    day_count=DayCountConvention.ACT_365F,
                    issue_date=date(2025, 1, 15),
                    maturity_date=date(2029, 1, 15),
                    business_day_convention=bdc,
                    holiday_calendar=bdc_cal,
                ),
                settlement_date=date(2026, 12, 3),
                yield_value=0.08,
                discount_on_payment_date=True,
            )
            for i, bdc in enumerate(BusinessDayConvention)
        ]
        bdc_batch = run_batch(bdc_reqs)
        for req, row in zip(bdc_reqs, bdc_batch.results):
            p_s = price_from_yield(req.term_sheet, date(2026, 12, 3), 0.08, discount_on_payment_date=True)
            p_d = decimal_price_from_yield(req.term_sheet, date(2026, 12, 3), 0.08, discount_on_payment_date=True)
            max_sv = max(max_sv, abs((row.dirty_price or 0.0) - p_s.dirty_price))
            max_dec = max(max_dec, abs(p_s.dirty_price - float(p_d.dirty_price)))
            checked += 1
        oracle_checks_done = checked
        return (max_sv < 1e-12 and max_dec < 1e-9), checked, f"max |vec-scalar|={max_sv:.2e}, |float-dec|={max_dec:.2e}"

    # 10. Determinism across runs
    def inv10() -> tuple[bool, int, str]:
        reqs = generate_sample_bonds(100, seed=seed)
        b1 = run_batch(reqs)
        b2 = run_batch(reqs)
        ok = b1.output_hash == b2.output_hash
        return ok, 100, f"output_hash={b1.output_hash[:12]} (identical across runs)"

    # 11. Batch order preservation & error isolation
    def inv11() -> tuple[bool, int, str]:
        ts, settle, y = probes[0]
        reqs = [
            BatchBondRequest(row_index=0, term_sheet=ts, settlement_date=settle, yield_value=y),
            BatchBondRequest(row_index=1, term_sheet={"identifier": "BAD"}, settlement_date="2026-12-03", yield_value=0.08),
            BatchBondRequest(row_index=2, term_sheet=ts, settlement_date=settle, yield_value=float("nan")),
            BatchBondRequest(row_index=3, term_sheet=ts, settlement_date=settle, yield_value=y + 0.01),
        ]
        res = run_batch(reqs)
        ok = (
            [r.row_index for r in res.results] == [0, 1, 2, 3]
            and res.succeeded == 2
            and res.failed == 2
            and res.results[1].error["code"] == ErrorCode.INVALID_TERM_SHEET.value
            and res.results[2].error["code"] == ErrorCode.INVALID_YIELD.value
        )
        return ok, 4, "2 valid + 2 isolated errors in exact input order"

    # 12. Flat curve equals yield pricing
    def inv12() -> tuple[bool, int, str]:
        y_per = 0.0825
        y_cont = 2.0 * math.log(1.0 + y_per / 2.0)
        ts = BondTermSheet(
            identifier="FLAT-CURVE",
            face_value=100.0,
            coupon_rate=0.08,
            frequency=Frequency.SEMI_ANNUAL,
            day_count=DayCountConvention.ACT_365F,
            issue_date=date(2025, 1, 15),
            maturity_date=date(2031, 1, 15),
        )
        settle = date(2026, 12, 3)
        max_err = 0.0
        for interp in CurveInterpolation:
            c = ZeroCurve.from_points([(0.5, y_cont), (10.0, y_cont)], as_of_date=settle, interpolation=interp)
            p_y = price_from_yield(ts, settle, y_per, compounding=Compounding.PERIODIC)
            p_c = price_from_curve(ts, settle, c)
            max_err = max(max_err, abs(p_y.dirty_price - p_c.dirty_price))
        return max_err < 1e-12, 2, f"max |P_curve - P_yield| = {max_err:.2e}"

    # 13. Day-count golden vectors
    def inv13() -> tuple[bool, int, str]:
        checks_dc = [
            abs(year_fraction(date(2024, 1, 1), date(2025, 1, 1), DayCountConvention.ACT_365F) - 366.0 / 365.0) < 1e-14,
            abs(year_fraction(date(2026, 1, 31), date(2026, 3, 31), DayCountConvention.THIRTY_360_US) - 60.0 / 360.0) < 1e-14,
            abs(year_fraction(date(2026, 1, 29), date(2026, 3, 31), DayCountConvention.THIRTY_E_360) - 61.0 / 360.0) < 1e-14,
            abs(year_fraction(date(2023, 11, 1), date(2024, 5, 1), DayCountConvention.ACT_ACT_ISDA) - (61.0 / 365.0 + 121.0 / 366.0)) < 1e-14,
            abs(
                year_fraction(
                    date(2024, 2, 1),
                    date(2024, 7, 1),
                    DayCountConvention.ACT_ACT_ICMA,
                    ref_start=date(2024, 1, 1),
                    ref_end=date(2024, 7, 1),
                    frequency=2,
                )
                - 151.0 / (2.0 * 182.0)
            )
            < 1e-14,
        ]
        return all(checks_dc), len(checks_dc), "ISDA & ICMA golden vectors verified"

    _run_check(1, "Round-trip yield(price(y)) == y (< 1e-10)", inv1)
    _run_check(2, "Price strictly decreases as yield rises", inv2)
    _run_check(3, "Par bond on coupon date across all 6 day counts (30/360 US, 30E/360, ACT/ACT ICMA -> clean = 100; actual-day -> oracle)", inv3)
    _run_check(4, "Dirty = clean + accrued & 0 on coupon date", inv4)
    _run_check(5, "Zero-coupon price = face * discount factor", inv5)
    _run_check(6, "Zero yield = sum of undiscounted cash flows", inv6)
    _run_check(7, "Analytic risk matches bump-and-reprice", inv7)
    _run_check(8, "Sum of principal cash flows = face", inv8)
    _run_check(9, "Scalar/vector (< 1e-12) & Decimal parity (< 1e-9)", inv9)
    _run_check(10, "Batch determinism across runs", inv10)
    _run_check(11, "Batch order preservation & row error isolation", inv11)
    _run_check(12, "Flat zero curve equals yield pricing", inv12)
    _run_check(13, "Day-count golden vectors (ISDA / ICMA)", inv13)

    total_ms = (time.perf_counter() - t_suite_start) * 1000.0
    passed_count = sum(1 for c in checks if c.passed)
    total_cases = sum(c.cases_tested for c in checks)

    return {
        "overall_passed": passed_count == len(checks),
        "total_invariants": len(checks),
        "passed_count": passed_count,
        "total_cases_tested": total_cases,
        "total_runtime_ms": round(total_ms, 3),
        "archetype_coverage": {
            "par_day_counts_tested": len(DayCountConvention),
            "business_day_conventions_tested": len(BusinessDayConvention),
            "premium_amortization_probes": sum(1 for ts, _, _ in probes if ts.redemption_percent != 100.0 and ts.amortization_schedule),
            "stub_probes": sum(1 for ts, _, _ in probes if ts.first_coupon_date is not None or ts.last_regular_date is not None),
            "step_up_probes": sum(1 for ts, _, _ in probes if ts.step_up_schedule),
            "independent_oracle_checks": oracle_checks_done,
        },
        "invariants": [
            {
                "id": c.id,
                "name": c.name,
                "passed": c.passed,
                "cases_tested": c.cases_tested,
                "runtime_ms": c.runtime_ms,
                "details": c.details,
            }
            for c in checks
        ],
    }
