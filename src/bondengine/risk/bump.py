"""Bump-and-reprice numerical verification for analytical duration, convexity, and DV01."""

from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import date

from bondengine.domain.errors import BondEngineError, ErrorCode
from bondengine.domain.schedule import BondSchedule
from bondengine.domain.termsheet import BondTermSheet
from bondengine.pricing.cashflows import YieldTimeBasis, build_cash_flows
from bondengine.pricing.pricer import (
    Compounding,
    parse_compounding,
    price_from_cashflows_yield,
)
from bondengine.risk.analytics import RiskMetrics, compute_risk_from_cashflows


@dataclass(frozen=True)
class BumpComparison:
    """Comparison between analytical risk measures and central finite-difference bump-and-reprice."""

    bump_bp: float
    analytic: RiskMetrics
    bump_modified_duration: float
    bump_convexity: float
    bump_dv01_per_100_face: float
    mod_dur_abs_diff: float
    convexity_abs_diff: float
    dv01_abs_diff: float
    mod_dur_rel_diff: float
    convexity_rel_diff: float
    dv01_rel_diff: float
    passed: bool


def verify_risk_with_bump(
    term_sheet: BondTermSheet,
    settlement_date: date,
    y: float,
    compounding: Compounding | str = Compounding.PERIODIC,
    bump_bp: float = 1.0,
    dur_tol: float = 1e-4,
    cvx_tol: float = 1e-2,
    dv01_tol: float = 1e-6,
    schedule: BondSchedule | None = None,
    discount_on_payment_date: bool = False,
    yield_time_basis: YieldTimeBasis = "period_count",
) -> BumpComparison:
    """Verify analytical Modified duration, Convexity, and DV01 via central finite differences.

    Finite-difference formulas (``h = bump_bp * 1e-4``):
    - ``D_mod_bump = -(P(y + h) - P(y - h)) / (2 * h * P(y))``
    - ``C_bump     = (P(y + h) - 2 * P(y) + P(y - h)) / (h^2 * P(y))``
    - ``DV01_bump  = ((P(y - h) - P(y + h)) / (2 * bump_bp)) / (face_value / 100)``
    """
    if isinstance(bump_bp, bool) or not math.isfinite(bump_bp) or bump_bp <= 0.0:
        raise BondEngineError(
            ErrorCode.INVALID_INPUT,
            f"bump_bp must be finite and > 0, got {bump_bp!r}.",
        )
    comp = parse_compounding(compounding)
    cf_sched = build_cash_flows(
        term_sheet,
        settlement_date,
        schedule=schedule,
        discount_on_payment_date=discount_on_payment_date,
        yield_time_basis=yield_time_basis,
    )
    analytic = compute_risk_from_cashflows(
        cf_sched,
        y=y,
        frequency=term_sheet.frequency.value,
        face_value=term_sheet.face_value,
        compounding=comp,
    )

    h = float(bump_bp) * 1e-4
    freq = term_sheet.frequency.value
    if comp == Compounding.PERIODIC:
        domain_min = -float(freq)
    elif comp == Compounding.ANNUAL:
        domain_min = -1.0
    else:
        domain_min = -50.0
    if y - h <= domain_min:
        h = min(h, 1e-4 * (y - domain_min))
    eff_bump_bp = h * 1e4

    p0 = analytic.dirty_price
    p_up = price_from_cashflows_yield(cf_sched, y + h, freq, comp).dirty_price
    p_dn = price_from_cashflows_yield(cf_sched, y - h, freq, comp).dirty_price

    bump_mod_dur = -(p_up - p_dn) / (2.0 * h * p0)
    bump_cvx = (p_up - 2.0 * p0 + p_dn) / (h * h * p0)
    bump_dv01_actual = (p_dn - p_up) / (2.0 * eff_bump_bp)
    bump_dv01_100 = bump_dv01_actual / (term_sheet.face_value / 100.0)

    mod_dur_abs = abs(analytic.modified_duration - bump_mod_dur)
    cvx_abs = abs(analytic.convexity - bump_cvx)
    dv01_abs = abs(analytic.dv01_per_100_face - bump_dv01_100)

    mod_dur_rel = mod_dur_abs / max(1.0, abs(analytic.modified_duration))
    cvx_rel = cvx_abs / max(1.0, abs(analytic.convexity))
    dv01_rel = dv01_abs / max(1e-8, abs(analytic.dv01_per_100_face))

    passed = (
        (mod_dur_abs <= dur_tol or mod_dur_rel <= 1e-4)
        and (cvx_abs <= cvx_tol or cvx_rel <= 1e-4)
        and (dv01_abs <= dv01_tol or dv01_rel <= 1e-4)
    )

    return BumpComparison(
        bump_bp=float(eff_bump_bp),
        analytic=analytic,
        bump_modified_duration=bump_mod_dur,
        bump_convexity=bump_cvx,
        bump_dv01_per_100_face=bump_dv01_100,
        mod_dur_abs_diff=mod_dur_abs,
        convexity_abs_diff=cvx_abs,
        dv01_abs_diff=dv01_abs,
        mod_dur_rel_diff=mod_dur_rel,
        convexity_rel_diff=cvx_rel,
        dv01_rel_diff=dv01_rel,
        passed=passed,
    )
