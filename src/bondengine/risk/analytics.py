"""Analytical duration, convexity, DV01, and Taylor price-change approximations."""

from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import date

from bondengine.domain.errors import BondEngineError, ErrorCode
from bondengine.domain.schedule import BondSchedule
from bondengine.domain.termsheet import BondTermSheet
from bondengine.pricing.cashflows import CashFlowSchedule, YieldTimeBasis, build_cash_flows
from bondengine.pricing.pricer import (
    Compounding,
    discount_factor_from_yield,
    parse_compounding,
    validate_yield_for_compounding,
)


@dataclass(frozen=True)
class RiskMetrics:
    """Analytical fixed-income risk measures for a bond at yield ``y``."""

    term_sheet_id: str
    settlement_date: date
    yield_value: float
    compounding: str
    clean_price: float
    accrued_interest: float
    dirty_price: float
    macaulay_duration: float
    modified_duration: float
    convexity: float
    dv01_per_100_face: float
    dv01_actual: float


@dataclass(frozen=True)
class PriceChangeEstimate:
    """Taylor-series price change estimates for a yield shock ``dy``."""

    shock_bp: float
    dy: float
    base_dirty_price: float
    base_clean_price: float
    duration_only_change: float
    duration_convexity_change: float
    estimated_dirty_duration_only: float
    estimated_dirty_duration_convexity: float
    estimated_clean_duration_only: float
    estimated_clean_duration_convexity: float


def compute_risk_from_cashflows(
    cf_schedule: CashFlowSchedule,
    y: float,
    frequency: int,
    face_value: float,
    compounding: Compounding = Compounding.PERIODIC,
) -> RiskMetrics:
    """Compute analytical Macaulay duration, Modified duration, Convexity, and DV01.

    Formulas (with ``P = sum_i CF_i * DF_i = sum_i PV_i``, ``t_i = time_in_years``):
    - Macaulay Duration:
        ``D_mac = (1 / P) * sum_i (t_i * PV_i)``
    - Modified Duration:
        - PERIODIC:   ``D_mod = D_mac / (1 + y / f)``
        - ANNUAL:     ``D_mod = D_mac / (1 + y)``
        - CONTINUOUS: ``D_mod = D_mac``
    - Convexity ``(1 / P) * d^2P / dy^2``:
        - PERIODIC:   ``C = (1 / (P * (1 + y / f)^2)) * sum_i (t_i * (t_i + 1/f) * PV_i)``
        - ANNUAL:     ``C = (1 / (P * (1 + y)^2)) * sum_i (t_i * (t_i + 1) * PV_i)``
        - CONTINUOUS: ``C = (1 / P) * sum_i (t_i^2 * PV_i)``
    - DV01 (positive magnitude for a 1 bp = 1e-4 yield move, normalized per 100 face):
        ``DV01_per_100 = D_mod * (P / (face_value / 100.0)) * 1e-4``
    """
    comp = parse_compounding(compounding)
    yf = validate_yield_for_compounding(y, frequency, comp)

    if cf_schedule.is_matured or not cf_schedule.items:
        raise BondEngineError(
            ErrorCode.INVALID_INPUT,
            "Cannot compute analytical risk metrics at or after maturity.",
            fix_hint="Use settlement_date strictly before maturity_date.",
        )

    dirty = 0.0
    weighted_t = 0.0
    weighted_t2 = 0.0
    f_float = float(frequency)

    for item in cf_schedule.items:
        df = discount_factor_from_yield(
            yf,
            item.time_in_periods,
            item.time_in_years,
            frequency,
            comp,
        )
        pv = item.total_amount * df
        t = item.time_in_years
        dirty += pv
        weighted_t += t * pv
        if comp == Compounding.PERIODIC:
            weighted_t2 += t * (t + 1.0 / f_float) * pv
        elif comp == Compounding.ANNUAL:
            weighted_t2 += t * (t + 1.0) * pv
        else:
            weighted_t2 += (t * t) * pv

    if dirty <= 0.0 or not math.isfinite(dirty):
        raise BondEngineError(
            ErrorCode.INVALID_PRICE,
            f"Dirty price ({dirty}) must be positive to compute duration and convexity.",
        )

    mac_dur = weighted_t / dirty
    if comp == Compounding.PERIODIC:
        denom = 1.0 + yf / f_float
        mod_dur = mac_dur / denom
        convexity = weighted_t2 / (dirty * denom * denom)
    elif comp == Compounding.ANNUAL:
        denom = 1.0 + yf
        mod_dur = mac_dur / denom
        convexity = weighted_t2 / (dirty * denom * denom)
    else:
        mod_dur = mac_dur
        convexity = weighted_t2 / dirty

    dv01_actual = mod_dur * dirty * 1e-4
    dv01_per_100 = dv01_actual / (face_value / 100.0)
    clean = dirty - cf_schedule.accrued_interest

    return RiskMetrics(
        term_sheet_id=cf_schedule.term_sheet_id,
        settlement_date=cf_schedule.settlement_date,
        yield_value=yf,
        compounding=comp.value,
        clean_price=clean,
        accrued_interest=cf_schedule.accrued_interest,
        dirty_price=dirty,
        macaulay_duration=mac_dur,
        modified_duration=mod_dur,
        convexity=convexity,
        dv01_per_100_face=dv01_per_100,
        dv01_actual=dv01_actual,
    )


def compute_risk_metrics(
    term_sheet: BondTermSheet,
    settlement_date: date,
    y: float,
    compounding: Compounding | str = Compounding.PERIODIC,
    schedule: BondSchedule | None = None,
    discount_on_payment_date: bool = False,
    yield_time_basis: YieldTimeBasis = "period_count",
) -> RiskMetrics:
    """Compute analytical Macaulay duration, Modified duration, Convexity, and DV01."""
    comp = parse_compounding(compounding)
    cf_sched = build_cash_flows(
        term_sheet,
        settlement_date,
        schedule=schedule,
        discount_on_payment_date=discount_on_payment_date,
        yield_time_basis=yield_time_basis,
    )
    return compute_risk_from_cashflows(
        cf_sched,
        y=y,
        frequency=term_sheet.frequency.value,
        face_value=term_sheet.face_value,
        compounding=comp,
    )


def estimate_price_change(risk: RiskMetrics, shock_bp: float) -> PriceChangeEstimate:
    """Estimate price change for ``shock_bp`` using duration-only and duration+convexity.

    Formulas (with ``dy = shock_bp * 1e-4``):
    - Duration-only:       ``dP_1 = -D_mod * P * dy``
    - Duration+Convexity:  ``dP_2 = P * (-D_mod * dy + 0.5 * C * dy^2)``
    """
    if isinstance(shock_bp, bool) or not math.isfinite(shock_bp):
        raise BondEngineError(ErrorCode.INVALID_INPUT, f"shock_bp must be finite, got {shock_bp!r}.")
    dy = float(shock_bp) * 1e-4
    p = risk.dirty_price
    dp_dur = -risk.modified_duration * p * dy
    dp_dur_cvx = p * (-risk.modified_duration * dy + 0.5 * risk.convexity * dy * dy)
    return PriceChangeEstimate(
        shock_bp=float(shock_bp),
        dy=dy,
        base_dirty_price=p,
        base_clean_price=risk.clean_price,
        duration_only_change=dp_dur,
        duration_convexity_change=dp_dur_cvx,
        estimated_dirty_duration_only=p + dp_dur,
        estimated_dirty_duration_convexity=p + dp_dur_cvx,
        estimated_clean_duration_only=risk.clean_price + dp_dur,
        estimated_clean_duration_convexity=risk.clean_price + dp_dur_cvx,
    )
