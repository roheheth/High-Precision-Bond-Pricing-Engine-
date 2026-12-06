"""Price-yield elasticity and duration/convexity shock curve comparison."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from typing import Sequence

from bondengine.domain.schedule import BondSchedule
from bondengine.domain.termsheet import BondTermSheet
from bondengine.pricing.cashflows import YieldTimeBasis, build_cash_flows
from bondengine.pricing.pricer import (
    Compounding,
    parse_compounding,
    price_from_cashflows_yield,
)
from bondengine.risk.analytics import RiskMetrics, compute_risk_from_cashflows, estimate_price_change

DEFAULT_SHOCK_BPS: tuple[float, ...] = tuple(float(b) for b in range(-300, 301, 25))


@dataclass(frozen=True)
class ShockCurvePoint:
    """Single shock point comparing exact reprice against duration and duration+convexity."""

    shock_bp: float
    shocked_yield: float
    exact_dirty_price: float
    exact_clean_price: float
    exact_change: float
    duration_only_price: float
    duration_only_change: float
    duration_only_error: float
    duration_convexity_price: float
    duration_convexity_change: float
    duration_convexity_error: float


@dataclass(frozen=True)
class PriceYieldElasticityResult:
    """Price-yield elasticity ``epsilon = -ModifiedDuration * y`` and shock approximation curve."""

    risk: RiskMetrics
    elasticity: float
    shock_curve: tuple[ShockCurvePoint, ...]


def compute_price_yield_elasticity(
    term_sheet: BondTermSheet,
    settlement_date: date,
    y: float,
    compounding: Compounding | str = Compounding.PERIODIC,
    shock_bps: Sequence[float] = DEFAULT_SHOCK_BPS,
    schedule: BondSchedule | None = None,
    discount_on_payment_date: bool = False,
    yield_time_basis: YieldTimeBasis = "period_count",
) -> PriceYieldElasticityResult:
    """Compute price-yield elasticity and exact vs Taylor shock curve.

    Formula:
        ``epsilon = (dP / dy) * (y / P) = -ModifiedDuration * y``
    """
    comp = parse_compounding(compounding)
    cf_sched = build_cash_flows(
        term_sheet,
        settlement_date,
        schedule=schedule,
        discount_on_payment_date=discount_on_payment_date,
        yield_time_basis=yield_time_basis,
    )
    freq = term_sheet.frequency.value
    risk = compute_risk_from_cashflows(
        cf_sched,
        y=y,
        frequency=freq,
        face_value=term_sheet.face_value,
        compounding=comp,
    )
    elasticity = -risk.modified_duration * risk.yield_value

    points: list[ShockCurvePoint] = []
    for s_bp in shock_bps:
        est = estimate_price_change(risk, s_bp)
        y_shocked = risk.yield_value + est.dy
        exact = price_from_cashflows_yield(cf_sched, y_shocked, freq, comp)
        exact_chg = exact.dirty_price - risk.dirty_price
        points.append(
            ShockCurvePoint(
                shock_bp=float(s_bp),
                shocked_yield=y_shocked,
                exact_dirty_price=exact.dirty_price,
                exact_clean_price=exact.clean_price,
                exact_change=exact_chg,
                duration_only_price=est.estimated_clean_duration_only,
                duration_only_change=est.duration_only_change,
                duration_only_error=abs(exact_chg - est.duration_only_change),
                duration_convexity_price=est.estimated_clean_duration_convexity,
                duration_convexity_change=est.duration_convexity_change,
                duration_convexity_error=abs(exact_chg - est.duration_convexity_change),
            )
        )

    return PriceYieldElasticityResult(
        risk=risk,
        elasticity=elasticity,
        shock_curve=tuple(points),
    )
