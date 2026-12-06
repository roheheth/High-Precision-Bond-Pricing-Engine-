"""Scalar fixed-income pricing from yield or zero curve with full cash-flow audit trail."""

from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import date
from decimal import Decimal, ROUND_HALF_EVEN, ROUND_HALF_UP, localcontext
from enum import Enum

from bondengine.domain.errors import BondEngineError, ErrorCode
from bondengine.domain.schedule import BondSchedule
from bondengine.domain.termsheet import BondTermSheet
from bondengine.pricing.cashflows import CashFlowItem, CashFlowSchedule, YieldTimeBasis, build_cash_flows
from bondengine.pricing.curve import (
    CurveTimeBasis,
    ZeroCurve,
    validate_curve_settlement,
    validate_curve_time_basis,
)


class Compounding(str, Enum):
    """Yield compounding conventions supported by BondEngine."""

    PERIODIC = "periodic"
    ANNUAL = "annual"
    CONTINUOUS = "continuous"


class RoundingMode(str, Enum):
    """Quoted price rounding modes (market convention default: ROUND_HALF_UP)."""

    HALF_UP = "ROUND_HALF_UP"
    HALF_EVEN = "ROUND_HALF_EVEN"


def parse_compounding(value: str | Compounding) -> Compounding:
    """Parse compounding convention without silent fallback."""
    if isinstance(value, Compounding):
        return value
    if not isinstance(value, str):
        raise BondEngineError(
            ErrorCode.INVALID_INPUT,
            f"compounding must be a string, got {type(value).__name__}.",
        )
    norm = value.strip().lower()
    if norm in ("periodic", "street", "semiannual", "semi"):
        return Compounding.PERIODIC
    if norm in ("annual", "ann"):
        return Compounding.ANNUAL
    if norm in ("continuous", "cont"):
        return Compounding.CONTINUOUS
    raise BondEngineError(
        ErrorCode.INVALID_INPUT,
        f"Unsupported compounding convention: {value!r}.",
        fix_hint="Use 'periodic', 'annual', or 'continuous'.",
    )


def round_price(
    value: float,
    decimals: int = 4,
    rounding: RoundingMode = RoundingMode.HALF_UP,
) -> float:
    """Round a quoted price deterministically using Decimal quantize (default ROUND_HALF_UP)."""
    if not math.isfinite(value):
        raise BondEngineError(ErrorCode.INVALID_PRICE, f"Cannot round non-finite price {value!r}.")
    if abs(value) >= 1e16:
        # Beyond 2^53 (~9e15), IEEE-754 float64 has no fractional bits; normalize -0.0 cleanly.
        return 0.0 if value == 0.0 else float(value)
    mode = ROUND_HALF_UP if rounding == RoundingMode.HALF_UP else ROUND_HALF_EVEN
    quant = Decimal("1").scaleb(-decimals)
    with localcontext() as ctx:
        ctx.prec = 50
        rounded = Decimal(str(value)).quantize(quant, rounding=mode)
    out = float(rounded)
    return 0.0 if out == 0.0 else out


@dataclass(frozen=True)
class AuditCashFlow:
    """Single cash-flow audit row including discount factor and present value."""

    period_index: int
    accrual_start: date
    accrual_end: date
    payment_date: date
    day_count_fraction: float
    coupon_rate: float
    notional_start: float
    coupon_amount: float
    principal_amount: float
    total_amount: float
    is_stub: bool
    time_in_periods: float
    time_in_years: float
    discount_factor: float
    present_value: float
    time_basis: str | None = None


@dataclass(frozen=True)
class PriceResult:
    """Complete deterministic pricing output and cash-flow audit trail."""

    term_sheet_id: str
    settlement_date: date
    clean_price: float
    accrued_interest: float
    dirty_price: float
    clean_price_rounded: float
    accrued_interest_rounded: float
    dirty_price_rounded: float
    compounding: str
    curve_hash: str | None
    audit_trail: tuple[AuditCashFlow, ...]
    time_basis: str | None = None


def validate_yield_for_compounding(y: float, frequency: int, compounding: Compounding) -> float:
    """Validate finite yield within compounding domain."""
    if isinstance(y, bool) or not isinstance(y, (int, float)):
        raise BondEngineError(
            ErrorCode.INVALID_YIELD,
            f"Yield must be a finite number, got {type(y).__name__}.",
        )
    yf = float(y)
    if not math.isfinite(yf):
        raise BondEngineError(
            ErrorCode.INVALID_YIELD,
            f"Yield must be finite (NaN/Inf rejected), got {y!r}.",
        )
    if compounding == Compounding.PERIODIC and yf <= -float(frequency):
        raise BondEngineError(
            ErrorCode.INVALID_YIELD,
            f"Periodic yield ({yf}) must satisfy y > -{frequency} so (1 + y/f) > 0.",
            fix_hint=f"Provide yield strictly greater than -{frequency}.0.",
        )
    if compounding == Compounding.ANNUAL and yf <= -1.0:
        raise BondEngineError(
            ErrorCode.INVALID_YIELD,
            f"Annual yield ({yf}) must satisfy y > -1.0 so (1 + y) > 0.",
            fix_hint="Provide yield strictly greater than -1.0.",
        )
    return yf


def discount_factor_from_yield(
    y: float,
    time_in_periods: float,
    time_in_years: float,
    frequency: int,
    compounding: Compounding,
) -> float:
    """Discount factor DF(t) in float64 using fixed evaluation order.

    Formulas:
    - PERIODIC:   ``(1 + y / f)^(-t_periods)``
    - ANNUAL:     ``(1 + y)^(-t_years)``
    - CONTINUOUS: ``exp(-y * t_years)``
    """
    if y == 0.0:
        return 1.0
    if compounding == Compounding.PERIODIC:
        return math.exp(-time_in_periods * math.log1p(y / float(frequency)))
    if compounding == Compounding.ANNUAL:
        return math.exp(-time_in_years * math.log1p(y))
    return math.exp(-y * time_in_years)


def price_from_cashflows_yield(
    cf_schedule: CashFlowSchedule,
    y: float,
    frequency: int,
    compounding: Compounding = Compounding.PERIODIC,
    rounding: RoundingMode = RoundingMode.HALF_UP,
    price_decimals: int = 4,
) -> PriceResult:
    """Price precomputed CashFlowSchedule at yield ``y`` with fixed summation order."""
    comp = parse_compounding(compounding)
    yf = validate_yield_for_compounding(y, frequency, comp)

    if cf_schedule.is_matured or not cf_schedule.items:
        return PriceResult(
            term_sheet_id=cf_schedule.term_sheet_id,
            settlement_date=cf_schedule.settlement_date,
            clean_price=0.0,
            accrued_interest=0.0,
            dirty_price=0.0,
            clean_price_rounded=0.0,
            accrued_interest_rounded=0.0,
            dirty_price_rounded=0.0,
            compounding=comp.value,
            curve_hash=None,
            audit_trail=(),
        )

    audit_rows: list[AuditCashFlow] = []
    dirty_price = 0.0
    for item in cf_schedule.items:
        df = discount_factor_from_yield(
            yf,
            item.time_in_periods,
            item.time_in_years,
            frequency,
            comp,
        )
        pv = item.total_amount * df
        dirty_price += pv
        audit_rows.append(
            AuditCashFlow(
                period_index=item.period_index,
                accrual_start=item.accrual_start,
                accrual_end=item.accrual_end,
                payment_date=item.payment_date,
                day_count_fraction=item.day_count_fraction,
                coupon_rate=item.coupon_rate,
                notional_start=item.notional_start,
                coupon_amount=item.coupon_amount,
                principal_amount=item.principal_amount,
                total_amount=item.total_amount,
                is_stub=item.is_stub,
                time_in_periods=item.time_in_periods,
                time_in_years=item.time_in_years,
                discount_factor=df,
                present_value=pv,
            )
        )

    accrued = cf_schedule.accrued_interest
    clean_price = dirty_price - accrued

    return PriceResult(
        term_sheet_id=cf_schedule.term_sheet_id,
        settlement_date=cf_schedule.settlement_date,
        clean_price=clean_price,
        accrued_interest=accrued,
        dirty_price=dirty_price,
        clean_price_rounded=round_price(clean_price, price_decimals, rounding),
        accrued_interest_rounded=round_price(accrued, price_decimals, rounding),
        dirty_price_rounded=round_price(dirty_price, price_decimals, rounding),
        compounding=comp.value,
        curve_hash=None,
        audit_trail=tuple(audit_rows),
    )


def price_from_yield(
    term_sheet: BondTermSheet,
    settlement_date: date,
    y: float,
    compounding: Compounding | str = Compounding.PERIODIC,
    schedule: BondSchedule | None = None,
    rounding: RoundingMode = RoundingMode.HALF_UP,
    price_decimals: int = 4,
    discount_on_payment_date: bool = False,
    yield_time_basis: YieldTimeBasis = "period_count",
) -> PriceResult:
    """Compute clean price, accrued interest, dirty price, and audit trail from yield ``y``.

    Evaluation order is strictly forward along chronological cash flows in float64.
    """
    comp = parse_compounding(compounding)
    cf_sched = build_cash_flows(
        term_sheet,
        settlement_date,
        schedule=schedule,
        discount_on_payment_date=discount_on_payment_date,
        yield_time_basis=yield_time_basis,
    )
    return price_from_cashflows_yield(
        cf_sched,
        y=y,
        frequency=term_sheet.frequency.value,
        compounding=comp,
        rounding=rounding,
        price_decimals=price_decimals,
    )


def price_from_curve(
    term_sheet: BondTermSheet,
    settlement_date: date,
    curve: ZeroCurve,
    spread: float = 0.0,
    schedule: BondSchedule | None = None,
    rounding: RoundingMode = RoundingMode.HALF_UP,
    price_decimals: int = 4,
    discount_on_payment_date: bool = False,
    allow_curve_date_mismatch: bool = False,
    time_basis: CurveTimeBasis = "period_count",
) -> PriceResult:
    """Price a bond by discounting each cash flow against ``curve`` plus continuous ``spread`` (Z-spread).

    Conventions:
    - Validates ``settlement_date == curve.as_of_date`` unless ``allow_curve_date_mismatch=True``.
    - ``time_basis="period_count"`` (default): discounts using period-count year fractions.
    - ``time_basis="act365f"``: discounts using ``max(0, (payment_date - curve.as_of_date).days / 365.0)``.
    """
    if isinstance(spread, bool) or not math.isfinite(spread):
        raise BondEngineError(ErrorCode.INVALID_YIELD, f"Spread must be finite, got {spread!r}.")
    basis = validate_curve_time_basis(time_basis)
    validate_curve_settlement(curve, settlement_date, allow_mismatch=allow_curve_date_mismatch)
    cf_sched = build_cash_flows(
        term_sheet,
        settlement_date,
        schedule=schedule,
        discount_on_payment_date=discount_on_payment_date,
    )

    if cf_sched.is_matured or not cf_sched.items:
        return PriceResult(
            term_sheet_id=term_sheet.identifier,
            settlement_date=settlement_date,
            clean_price=0.0,
            accrued_interest=0.0,
            dirty_price=0.0,
            clean_price_rounded=0.0,
            accrued_interest_rounded=0.0,
            dirty_price_rounded=0.0,
            compounding=Compounding.CONTINUOUS.value,
            curve_hash=curve.content_hash,
            audit_trail=(),
            time_basis=basis,
        )

    audit_rows: list[AuditCashFlow] = []
    dirty_price = 0.0
    for item in cf_sched.items:
        if basis == "act365f":
            t_curve = max(0.0, float((item.payment_date - curve.as_of_date).days) / 365.0)
        else:
            t_curve = item.time_in_years
        base_df = curve.discount_factor(t_curve)
        df = base_df * math.exp(-spread * t_curve) if spread != 0.0 else base_df
        pv = item.total_amount * df
        dirty_price += pv
        audit_rows.append(
            AuditCashFlow(
                period_index=item.period_index,
                accrual_start=item.accrual_start,
                accrual_end=item.accrual_end,
                payment_date=item.payment_date,
                day_count_fraction=item.day_count_fraction,
                coupon_rate=item.coupon_rate,
                notional_start=item.notional_start,
                coupon_amount=item.coupon_amount,
                principal_amount=item.principal_amount,
                total_amount=item.total_amount,
                is_stub=item.is_stub,
                time_in_periods=item.time_in_periods,
                time_in_years=t_curve,
                discount_factor=df,
                present_value=pv,
                time_basis=basis,
            )
        )

    accrued = cf_sched.accrued_interest
    clean_price = dirty_price - accrued

    return PriceResult(
        term_sheet_id=term_sheet.identifier,
        settlement_date=settlement_date,
        clean_price=clean_price,
        accrued_interest=accrued,
        dirty_price=dirty_price,
        clean_price_rounded=round_price(clean_price, price_decimals, rounding),
        accrued_interest_rounded=round_price(accrued, price_decimals, rounding),
        dirty_price_rounded=round_price(dirty_price, price_decimals, rounding),
        compounding=Compounding.CONTINUOUS.value,
        curve_hash=curve.content_hash,
        audit_trail=tuple(audit_rows),
        time_basis=basis,
    )
