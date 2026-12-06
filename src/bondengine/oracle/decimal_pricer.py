"""Independent 50-digit Decimal reference oracle for verifying float64 pricing accuracy."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from decimal import Decimal, localcontext

from bondengine.domain.schedule import BondSchedule
from bondengine.domain.termsheet import BondTermSheet
from bondengine.pricing.cashflows import YieldTimeBasis, build_cash_flows
from bondengine.pricing.curve import (
    CurveInterpolation,
    CurveTimeBasis,
    ZeroCurve,
    validate_curve_settlement,
    validate_curve_time_basis,
)
from bondengine.pricing.pricer import Compounding, parse_compounding, validate_yield_for_compounding


@dataclass(frozen=True)
class DecimalPriceResult:
    """High-precision Decimal pricing result used as verification oracle."""

    clean_price: Decimal
    accrued_interest: Decimal
    dirty_price: Decimal


def _dec(val: float | int | str) -> Decimal:
    """Convert exact float/int/str into Decimal preserving exact IEEE-754 float value."""
    return Decimal(repr(val)) if isinstance(val, float) else Decimal(val)


def decimal_price_from_yield(
    term_sheet: BondTermSheet,
    settlement_date: date,
    y: float,
    compounding: Compounding | str = Compounding.PERIODIC,
    schedule: BondSchedule | None = None,
    discount_on_payment_date: bool = False,
    yield_time_basis: YieldTimeBasis = "period_count",
) -> DecimalPriceResult:
    """Reference Decimal implementation (prec=50) of price-from-yield."""
    comp = parse_compounding(compounding)
    yf = validate_yield_for_compounding(y, term_sheet.frequency.value, comp)
    cf_sched = build_cash_flows(
        term_sheet,
        settlement_date,
        schedule=schedule,
        discount_on_payment_date=discount_on_payment_date,
        yield_time_basis=yield_time_basis,
    )

    if cf_sched.is_matured or not cf_sched.items:
        return DecimalPriceResult(
            clean_price=Decimal(0),
            accrued_interest=Decimal(0),
            dirty_price=Decimal(0),
        )

    with localcontext() as ctx:
        ctx.prec = 50
        d_y = _dec(yf)
        d_freq = Decimal(term_sheet.frequency.value)
        dirty = Decimal(0)

        for item in cf_sched.items:
            d_cf = (
                _dec(item.notional_start) * _dec(item.coupon_rate) * _dec(item.day_count_fraction)
                + _dec(item.principal_amount)
            )
            d_tp = _dec(item.time_in_periods)
            d_ty = _dec(item.time_in_years)

            if d_y == 0:
                df = Decimal(1)
            elif comp == Compounding.PERIODIC:
                base = Decimal(1) + d_y / d_freq
                df = (-d_tp * base.ln()).exp()
            elif comp == Compounding.ANNUAL:
                base = Decimal(1) + d_y
                df = (-d_ty * base.ln()).exp()
            else:
                df = (-d_y * d_ty).exp()

            dirty += d_cf * df

        d_accrued = _dec(cf_sched.accrued_interest)
        d_clean = dirty - d_accrued
        return DecimalPriceResult(
            clean_price=d_clean,
            accrued_interest=d_accrued,
            dirty_price=dirty,
        )


def _decimal_curve_df(curve: ZeroCurve, t_years: Decimal) -> Decimal:
    """Evaluate ZeroCurve discount factor independently in 50-digit Decimal arithmetic."""
    if t_years == 0:
        return Decimal(1)
    d_tenors = [_dec(t) for t in curve.tenors]
    d_rates = [_dec(r) for r in curve.zero_rates]

    if t_years <= d_tenors[0]:
        return (-d_rates[0] * t_years).exp()
    if t_years >= d_tenors[-1]:
        return (-d_rates[-1] * t_years).exp()

    lo = 0
    hi = len(d_tenors) - 1
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if d_tenors[mid] <= t_years:
            lo = mid
        else:
            hi = mid

    t0, t1 = d_tenors[lo], d_tenors[hi]
    r0, r1 = d_rates[lo], d_rates[hi]
    w = (t_years - t0) / (t1 - t0)

    if curve.interpolation == CurveInterpolation.LINEAR_ZERO:
        r = r0 + w * (r1 - r0)
        return (-r * t_years).exp()

    log_df0 = -r0 * t0
    log_df1 = -r1 * t1
    log_df = log_df0 + w * (log_df1 - log_df0)
    return log_df.exp()


def decimal_price_from_curve(
    term_sheet: BondTermSheet,
    settlement_date: date,
    curve: ZeroCurve,
    spread: float = 0.0,
    schedule: BondSchedule | None = None,
    discount_on_payment_date: bool = False,
    allow_curve_date_mismatch: bool = False,
    time_basis: CurveTimeBasis = "period_count",
) -> DecimalPriceResult:
    """Reference Decimal implementation (prec=50) of curve pricing with Z-spread."""
    basis = validate_curve_time_basis(time_basis)
    validate_curve_settlement(curve, settlement_date, allow_mismatch=allow_curve_date_mismatch)
    cf_sched = build_cash_flows(
        term_sheet,
        settlement_date,
        schedule=schedule,
        discount_on_payment_date=discount_on_payment_date,
    )
    if cf_sched.is_matured or not cf_sched.items:
        return DecimalPriceResult(
            clean_price=Decimal(0),
            accrued_interest=Decimal(0),
            dirty_price=Decimal(0),
        )

    with localcontext() as ctx:
        ctx.prec = 50
        d_spread = _dec(spread)
        dirty = Decimal(0)
        for item in cf_sched.items:
            d_cf = (
                _dec(item.notional_start) * _dec(item.coupon_rate) * _dec(item.day_count_fraction)
                + _dec(item.principal_amount)
            )
            if basis == "act365f":
                days = max(0, (item.payment_date - curve.as_of_date).days)
                d_ty = Decimal(days) / Decimal(365)
            else:
                d_ty = _dec(item.time_in_years)
            df = _decimal_curve_df(curve, d_ty)
            if d_spread != 0:
                df *= (-d_spread * d_ty).exp()
            dirty += d_cf * df

        d_accrued = _dec(cf_sched.accrued_interest)
        d_clean = dirty - d_accrued
        return DecimalPriceResult(
            clean_price=d_clean,
            accrued_interest=d_accrued,
            dirty_price=dirty,
        )
