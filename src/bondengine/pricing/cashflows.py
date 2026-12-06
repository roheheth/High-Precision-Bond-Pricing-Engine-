"""Cash-flow schedule projection and accrued interest calculation for a settlement date."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime
from typing import Literal

from bondengine.domain.daycount import (
    DayCountConvention,
    ICMAReferenceSubperiod,
    icma_year_fraction_subperiods,
    year_fraction,
)
from bondengine.domain.errors import BondEngineError, ErrorCode
from bondengine.domain.schedule import BondSchedule, CouponPeriod, generate_schedule
from bondengine.domain.termsheet import BondTermSheet

YieldTimeBasis = Literal["period_count", "day_count"]


def validate_yield_time_basis(value: str) -> YieldTimeBasis:
    """Validate yield discounting time basis without silent fallback."""
    if not isinstance(value, str):
        raise BondEngineError(
            ErrorCode.INVALID_INPUT,
            f"yield_time_basis must be a string, got {type(value).__name__}.",
            fix_hint="Use 'period_count' or 'day_count'.",
        )
    norm = value.strip().lower()
    if norm == "period_count":
        return "period_count"
    if norm == "day_count":
        return "day_count"
    raise BondEngineError(
        ErrorCode.INVALID_INPUT,
        f"Unsupported yield_time_basis: {value!r}.",
        fix_hint="Use 'period_count' or 'day_count'.",
    )


@dataclass(frozen=True)
class CashFlowItem:
    """Single future cash flow remaining after ``settlement_date``.

    ``principal_amount`` is the cash flow paid at redemption (scaled by ``redemption_percent/100``),
    whereas ``principal_retired`` is the par notional retired on that date (``principal_amount``
    divided by ``redemption_percent/100``). Coupon accrual uses ``notional_start``.
    """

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
    principal_retired: float = 0.0


@dataclass(frozen=True)
class CashFlowSchedule:
    """Projected future cash flows and accrued interest as of ``settlement_date``."""

    term_sheet_id: str
    settlement_date: date
    accrued_interest: float
    items: tuple[CashFlowItem, ...]
    is_matured: bool


def validate_settlement_date(term_sheet: BondTermSheet, settlement_date: date) -> None:
    """Ensure ``settlement_date`` is a valid date within [issue_date, maturity_date]."""
    if isinstance(settlement_date, datetime) or not isinstance(settlement_date, date):
        raise BondEngineError(
            ErrorCode.INVALID_INPUT,
            f"settlement_date must be a datetime.date, got {type(settlement_date).__name__}.",
            fix_hint="Pass a valid datetime.date.",
        )
    if settlement_date < term_sheet.issue_date:
        raise BondEngineError(
            ErrorCode.SETTLEMENT_BEFORE_ISSUE,
            (
                f"settlement_date ({settlement_date.isoformat()}) precedes "
                f"issue_date ({term_sheet.issue_date.isoformat()})."
            ),
            fix_hint="Set settlement_date >= issue_date.",
        )
    if settlement_date > term_sheet.maturity_date:
        raise BondEngineError(
            ErrorCode.SETTLEMENT_AFTER_MATURITY,
            (
                f"settlement_date ({settlement_date.isoformat()}) is after "
                f"maturity_date ({term_sheet.maturity_date.isoformat()})."
            ),
            fix_hint="Set settlement_date <= maturity_date.",
        )


def _accrued_year_fraction(
    period: CouponPeriod,
    settlement_date: date,
    day_count: DayCountConvention,
    frequency: int,
) -> float:
    """Compute accrued day-count fraction from ``period.accrual_start`` to ``settlement_date``."""
    if settlement_date <= period.accrual_start:
        return 0.0
    if day_count == DayCountConvention.ACT_ACT_ICMA:
        clipped: list[ICMAReferenceSubperiod] = []
        for sub in period.icma_subperiods:
            if sub.sub_start >= settlement_date:
                break
            clipped.append(
                ICMAReferenceSubperiod(
                    sub_start=sub.sub_start,
                    sub_end=min(sub.sub_end, settlement_date),
                    ref_start=sub.ref_start,
                    ref_end=sub.ref_end,
                )
            )
        return icma_year_fraction_subperiods(clipped, frequency)
    return year_fraction(period.accrual_start, settlement_date, day_count)


def payment_date_year_fraction(
    settlement_date: date,
    payment_date: date,
    day_count: DayCountConvention,
) -> float:
    """Year fraction from ``settlement_date`` to adjusted ``payment_date``.

    Uses ``day_count`` directly for ACT/365F, ACT/360, 30/360 US, 30E/360, and ACT/ACT ISDA;
    falls back to ACT/365F when ``day_count`` is ACT/ACT ICMA (which requires a single coupon
    reference period and is undefined over arbitrary multi-year spans).
    """
    if payment_date <= settlement_date:
        return 0.0
    effective_dc = (
        DayCountConvention.ACT_365F
        if day_count == DayCountConvention.ACT_ACT_ICMA
        else day_count
    )
    return year_fraction(settlement_date, payment_date, effective_dc)


def build_cash_flows(
    term_sheet: BondTermSheet,
    settlement_date: date,
    schedule: BondSchedule | None = None,
    discount_on_payment_date: bool = False,
    yield_time_basis: YieldTimeBasis = "period_count",
) -> CashFlowSchedule:
    """Compute accrued interest and future discounted-time cash flows for ``settlement_date``.

    Time-to-cashflow convention:
    - Default (``discount_on_payment_date=False``, ``yield_time_basis="period_count"``, Street / ISMA):
      Let ``f`` be coupon frequency per year. For the active period containing ``settlement_date``,
      ``yf_rem = max(0.0, period.day_count_fraction - yf_accrued)``; remaining periods is
      ``yf_rem / period.day_count_fraction`` (regular) or ``f * yf_rem`` (stub/zero-coupon).
      Each subsequent regular period adds ``1.0`` period; each stub adds ``f * dcf``.
      ``time_in_years = time_in_periods / f``.
    - When ``yield_time_basis="day_count"`` (and ``discount_on_payment_date=False``):
      ``time_in_years`` is the year fraction from ``settlement_date`` to each period's
      unadjusted ``accrual_end`` using the bond's day count (``ACT/ACT ICMA`` uses
      period count by definition), and ``time_in_periods = time_in_years * f``.
    - When ``discount_on_payment_date=True``:
      ``time_in_years`` is the year fraction from ``settlement_date`` to each period's
      calendar-adjusted ``payment_date`` (via ``payment_date_year_fraction``), and
      ``time_in_periods = time_in_years * f``. Accrued interest and coupon amounts remain
      computed on UNADJUSTED accrual dates.
    """
    validate_settlement_date(term_sheet, settlement_date)
    y_basis = validate_yield_time_basis(yield_time_basis)
    sched = schedule if schedule is not None else generate_schedule(term_sheet)

    if settlement_date == term_sheet.maturity_date:
        return CashFlowSchedule(
            term_sheet_id=term_sheet.identifier,
            settlement_date=settlement_date,
            accrued_interest=0.0,
            items=(),
            is_matured=True,
        )

    freq = term_sheet.frequency.value
    future_periods = [p for p in sched.periods if p.accrual_end > settlement_date]
    if not future_periods:
        return CashFlowSchedule(
            term_sheet_id=term_sheet.identifier,
            settlement_date=settlement_date,
            accrued_interest=0.0,
            items=(),
            is_matured=True,
        )

    first = future_periods[0]
    yf_accrued = _accrued_year_fraction(first, settlement_date, term_sheet.day_count, freq)
    accrued_interest = first.notional_start * first.coupon_rate * yf_accrued

    is_single_zero_bullet = (
        term_sheet.is_zero_coupon
        and term_sheet.amortization_schedule is None
        and len(sched.periods) == 1
    )

    items: list[CashFlowItem] = []
    cum_periods = 0.0

    for idx, period in enumerate(future_periods):
        if idx == 0:
            yf_rem = max(0.0, period.day_count_fraction - yf_accrued)
            if period.is_stub or is_single_zero_bullet:
                delta_periods = float(freq) * yf_rem
            else:
                delta_periods = yf_rem / period.day_count_fraction if period.day_count_fraction > 0.0 else 0.0
        else:
            if period.is_stub:
                delta_periods = float(freq) * period.day_count_fraction
            else:
                delta_periods = 1.0

        cum_periods += delta_periods
        if discount_on_payment_date:
            time_years = payment_date_year_fraction(
                settlement_date, period.payment_date, term_sheet.day_count
            )
            time_periods = time_years * float(freq)
        elif y_basis == "day_count" and term_sheet.day_count != DayCountConvention.ACT_ACT_ICMA:
            # ICMA defines regular/fractional period times via coupon period ratios.
            time_years = year_fraction(settlement_date, period.accrual_end, term_sheet.day_count)
            time_periods = time_years * float(freq)
        else:
            time_periods = cum_periods
            time_years = cum_periods / float(freq)
        # Amortized cash flows (principal_amount) include redemption premium/discount;
        # remaining notional falls by principal_retired = principal_amount / (redemption_percent / 100).
        coupon_amt = period.notional_start * period.coupon_rate * period.day_count_fraction
        principal_amt = period.principal_payment
        total_amt = coupon_amt + principal_amt

        items.append(
            CashFlowItem(
                period_index=period.index,
                accrual_start=period.accrual_start,
                accrual_end=period.accrual_end,
                payment_date=period.payment_date,
                day_count_fraction=period.day_count_fraction,
                coupon_rate=period.coupon_rate,
                notional_start=period.notional_start,
                coupon_amount=coupon_amt,
                principal_amount=principal_amt,
                total_amount=total_amt,
                is_stub=period.is_stub,
                time_in_periods=time_periods,
                time_in_years=time_years,
                principal_retired=period.principal_retired,
            )
        )

    return CashFlowSchedule(
        term_sheet_id=term_sheet.identifier,
        settlement_date=settlement_date,
        accrued_interest=accrued_interest,
        items=tuple(items),
        is_matured=False,
    )
