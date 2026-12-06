"""Independent 50-digit Decimal cash-flow schedule and pricing verification oracle.

This module implements date generation, business-day adjustments, all 6 day-count
conventions (ISDA 2006 / ICMA Rule 251), step-up coupons, non-par amortization,
and yield/curve discounting directly from convention definitions using only stdlib
``calendar``, ``datetime``, and ``decimal.Decimal``. It intentionally imports NO
schedule, day-count, calendar, or cash-flow logic from production pricing code.
"""

from __future__ import annotations

import calendar as std_calendar
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from decimal import Decimal, localcontext
import math
from typing import Any, Literal, Sequence

from bondengine.domain.errors import BondEngineError, ErrorCode
from bondengine.domain.termsheet import BondTermSheet
from bondengine.pricing.curve import CurveInterpolation, ZeroCurve

_DZERO = Decimal(0)
_DONE = Decimal(1)
_D100 = Decimal(100)
_D360 = Decimal(360)
_D365 = Decimal(365)
_D366 = Decimal(366)


@dataclass(frozen=True)
class DecimalPriceResult:
    """High-precision Decimal pricing result used as independent verification oracle."""

    clean_price: Decimal
    accrued_interest: Decimal
    dirty_price: Decimal


@dataclass(frozen=True)
class OracleCashFlow:
    """Single cash-flow item constructed independently by the Decimal oracle."""

    period_index: int
    accrual_start: date
    accrual_end: date
    payment_date: date
    notional_start: Decimal
    coupon_rate: Decimal
    day_count_fraction: Decimal
    coupon_amount: Decimal
    principal_payment: Decimal
    principal_retired: Decimal
    total_amount: Decimal
    time_in_periods: Decimal
    time_in_years: Decimal


@dataclass(frozen=True)
class OracleCashFlowSchedule:
    """Complete independent cash-flow schedule in 50-digit Decimal."""

    accrued_interest: Decimal
    items: tuple[OracleCashFlow, ...]
    is_matured: bool


def _dec(val: float | int | str | Decimal) -> Decimal:
    """Convert exact float/int/str/Decimal into Decimal preserving exact IEEE-754 float value."""
    if isinstance(val, Decimal):
        return val
    return Decimal(repr(val)) if isinstance(val, float) else Decimal(val)


def _norm_enum_str(value: Any) -> str:
    return value.value if hasattr(value, "value") else str(value)


def _parse_compounding_str(value: Any) -> str:
    norm = _norm_enum_str(value).strip().lower()
    if norm in ("periodic", "street", "semiannual", "semi"):
        return "periodic"
    if norm in ("annual", "ann"):
        return "annual"
    if norm in ("continuous", "cont"):
        return "continuous"
    raise BondEngineError(
        ErrorCode.INVALID_INPUT,
        f"Unsupported compounding convention: {value!r}.",
        fix_hint="Use 'periodic', 'annual', or 'continuous'.",
    )


def _parse_curve_time_basis(value: str) -> Literal["period_count", "act365f"]:
    if not isinstance(value, str):
        raise BondEngineError(
            ErrorCode.INVALID_CURVE,
            f"time_basis must be a string, got {type(value).__name__}.",
        )
    norm = value.strip().lower()
    if norm in ("period_count", "act365f"):
        return norm  # type: ignore[return-value]
    raise BondEngineError(
        ErrorCode.INVALID_CURVE,
        f"Unsupported curve time_basis: {value!r}.",
    )


def _parse_yield_time_basis(value: str) -> Literal["period_count", "day_count"]:
    if not isinstance(value, str):
        raise BondEngineError(
            ErrorCode.INVALID_INPUT,
            f"yield_time_basis must be a string, got {type(value).__name__}.",
        )
    norm = value.strip().lower()
    if norm in ("period_count", "day_count"):
        return norm  # type: ignore[return-value]
    raise BondEngineError(
        ErrorCode.INVALID_INPUT,
        f"Unsupported yield_time_basis: {value!r}.",
    )


def _validate_settlement(ts: BondTermSheet, settlement_date: date) -> None:
    if isinstance(settlement_date, datetime) or not isinstance(settlement_date, date):
        raise BondEngineError(
            ErrorCode.INVALID_INPUT,
            f"settlement_date must be a datetime.date, got {type(settlement_date).__name__}.",
        )
    if settlement_date < ts.issue_date:
        raise BondEngineError(
            ErrorCode.SETTLEMENT_BEFORE_ISSUE,
            f"settlement_date ({settlement_date.isoformat()}) precedes issue_date ({ts.issue_date.isoformat()}).",
        )
    if settlement_date > ts.maturity_date:
        raise BondEngineError(
            ErrorCode.SETTLEMENT_AFTER_MATURITY,
            f"settlement_date ({settlement_date.isoformat()}) is after maturity_date ({ts.maturity_date.isoformat()}).",
        )


def _oracle_days_in_month(year: int, month: int) -> int:
    return std_calendar.monthrange(year, month)[1]


def _oracle_is_eom(d: date) -> bool:
    return d.day == _oracle_days_in_month(d.year, d.month)


def _oracle_add_months(anchor: date, delta_months: int, eom_active: bool) -> date:
    total = (anchor.year * 12 + (anchor.month - 1)) + delta_months
    year, zero_month = divmod(total, 12)
    month = zero_month + 1
    max_day = _oracle_days_in_month(year, month)
    day = max_day if eom_active else min(anchor.day, max_day)
    return date(year, month, day)


def _oracle_adjust_date(
    d: date,
    bdc: str,
    holidays: frozenset[date],
    weekend_days: frozenset[int],
) -> date:
    if bdc == "Unadjusted":
        return d

    def is_bday(x: date) -> bool:
        return x.weekday() not in weekend_days and x not in holidays

    if is_bday(d):
        return d

    if bdc == "Following":
        cur = d + timedelta(days=1)
        while not is_bday(cur):
            cur += timedelta(days=1)
        return cur

    if bdc == "Preceding":
        cur = d - timedelta(days=1)
        while not is_bday(cur):
            cur -= timedelta(days=1)
        return cur

    if bdc == "Modified Following":
        cur = d + timedelta(days=1)
        while not is_bday(cur):
            cur += timedelta(days=1)
        if cur.month != d.month:
            cur = d - timedelta(days=1)
            while not is_bday(cur):
                cur -= timedelta(days=1)
        return cur

    raise BondEngineError(
        ErrorCode.INVALID_BUSINESS_DAY_CONVENTION,
        f"Unsupported business-day convention in oracle: {bdc!r}.",
    )


def _oracle_year_fraction_non_icma(start: date, end: date, dc: str) -> Decimal:
    """Compute exact 50-digit Decimal day-count fraction from convention definitions."""
    if end == start:
        return _DZERO
    if end < start:
        raise BondEngineError(
            ErrorCode.INVALID_DATE_ORDER,
            f"Oracle end date {end.isoformat()} precedes start date {start.isoformat()}.",
        )
    if dc == "ACT/365F":
        return Decimal((end - start).days) / _D365
    if dc == "ACT/360":
        return Decimal((end - start).days) / _D360
    if dc == "30/360 US":
        d1, m1, y1 = start.day, start.month, start.year
        d2, m2, y2 = end.day, end.month, end.year
        if d1 == 31:
            d1 = 30
        if d2 == 31 and d1 == 30:
            d2 = 30
        num = 360 * (y2 - y1) + 30 * (m2 - m1) + (d2 - d1)
        return Decimal(num) / _D360
    if dc == "30E/360":
        d1, m1, y1 = start.day, start.month, start.year
        d2, m2, y2 = end.day, end.month, end.year
        if d1 == 31:
            d1 = 30
        if d2 == 31:
            d2 = 30
        num = 360 * (y2 - y1) + 30 * (m2 - m1) + (d2 - d1)
        return Decimal(num) / _D360
    if dc == "ACT/ACT ISDA":
        total = _DZERO
        for yr in range(start.year, end.year + 1):
            seg_start = start if yr == start.year else date(yr, 1, 1)
            seg_end = end if yr == end.year else date(yr + 1, 1, 1)
            if seg_end > seg_start:
                denom = _D366 if std_calendar.isleap(yr) else _D365
                total += Decimal((seg_end - seg_start).days) / denom
        return total
    raise BondEngineError(
        ErrorCode.UNSUPPORTED_DAYCOUNT,
        f"Unsupported day-count convention in oracle: {dc!r}.",
    )


def _oracle_icma_subperiods_backward(
    p_start: date,
    p_end: date,
    months_per_period: int,
    eom_active: bool,
) -> list[tuple[date, date, date, date]]:
    subs: list[tuple[date, date, date, date]] = []
    k = 0
    curr_end = p_end
    while curr_end > p_start:
        k += 1
        ref_start = _oracle_add_months(p_end, -k * months_per_period, eom_active)
        sub_start = max(p_start, ref_start)
        subs.append((sub_start, curr_end, ref_start, curr_end))
        curr_end = ref_start
    subs.reverse()
    return subs


def _oracle_icma_subperiods_forward(
    p_start: date,
    p_end: date,
    months_per_period: int,
    eom_active: bool,
) -> list[tuple[date, date, date, date]]:
    subs: list[tuple[date, date, date, date]] = []
    k = 0
    curr_start = p_start
    while curr_start < p_end:
        k += 1
        ref_end = _oracle_add_months(p_start, k * months_per_period, eom_active)
        sub_end = min(p_end, ref_end)
        subs.append((curr_start, sub_end, curr_start, ref_end))
        curr_start = ref_end
    return subs


def _oracle_icma_dcf(subs: Sequence[tuple[date, date, date, date]], freq: int) -> Decimal:
    total = _DZERO
    d_freq = Decimal(freq)
    for sub_start, sub_end, ref_start, ref_end in subs:
        if sub_end > sub_start:
            ref_days = (ref_end - ref_start).days
            total += Decimal((sub_end - sub_start).days) / (d_freq * Decimal(ref_days))
    return total


def oracle_build_cash_flows(
    term_sheet: BondTermSheet,
    settlement_date: date,
    discount_on_payment_date: bool = False,
    yield_time_basis: Literal["period_count", "day_count"] = "period_count",
) -> OracleCashFlowSchedule:
    """Build future cash flows, accrued interest, and times completely independently in Decimal."""
    _validate_settlement(term_sheet, settlement_date)
    y_basis = _parse_yield_time_basis(yield_time_basis)

    if settlement_date == term_sheet.maturity_date:
        return OracleCashFlowSchedule(accrued_interest=_DZERO, items=(), is_matured=True)

    with localcontext() as ctx:
        ctx.prec = 50
        freq = int(term_sheet.frequency.value)
        d_freq = Decimal(freq)
        months_per_period = 12 // freq
        dc = _norm_enum_str(term_sheet.day_count)
        bdc = _norm_enum_str(term_sheet.business_day_convention)
        holidays = term_sheet.holiday_calendar.holidays
        weekend_days = term_sheet.holiday_calendar.weekend_days

        d_face = _dec(term_sheet.face_value)
        d_redemption_factor = _dec(term_sheet.redemption_percent) / _D100
        d_bullet_principal = d_face * d_redemption_factor

        issue = term_sheet.issue_date
        maturity = term_sheet.maturity_date

        # Generate unadjusted period metadata: (p_start, p_end, c_rate, dcf, principal_pay, principal_ret, is_stub, subs)
        raw_periods: list[
            tuple[
                date,
                date,
                Decimal,
                Decimal,
                Decimal,
                Decimal,
                bool,
                list[tuple[date, date, date, date]],
            ]
        ] = []

        is_single_zero_bullet = (
            term_sheet.is_zero_coupon
            and term_sheet.amortization_schedule is None
            and term_sheet.first_coupon_date is None
            and term_sheet.last_regular_date is None
        )

        if is_single_zero_bullet:
            eom_active = term_sheet.end_of_month and _oracle_is_eom(maturity)
            subs = _oracle_icma_subperiods_backward(issue, maturity, months_per_period, eom_active)
            dcf = (
                _oracle_icma_dcf(subs, freq)
                if dc == "ACT/ACT ICMA"
                else _oracle_year_fraction_non_icma(issue, maturity, dc)
            )
            raw_periods.append(
                (issue, maturity, _DZERO, dcf, d_bullet_principal, d_face, False, subs)
            )
        else:
            anchor = term_sheet.last_regular_date or maturity
            eom_active = term_sheet.end_of_month and _oracle_is_eom(anchor)
            stop_boundary = term_sheet.first_coupon_date or issue

            interior_desc: list[date] = []
            k = 1
            while True:
                cand = _oracle_add_months(anchor, -k * months_per_period, eom_active)
                if cand <= stop_boundary:
                    break
                interior_desc.append(cand)
                k += 1

            boundaries: list[date] = [issue]
            if term_sheet.first_coupon_date is not None and term_sheet.first_coupon_date > issue:
                boundaries.append(term_sheet.first_coupon_date)
            boundaries.extend(reversed(interior_desc))
            if anchor > boundaries[-1]:
                boundaries.append(anchor)
            if maturity > boundaries[-1]:
                boundaries.append(maturity)

            grid_dates = list(boundaries)
            amort_map: dict[date, Decimal] = {}
            has_off_grid_amort = False
            if term_sheet.amortization_schedule is not None:
                grid_set = set(grid_dates)
                for step in term_sheet.amortization_schedule:
                    amort_map[step.payment_date] = _dec(step.principal_amount)
                    if step.payment_date not in grid_set:
                        boundaries.append(step.payment_date)
                        has_off_grid_amort = True
                if has_off_grid_amort:
                    boundaries = sorted(set(boundaries))

            def _enclosing_grid(p_start: date, p_end: date) -> tuple[date, date]:
                if not has_off_grid_amort:
                    return p_start, p_end
                g_s = grid_dates[0]
                for g in grid_dates:
                    if g <= p_start:
                        g_s = g
                    else:
                        break
                g_e = grid_dates[-1]
                for g in grid_dates:
                    if g >= p_end:
                        g_e = g
                        break
                return g_s, g_e

            first_cpn = term_sheet.first_coupon_date
            last_reg = term_sheet.last_regular_date
            for i in range(len(boundaries) - 1):
                p_s = boundaries[i]
                p_e = boundaries[i + 1]
                g_s, g_e = _enclosing_grid(p_s, p_e)
                is_stub = False
                subs: list[tuple[date, date, date, date]]

                if g_s == issue:
                    exp_prev = _oracle_add_months(g_e, -months_per_period, eom_active)
                    if g_s != exp_prev:
                        is_stub = True
                        full_subs = _oracle_icma_subperiods_backward(g_s, g_e, months_per_period, eom_active)
                        subs = [
                            (max(p_s, s0), min(p_e, s1), r0, r1)
                            for s0, s1, r0, r1 in full_subs
                            if min(p_e, s1) > max(p_s, s0)
                        ]
                    else:
                        subs = [(p_s, p_e, g_s, g_e)]
                elif g_e == maturity and last_reg is not None:
                    exp_next = _oracle_add_months(g_s, months_per_period, eom_active)
                    if g_e != exp_next:
                        is_stub = True
                        full_subs = _oracle_icma_subperiods_forward(g_s, g_e, months_per_period, eom_active)
                        subs = [
                            (max(p_s, s0), min(p_e, s1), r0, r1)
                            for s0, s1, r0, r1 in full_subs
                            if min(p_e, s1) > max(p_s, s0)
                        ]
                    else:
                        subs = [(p_s, p_e, g_s, g_e)]
                elif first_cpn is not None and g_s == first_cpn:
                    exp_prev = _oracle_add_months(g_e, -months_per_period, eom_active)
                    if g_s != exp_prev:
                        is_stub = True
                        full_subs = _oracle_icma_subperiods_backward(g_s, g_e, months_per_period, eom_active)
                        subs = [
                            (max(p_s, s0), min(p_e, s1), r0, r1)
                            for s0, s1, r0, r1 in full_subs
                            if min(p_e, s1) > max(p_s, s0)
                        ]
                    else:
                        subs = [(p_s, p_e, g_s, g_e)]
                else:
                    subs = [(p_s, p_e, g_s, g_e)]

                dcf = (
                    _oracle_icma_dcf(subs, freq)
                    if dc == "ACT/ACT ICMA"
                    else _oracle_year_fraction_non_icma(p_s, p_e, dc)
                )

                c_rate = _dec(term_sheet.coupon_rate)
                if term_sheet.step_up_schedule is not None:
                    for s_up in term_sheet.step_up_schedule:
                        if s_up.effective_date <= p_s:
                            c_rate = _dec(s_up.coupon_rate)
                        else:
                            break

                if amort_map:
                    p_pay = amort_map.get(p_e, _DZERO)
                else:
                    p_pay = d_bullet_principal if p_e == maturity else _DZERO
                p_ret = p_pay / d_redemption_factor if p_pay > _DZERO else _DZERO
                raw_periods.append((p_s, p_e, c_rate, dcf, p_pay, p_ret, is_stub, subs))

        remaining_notional = d_face
        cum_periods = _DZERO
        accrued_interest = _DZERO
        items: list[OracleCashFlow] = []
        first_future = True

        for idx, (p_s, p_e, c_rate, dcf, p_pay, p_ret, is_stub, subs) in enumerate(raw_periods):
            notional_start = remaining_notional
            remaining_notional = max(_DZERO, remaining_notional - p_ret)
            if p_e <= settlement_date:
                continue

            if first_future:
                first_future = False
                if settlement_date <= p_s:
                    yf_acc = _DZERO
                elif dc == "ACT/ACT ICMA":
                    clipped = [
                        (s0, min(s1, settlement_date), r0, r1)
                        for s0, s1, r0, r1 in subs
                        if s0 < settlement_date
                    ]
                    yf_acc = _oracle_icma_dcf(clipped, freq)
                else:
                    yf_acc = _oracle_year_fraction_non_icma(p_s, settlement_date, dc)

                accrued_interest = notional_start * c_rate * yf_acc
                yf_rem = max(_DZERO, dcf - yf_acc)
                if is_stub or is_single_zero_bullet:
                    delta_p = d_freq * yf_rem
                else:
                    delta_p = yf_rem / dcf if dcf > _DZERO else _DZERO
            else:
                delta_p = d_freq * dcf if is_stub else _DONE

            cum_periods += delta_p
            pay_date = _oracle_adjust_date(p_e, bdc, holidays, weekend_days)
            if discount_on_payment_date:
                if pay_date <= settlement_date:
                    t_yr = _DZERO
                else:
                    eff_dc = "ACT/365F" if dc == "ACT/ACT ICMA" else dc
                    t_yr = _oracle_year_fraction_non_icma(settlement_date, pay_date, eff_dc)
                t_per = t_yr * d_freq
            elif y_basis == "day_count" and dc != "ACT/ACT ICMA":
                t_yr = _oracle_year_fraction_non_icma(settlement_date, p_e, dc)
                t_per = t_yr * d_freq
            else:
                t_per = cum_periods
                t_yr = cum_periods / d_freq

            cpn_amt = notional_start * c_rate * dcf
            tot_amt = cpn_amt + p_pay
            items.append(
                OracleCashFlow(
                    period_index=idx,
                    accrual_start=p_s,
                    accrual_end=p_e,
                    payment_date=pay_date,
                    notional_start=notional_start,
                    coupon_rate=c_rate,
                    day_count_fraction=dcf,
                    coupon_amount=cpn_amt,
                    principal_payment=p_pay,
                    principal_retired=p_ret,
                    total_amount=tot_amt,
                    time_in_periods=t_per,
                    time_in_years=t_yr,
                )
            )

        return OracleCashFlowSchedule(
            accrued_interest=accrued_interest,
            items=tuple(items),
            is_matured=not items,
        )


def decimal_price_from_yield(
    term_sheet: BondTermSheet,
    settlement_date: date,
    y: float,
    compounding: Any = "periodic",
    schedule: Any | None = None,  # kept for signature compat; intentionally ignored for independence
    discount_on_payment_date: bool = False,
    yield_time_basis: Literal["period_count", "day_count"] = "period_count",
) -> DecimalPriceResult:
    """Independent Decimal implementation (prec=50) of price-from-yield."""
    del schedule
    comp = _parse_compounding_str(compounding)
    if isinstance(y, bool) or not isinstance(y, (int, float)) or not math.isfinite(float(y)):
        raise BondEngineError(ErrorCode.INVALID_YIELD, f"Yield must be finite, got {y!r}.")
    yf = float(y)
    freq = int(term_sheet.frequency.value)
    if comp == "periodic" and yf <= -float(freq):
        raise BondEngineError(ErrorCode.INVALID_YIELD, f"Periodic yield must satisfy y > -{freq}.")
    if comp == "annual" and yf <= -1.0:
        raise BondEngineError(ErrorCode.INVALID_YIELD, "Annual yield must satisfy y > -1.0.")

    cf_sched = oracle_build_cash_flows(
        term_sheet,
        settlement_date,
        discount_on_payment_date=discount_on_payment_date,
        yield_time_basis=yield_time_basis,
    )
    if cf_sched.is_matured or not cf_sched.items:
        return DecimalPriceResult(clean_price=_DZERO, accrued_interest=_DZERO, dirty_price=_DZERO)

    with localcontext() as ctx:
        ctx.prec = 50
        d_y = _dec(yf)
        d_freq = Decimal(freq)
        dirty = _DZERO
        for item in cf_sched.items:
            if d_y == 0:
                df = _DONE
            elif comp == "periodic":
                df = (-item.time_in_periods * (_DONE + d_y / d_freq).ln()).exp()
            elif comp == "annual":
                df = (-item.time_in_years * (_DONE + d_y).ln()).exp()
            else:
                df = (-d_y * item.time_in_years).exp()
            dirty += item.total_amount * df

        d_acc = cf_sched.accrued_interest
        return DecimalPriceResult(clean_price=dirty - d_acc, accrued_interest=d_acc, dirty_price=dirty)


def _decimal_curve_df(curve: ZeroCurve, t_years: Decimal) -> Decimal:
    """Evaluate ZeroCurve discount factor independently in 50-digit Decimal arithmetic."""
    if t_years == 0:
        return _DONE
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
    schedule: Any | None = None,  # kept for signature compat; intentionally ignored for independence
    discount_on_payment_date: bool = False,
    allow_curve_date_mismatch: bool = False,
    time_basis: Literal["period_count", "act365f"] = "period_count",
) -> DecimalPriceResult:
    """Independent Decimal implementation (prec=50) of curve pricing with Z-spread."""
    del schedule
    basis = _parse_curve_time_basis(time_basis)
    if not allow_curve_date_mismatch and settlement_date != curve.as_of_date:
        raise BondEngineError(
            ErrorCode.INVALID_CURVE,
            f"settlement_date ({settlement_date.isoformat()}) does not match curve.as_of_date ({curve.as_of_date.isoformat()}).",
        )
    if isinstance(spread, bool) or not isinstance(spread, (int, float)) or not math.isfinite(float(spread)):
        raise BondEngineError(ErrorCode.INVALID_INPUT, f"spread must be finite, got {spread!r}.")

    cf_sched = oracle_build_cash_flows(
        term_sheet,
        settlement_date,
        discount_on_payment_date=discount_on_payment_date,
    )
    if cf_sched.is_matured or not cf_sched.items:
        return DecimalPriceResult(clean_price=_DZERO, accrued_interest=_DZERO, dirty_price=_DZERO)

    with localcontext() as ctx:
        ctx.prec = 50
        d_spread = _dec(float(spread))
        dirty = _DZERO
        for item in cf_sched.items:
            if basis == "act365f":
                days = max(0, (item.payment_date - curve.as_of_date).days)
                d_ty = Decimal(days) / _D365
            else:
                d_ty = item.time_in_years
            df = _decimal_curve_df(curve, d_ty)
            if d_spread != 0:
                df *= (-d_spread * d_ty).exp()
            dirty += item.total_amount * df

        d_acc = cf_sched.accrued_interest
        return DecimalPriceResult(clean_price=dirty - d_acc, accrued_interest=d_acc, dirty_price=dirty)
