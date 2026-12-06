"""Backward coupon schedule generator with stub detection, EOM handling, and ICMA reference periods."""

from __future__ import annotations

from bisect import bisect_left, bisect_right
from dataclasses import dataclass
from datetime import date
from typing import Literal

from bondengine.domain.daycount import (
    DayCountConvention,
    ICMAReferenceSubperiod,
    icma_year_fraction_subperiods,
    year_fraction,
)
from bondengine.domain.errors import BondEngineError, ErrorCode
from bondengine.domain.termsheet import BondTermSheet

StubType = Literal["NONE", "SHORT_FIRST", "LONG_FIRST", "SHORT_LAST", "LONG_LAST"]


@dataclass(frozen=True)
class CouponPeriod:
    """Single accrual and payment period of a bond schedule.

    Convention for non-par redemption (``redemption_percent != 100``):
    ``principal_payment`` represents cash paid at redemption/amortization (summing to
    ``face_value * (redemption_percent / 100)``), whereas ``principal_retired`` is the
    par-notional reduction ``principal_payment / (redemption_percent / 100)`` (summing to
    ``face_value``). Coupon accrual always uses remaining par notional.
    """

    index: int
    accrual_start: date
    accrual_end: date
    payment_date: date
    coupon_rate: float
    notional_start: float
    principal_payment: float
    day_count_fraction: float
    is_stub: bool
    stub_type: StubType
    ref_start: date
    ref_end: date
    icma_subperiods: tuple[ICMAReferenceSubperiod, ...]
    principal_retired: float = 0.0


@dataclass(frozen=True)
class BondSchedule:
    """Complete deterministic schedule with separate unadjusted accrual and adjusted payment dates."""

    term_sheet_id: str
    periods: tuple[CouponPeriod, ...]
    unadjusted_dates: tuple[date, ...]
    payment_dates: tuple[date, ...]
    has_stubs: bool


_DAYS_IN_MONTH = (0, 31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31)


def _days_in_month(year: int, month: int) -> int:
    if month == 2 and (year % 4 == 0 and (year % 100 != 0 or year % 400 == 0)):
        return 29
    return _DAYS_IN_MONTH[month]


def _is_end_of_month(d: date) -> bool:
    return d.day == _days_in_month(d.year, d.month)


def _add_months(anchor: date, delta_months: int, eom_active: bool) -> date:
    """Step ``delta_months`` (positive or negative) from ``anchor`` without day-of-month drift."""
    total_months = (anchor.year * 12 + (anchor.month - 1)) + delta_months
    target_year, zero_based_month = divmod(total_months, 12)
    target_month = zero_based_month + 1
    max_day = _days_in_month(target_year, target_month)
    target_day = max_day if eom_active else min(anchor.day, max_day)
    return date(target_year, target_month, target_day)


def _coupon_rate_for_period(term_sheet: BondTermSheet, accrual_start: date) -> float:
    rate = term_sheet.coupon_rate
    if term_sheet.step_up_schedule is not None:
        for step in term_sheet.step_up_schedule:
            if step.effective_date <= accrual_start:
                rate = step.coupon_rate
            else:
                break
    return rate


def _icma_subperiods_backward(
    p_start: date,
    p_end: date,
    months_per_period: int,
    eom_active: bool,
) -> tuple[ICMAReferenceSubperiod, ...]:
    """Build notional ICMA reference periods backward from ``p_end`` covering ``[p_start, p_end]``."""
    subperiods: list[ICMAReferenceSubperiod] = []
    k = 0
    curr_end = p_end
    while curr_end > p_start:
        k += 1
        ref_start = _add_months(p_end, -k * months_per_period, eom_active)
        sub_start = max(p_start, ref_start)
        subperiods.append(
            ICMAReferenceSubperiod(
                sub_start=sub_start,
                sub_end=curr_end,
                ref_start=ref_start,
                ref_end=curr_end,
            )
        )
        curr_end = ref_start
    subperiods.reverse()
    return tuple(subperiods)


def _icma_subperiods_forward(
    p_start: date,
    p_end: date,
    months_per_period: int,
    eom_active: bool,
) -> tuple[ICMAReferenceSubperiod, ...]:
    """Build notional ICMA reference periods forward from ``p_start`` covering ``[p_start, p_end]``."""
    subperiods: list[ICMAReferenceSubperiod] = []
    k = 0
    curr_start = p_start
    while curr_start < p_end:
        k += 1
        ref_end = _add_months(p_start, k * months_per_period, eom_active)
        sub_end = min(p_end, ref_end)
        subperiods.append(
            ICMAReferenceSubperiod(
                sub_start=curr_start,
                sub_end=sub_end,
                ref_start=curr_start,
                ref_end=ref_end,
            )
        )
        curr_start = ref_end
    return tuple(subperiods)


def generate_schedule(
    term_sheet: BondTermSheet,
    compute_payment_dates: bool = True,
) -> BondSchedule:
    """Generate unadjusted accrual periods and calendar-adjusted payment dates backward from maturity.

    Conventions:
    - Coupon grid steps backward from ``last_regular_date`` (if specified) or ``maturity_date``.
    - Stepping uses integer multiples ``-k * (12 // frequency)`` from the anchor date so month-end
      dates (29/30/31 and Feb 28/29) never drift downward across short months.
    - If ``end_of_month`` is True and the anchor date is the last day of its month, all generated
      unadjusted grid dates snap to the end of their respective months.
    - If an amortization payment falls between regular coupon boundaries, the period is split at
      that date while preserving the enclosing period's notional ICMA reference bounds.
    """
    months_per_period = 12 // term_sheet.frequency.value
    issue = term_sheet.issue_date
    maturity = term_sheet.maturity_date

    # Zero-coupon bullet bond: single accrual period from issue to maturity.
    if (
        term_sheet.is_zero_coupon
        and term_sheet.amortization_schedule is None
        and term_sheet.first_coupon_date is None
        and term_sheet.last_regular_date is None
    ):
        eom_active = term_sheet.end_of_month and _is_end_of_month(maturity)
        subperiods = _icma_subperiods_backward(issue, maturity, months_per_period, eom_active)
        if term_sheet.day_count == DayCountConvention.ACT_ACT_ICMA:
            dcf = icma_year_fraction_subperiods(subperiods, term_sheet.frequency.value)
        else:
            dcf = year_fraction(issue, maturity, term_sheet.day_count)
        pay_date = (
            term_sheet.holiday_calendar.adjust(maturity, term_sheet.business_day_convention)
            if compute_payment_dates
            else maturity
        )
        principal = term_sheet.face_value * (term_sheet.redemption_percent / 100.0)
        period = CouponPeriod(
            index=0,
            accrual_start=issue,
            accrual_end=maturity,
            payment_date=pay_date,
            coupon_rate=0.0,
            notional_start=term_sheet.face_value,
            principal_payment=principal,
            day_count_fraction=dcf,
            is_stub=False,
            stub_type="NONE",
            ref_start=subperiods[0].ref_start,
            ref_end=subperiods[-1].ref_end,
            icma_subperiods=subperiods,
            principal_retired=term_sheet.face_value,
        )
        return BondSchedule(
            term_sheet_id=term_sheet.identifier,
            periods=(period,),
            unadjusted_dates=(issue, maturity),
            payment_dates=(pay_date,),
            has_stubs=False,
        )

    anchor = term_sheet.last_regular_date or maturity
    eom_active = term_sheet.end_of_month and _is_end_of_month(anchor)
    stop_boundary = term_sheet.first_coupon_date or issue

    # Backward generation from anchor down to stop_boundary.
    interior_desc: list[date] = []
    k = 1
    while True:
        candidate = _add_months(anchor, -k * months_per_period, eom_active)
        if candidate <= stop_boundary:
            break
        interior_desc.append(candidate)
        k += 1

    boundaries: list[date] = [issue]
    if term_sheet.first_coupon_date is not None and term_sheet.first_coupon_date > issue:
        boundaries.append(term_sheet.first_coupon_date)
    boundaries.extend(reversed(interior_desc))
    if anchor > boundaries[-1]:
        boundaries.append(anchor)
    if maturity > boundaries[-1]:
        boundaries.append(maturity)

    # Track coupon/regular boundaries vs optional off-grid amortization dates.
    grid_dates = list(boundaries)
    has_off_grid_amort = False
    amort_map: dict[date, float] = {}
    if term_sheet.amortization_schedule is not None:
        coupon_grid_set = set(grid_dates)
        for step in term_sheet.amortization_schedule:
            amort_map[step.payment_date] = step.principal_amount
            if step.payment_date not in coupon_grid_set:
                boundaries.append(step.payment_date)
                has_off_grid_amort = True
        if has_off_grid_amort:
            boundaries = sorted(set(boundaries))

    if len(boundaries) < 2 or boundaries[0] != issue or boundaries[-1] != maturity:
        raise BondEngineError(
            ErrorCode.INVALID_SCHEDULE,
            "Generated schedule failed boundary consistency check.",
        )

    # Map each unadjusted boundary interval to coupon period metadata.
    remaining_notional = term_sheet.face_value
    redemption_factor = term_sheet.redemption_percent / 100.0
    bullet_principal = term_sheet.face_value * redemption_factor
    periods: list[CouponPeriod] = []
    has_stubs = False

    dc = term_sheet.day_count
    freq_val = term_sheet.frequency.value
    bdc = term_sheet.business_day_convention
    hol_cal = term_sheet.holiday_calendar
    first_cpn = term_sheet.first_coupon_date
    last_reg = term_sheet.last_regular_date

    for idx in range(len(boundaries) - 1):
        p_start = boundaries[idx]
        p_end = boundaries[idx + 1]

        if not has_off_grid_amort:
            g_start = p_start
            g_end = p_end
        else:
            g_start = grid_dates[bisect_right(grid_dates, p_start) - 1]
            g_end = grid_dates[bisect_left(grid_dates, p_end)]

        stub_type: StubType = "NONE"
        is_stub = False

        # Only periods touching issue, first_coupon_date, or last_regular_date can be stubs.
        if g_start == issue:
            expected_prev = _add_months(g_end, -months_per_period, eom_active)
            if g_start != expected_prev:
                is_stub = True
                stub_type = "SHORT_FIRST" if g_start > expected_prev else "LONG_FIRST"
                if (p_start, p_end) == (g_start, g_end):
                    subperiods = _icma_subperiods_backward(p_start, p_end, months_per_period, eom_active)
                else:
                    full_subs = _icma_subperiods_backward(g_start, g_end, months_per_period, eom_active)
                    subperiods = tuple(
                        ICMAReferenceSubperiod(
                            sub_start=max(p_start, s.sub_start),
                            sub_end=min(p_end, s.sub_end),
                            ref_start=s.ref_start,
                            ref_end=s.ref_end,
                        )
                        for s in full_subs
                        if min(p_end, s.sub_end) > max(p_start, s.sub_start)
                    )
            else:
                subperiods = (
                    ICMAReferenceSubperiod(
                        sub_start=p_start,
                        sub_end=p_end,
                        ref_start=g_start,
                        ref_end=g_end,
                    ),
                )
        elif g_end == maturity and last_reg is not None:
            expected_next = _add_months(g_start, months_per_period, eom_active)
            if g_end != expected_next:
                is_stub = True
                stub_type = "SHORT_LAST" if g_end < expected_next else "LONG_LAST"
                full_subs = _icma_subperiods_forward(g_start, g_end, months_per_period, eom_active)
                subperiods = tuple(
                    ICMAReferenceSubperiod(
                        sub_start=max(p_start, s.sub_start),
                        sub_end=min(p_end, s.sub_end),
                        ref_start=s.ref_start,
                        ref_end=s.ref_end,
                    )
                    for s in full_subs
                    if min(p_end, s.sub_end) > max(p_start, s.sub_start)
                )
            else:
                subperiods = (
                    ICMAReferenceSubperiod(
                        sub_start=p_start,
                        sub_end=p_end,
                        ref_start=g_start,
                        ref_end=g_end,
                    ),
                )
        elif first_cpn is not None and g_start == first_cpn:
            expected_prev = _add_months(g_end, -months_per_period, eom_active)
            if g_start != expected_prev:
                is_stub = True
                stub_type = "SHORT_FIRST" if g_start > expected_prev else "LONG_FIRST"
                full_subs = _icma_subperiods_backward(g_start, g_end, months_per_period, eom_active)
                subperiods = tuple(
                    ICMAReferenceSubperiod(
                        sub_start=max(p_start, s.sub_start),
                        sub_end=min(p_end, s.sub_end),
                        ref_start=s.ref_start,
                        ref_end=s.ref_end,
                    )
                    for s in full_subs
                    if min(p_end, s.sub_end) > max(p_start, s.sub_start)
                )
            else:
                subperiods = (
                    ICMAReferenceSubperiod(
                        sub_start=p_start,
                        sub_end=p_end,
                        ref_start=g_start,
                        ref_end=g_end,
                    ),
                )
        else:
            subperiods = (
                ICMAReferenceSubperiod(
                    sub_start=p_start,
                    sub_end=p_end,
                    ref_start=g_start,
                    ref_end=g_end,
                ),
            )

        if is_stub:
            has_stubs = True

        if dc == DayCountConvention.ACT_ACT_ICMA:
            dcf = icma_year_fraction_subperiods(subperiods, freq_val)
        else:
            dcf = year_fraction(p_start, p_end, dc)

        pay_date = hol_cal.adjust(p_end, bdc) if compute_payment_dates else p_end
        c_rate = _coupon_rate_for_period(term_sheet, p_start)

        if amort_map:
            principal_pay = amort_map.get(p_end, 0.0)
        else:
            principal_pay = bullet_principal if p_end == maturity else 0.0
        # Amortization steps specify cash paid including redemption uplift/discount;
        # par notional retired is cash paid divided by (redemption_percent / 100).
        principal_ret = principal_pay / redemption_factor if principal_pay > 0.0 else 0.0

        periods.append(
            CouponPeriod(
                index=idx,
                accrual_start=p_start,
                accrual_end=p_end,
                payment_date=pay_date,
                coupon_rate=c_rate,
                notional_start=remaining_notional,
                principal_payment=principal_pay,
                day_count_fraction=dcf,
                is_stub=is_stub,
                stub_type=stub_type,
                ref_start=subperiods[0].ref_start,
                ref_end=subperiods[-1].ref_end,
                icma_subperiods=subperiods,
                principal_retired=principal_ret,
            )
        )
        remaining_notional = max(0.0, remaining_notional - principal_ret)

    return BondSchedule(
        term_sheet_id=term_sheet.identifier,
        periods=tuple(periods),
        unadjusted_dates=tuple(boundaries),
        payment_dates=tuple(p.payment_date for p in periods),
        has_stubs=has_stubs,
    )
