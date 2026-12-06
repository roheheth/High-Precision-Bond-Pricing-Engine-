"""Vectorized NumPy batch pricing and yield-solving engine with per-row error isolation."""

from __future__ import annotations

from bisect import bisect_left, bisect_right
import hashlib
import math
import struct
import time
from dataclasses import dataclass
from datetime import date
from typing import Any, Sequence

import numpy as np

from bondengine.domain.daycount import (
    DayCountConvention,
    ICMAReferenceSubperiod,
    icma_year_fraction_subperiods,
    year_fraction,
)
from bondengine.domain.errors import BondEngineError, ErrorCode
from bondengine.domain.schedule import (
    _add_months,
    _coupon_rate_for_period,
    _icma_subperiods_backward,
    _icma_subperiods_forward,
    _is_end_of_month,
)
from bondengine.domain.termsheet import BondTermSheet, parse_term_sheet
from bondengine.pricing.cashflows import (
    YieldTimeBasis,
    payment_date_year_fraction,
    validate_settlement_date,
    validate_yield_time_basis,
)
from bondengine.pricing.curve import (
    CurveInterpolation,
    CurveTimeBasis,
    ZeroCurve,
    validate_curve_settlement,
    validate_curve_time_basis,
)
from bondengine.pricing.pricer import (
    Compounding,
    RoundingMode,
    parse_compounding,
    round_price,
    validate_yield_for_compounding,
)
from bondengine.pricing.yield_solver import yield_from_price

_COMP_CODE = {
    Compounding.PERIODIC: 0,
    Compounding.ANNUAL: 1,
    Compounding.CONTINUOUS: 2,
}


@dataclass(frozen=True)
class BatchBondRequest:
    """Single row input for batch pricing or yield solving."""

    row_index: int
    term_sheet: BondTermSheet | dict[str, Any]
    settlement_date: date | str
    yield_value: float | None = None
    target_price: float | None = None
    is_clean_price: bool = True
    compounding: Compounding | str = Compounding.PERIODIC
    rounding: RoundingMode = RoundingMode.HALF_UP
    discount_on_payment_date: bool = False
    yield_time_basis: YieldTimeBasis | str = "period_count"
    pre_error: dict[str, Any] | None = None


@dataclass(frozen=True)
class BatchRowResult:
    """Per-row output preserving exact input order and isolating row errors."""

    row_index: int
    identifier: str
    status: str  # "ok" or "error"
    clean_price: float | None = None
    accrued_interest: float | None = None
    dirty_price: float | None = None
    clean_price_rounded: float | None = None
    accrued_interest_rounded: float | None = None
    dirty_price_rounded: float | None = None
    yield_value: float | None = None
    macaulay_duration: float | None = None
    modified_duration: float | None = None
    convexity: float | None = None
    dv01_per_100_face: float | None = None
    solver_method: str | None = None
    solver_iterations: int | None = None
    curve_hash: str | None = None
    time_basis: str | None = None
    error: dict[str, Any] | None = None


@dataclass(frozen=True)
class BatchResult:
    """Complete batch execution result with throughput telemetry and portable canonical hash.

    Attributes:
        output_hash: Portable canonical SHA-256 hash over rounded prices (4 dp) and 1e-9 quantized
            risk/yield metrics (invariant across CPU SIMD dispatch levels).
        raw_hash: Optional machine-dependent diagnostic SHA-256 hash over raw IEEE-754 float64 bits.
    """

    total_rows: int
    succeeded: int
    failed: int
    elapsed_seconds: float
    bonds_per_second: float
    output_hash: str
    results: tuple[BatchRowResult, ...]
    raw_hash: str = ""


def _parse_settlement_date(val: date | str) -> date:
    from bondengine.domain.termsheet import _strict_date

    return _strict_date(val, "settlement_date")


def _hash_quantized_float(hasher: Any, value: float | None, scale: float) -> None:
    """Encode an optional float quantized onto a decimal integer grid to avoid IEEE LSB drift."""
    if value is None:
        hasher.update(b"\x00")
        return
    scaled = float(np.rint(float(value) * scale))
    if math.isfinite(scaled) and abs(scaled) < 9.0e18:
        q = int(np.int64(scaled))
        hasher.update(b"\x01" + struct.pack("<q", q))
    else:
        hasher.update(b"\x02" + f"{float(value):.9e}".encode("ascii"))


def _compute_batch_output_hash(rows: Sequence[BatchRowResult]) -> str:
    """Compute a portable canonical SHA-256 hash across runs, OSes, and CPU SIMD levels.

    Uses already-rounded 4-dp quoted price fields and 1e-9 integer-quantized metrics
    (never raw IEEE-754 float bytes).
    """
    hasher = hashlib.sha256()
    hasher.update(struct.pack("<I", len(rows)))
    for row in rows:
        hasher.update(struct.pack("<I", row.row_index))
        hasher.update(row.identifier.encode("utf-8"))
        hasher.update(b"\x00")
        hasher.update(row.status.encode("ascii"))
        hasher.update(b"\x00")
        if row.status == "ok":
            for price_val in (
                row.clean_price_rounded,
                row.accrued_interest_rounded,
                row.dirty_price_rounded,
            ):
                _hash_quantized_float(hasher, price_val, 10_000.0)
            for metric_val in (
                row.yield_value,
                row.macaulay_duration,
                row.modified_duration,
                row.convexity,
                row.dv01_per_100_face,
            ):
                _hash_quantized_float(hasher, metric_val, 1_000_000_000.0)
            if row.curve_hash is not None:
                hasher.update(row.curve_hash.encode("ascii"))
            if row.time_basis is not None:
                hasher.update(b"\x03" + row.time_basis.encode("ascii"))
        else:
            code = str((row.error or {}).get("code", ""))
            msg = str((row.error or {}).get("message", ""))
            hasher.update(code.encode("utf-8") + b"\x00" + msg.encode("utf-8"))
        hasher.update(b"\xff")
    return hasher.hexdigest()


def _compute_raw_batch_output_hash(rows: Sequence[BatchRowResult]) -> str:
    """Compute a machine-dependent diagnostic SHA-256 hash over raw IEEE-754 float64 bytes."""
    hasher = hashlib.sha256()
    hasher.update(struct.pack("<I", len(rows)))
    for row in rows:
        hasher.update(struct.pack("<I", row.row_index))
        hasher.update(row.identifier.encode("utf-8"))
        hasher.update(b"\x00")
        hasher.update(row.status.encode("ascii"))
        hasher.update(b"\x00")
        if row.status == "ok":
            vals = (
                row.clean_price,
                row.accrued_interest,
                row.dirty_price,
                row.yield_value,
                row.macaulay_duration,
                row.modified_duration,
                row.convexity,
                row.dv01_per_100_face,
            )
            for v in vals:
                if v is None:
                    hasher.update(b"\x00")
                else:
                    hasher.update(b"\x01" + struct.pack("<d", float(v)))
            if row.curve_hash is not None:
                hasher.update(row.curve_hash.encode("ascii"))
        else:
            code = str((row.error or {}).get("code", ""))
            msg = str((row.error or {}).get("message", ""))
            hasher.update(code.encode("utf-8") + b"\x00" + msg.encode("utf-8"))
        hasher.update(b"\xff")
    return hasher.hexdigest()


def _vectorized_yield_dfs(
    cf_t_periods: np.ndarray,
    cf_t_years: np.ndarray,
    cf_bond_idx: np.ndarray,
    yields: np.ndarray,
    freqs: np.ndarray,
    comp_codes: np.ndarray,
) -> np.ndarray:
    """Vectorized discount factor computation across flat CSR cash-flow arrays."""
    y_cf = yields[cf_bond_idx]
    f_cf = freqs[cf_bond_idx]
    c_cf = comp_codes[cf_bond_idx]

    log_df = np.zeros(cf_t_periods.shape[0], dtype=np.float64)

    mask_per = (c_cf == 0) & (y_cf != 0.0)
    if np.any(mask_per):
        log_df[mask_per] = -cf_t_periods[mask_per] * np.log1p(y_cf[mask_per] / f_cf[mask_per])

    mask_ann = (c_cf == 1) & (y_cf != 0.0)
    if np.any(mask_ann):
        log_df[mask_ann] = -cf_t_years[mask_ann] * np.log1p(y_cf[mask_ann])

    mask_cont = (c_cf == 2) & (y_cf != 0.0)
    if np.any(mask_cont):
        log_df[mask_cont] = -y_cf[mask_cont] * cf_t_years[mask_cont]

    return np.exp(log_df)


def _vectorized_curve_dfs(cf_t_years: np.ndarray, curve: ZeroCurve) -> np.ndarray:
    """Vectorized discount factor interpolation over ``ZeroCurve``."""
    tenors = np.asarray(curve.tenors, dtype=np.float64)
    rates = np.asarray(curve.zero_rates, dtype=np.float64)
    t = cf_t_years

    if curve.interpolation == CurveInterpolation.LINEAR_ZERO:
        r_interp = np.interp(t, tenors, rates)
        dfs = np.where(t <= 0.0, 1.0, np.exp(-r_interp * t))
        return dfs

    # LOG_LINEAR_DF: interpolate log(DF) linearly inside [tenors[0], tenors[-1]], flat zero rate outside
    log_df_knots = -rates * tenors
    log_df_interp = np.interp(t, tenors, log_df_knots)
    log_df = np.where(
        t <= 0.0,
        0.0,
        np.where(
            t < tenors[0],
            -rates[0] * t,
            np.where(t > tenors[-1], -rates[-1] * t, log_df_interp),
        ),
    )
    return np.exp(log_df)


def _vectorized_price_and_risk(
    cf_amounts: np.ndarray,
    cf_t_periods: np.ndarray,
    cf_t_years: np.ndarray,
    cf_bond_idx: np.ndarray,
    row_starts: np.ndarray,
    yields: np.ndarray,
    freqs: np.ndarray,
    comp_codes: np.ndarray,
    accrued: np.ndarray,
    faces: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute dirty, clean, Macaulay dur, Modified dur, convexity, and DV01 in pure NumPy."""
    dfs = _vectorized_yield_dfs(cf_t_periods, cf_t_years, cf_bond_idx, yields, freqs, comp_codes)
    pvs = cf_amounts * dfs
    dirty = np.add.reduceat(pvs, row_starts)
    clean = dirty - accrued

    weighted_t = np.add.reduceat(cf_t_years * pvs, row_starts)
    mac_dur = weighted_t / dirty

    denom = np.where(
        comp_codes == 0,
        1.0 + yields / freqs,
        np.where(comp_codes == 1, 1.0 + yields, 1.0),
    )
    mod_dur = mac_dur / denom

    c_cf = comp_codes[cf_bond_idx]
    f_cf = freqs[cf_bond_idx]
    t2_factor = np.where(
        c_cf == 0,
        cf_t_years + 1.0 / f_cf,
        np.where(c_cf == 1, cf_t_years + 1.0, cf_t_years),
    )
    weighted_t2 = np.add.reduceat(cf_t_years * t2_factor * pvs, row_starts)
    convexity = weighted_t2 / (dirty * denom * denom)
    dv01_per_100 = (mod_dur * dirty * 1e-4) / (faces / 100.0)
    return dirty, clean, mac_dur, mod_dur, convexity, dv01_per_100


def _vectorized_newton_yields(
    cf_amounts: np.ndarray,
    cf_t_periods: np.ndarray,
    cf_t_years: np.ndarray,
    cf_bond_idx: np.ndarray,
    row_starts: np.ndarray,
    target_dirty: np.ndarray,
    init_yields: np.ndarray,
    freqs: np.ndarray,
    comp_codes: np.ndarray,
    tol: float = 1e-12,
    max_iter: int = 35,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Vectorized Newton-Raphson across all yield-solve bonds; returns (y, converged_mask, iters)."""
    n = target_dirty.shape[0]
    y = init_yields.copy()
    converged = np.zeros(n, dtype=bool)
    iters = np.zeros(n, dtype=np.int32)

    domain_min = np.where(comp_codes == 0, -freqs, np.where(comp_codes == 1, -1.0, -50.0))
    c_cf = comp_codes[cf_bond_idx]
    f_cf = freqs[cf_bond_idx]

    for it in range(1, max_iter + 1):
        dfs = _vectorized_yield_dfs(cf_t_periods, cf_t_years, cf_bond_idx, y, freqs, comp_codes)
        pvs = cf_amounts * dfs
        dirty = np.add.reduceat(pvs, row_starts)
        err = dirty - target_dirty

        eff_tol = tol * np.maximum(1.0, target_dirty)
        newly_conv = (~converged) & np.isfinite(err) & (np.abs(err) <= eff_tol)
        converged |= newly_conv
        iters[newly_conv] = it
        if np.all(converged):
            break

        y_cf = y[cf_bond_idx]
        deriv_factor = np.where(
            c_cf == 0,
            -(cf_t_periods / f_cf) / (1.0 + y_cf / f_cf),
            np.where(c_cf == 1, -cf_t_years / (1.0 + y_cf), -cf_t_years),
        )
        dp_dy = np.add.reduceat(pvs * deriv_factor, row_starts)

        active = ~converged
        valid_step = active & np.isfinite(dp_dy) & (np.abs(dp_dy) > 1e-18)
        y_next = np.where(valid_step, y - err / np.where(valid_step, dp_dy, 1.0), y)
        in_domain = valid_step & np.isfinite(y_next) & (y_next > domain_min + 1e-9) & (y_next < 1e4)
        y = np.where(in_domain, y_next, y)

    return y, converged, iters


def _extract_bond_cf_arrays(
    ts: BondTermSheet,
    settle: date,
    discount_on_payment_date: bool = False,
    curve_as_of_date: date | None = None,
    curve_time_basis: CurveTimeBasis = "period_count",
    yield_time_basis: YieldTimeBasis = "period_count",
) -> tuple[bool, float, list[float], list[float], list[float]]:
    """Fast zero-dataclass cash-flow extraction matching generate_schedule + build_cash_flows.

    Returns ``(is_matured, accrued_interest, amounts, time_in_periods, time_in_years)``.
    """
    validate_settlement_date(ts, settle)
    maturity = ts.maturity_date
    if settle == maturity:
        return True, 0.0, [], [], []

    issue = ts.issue_date
    freq = ts.frequency.value
    f_float = float(freq)
    months_per_period = 12 // freq
    dc = ts.day_count

    # Zero-coupon bullet fast path
    if (
        ts.is_zero_coupon
        and ts.amortization_schedule is None
        and ts.first_coupon_date is None
        and ts.last_regular_date is None
    ):
        eom_active = ts.end_of_month and _is_end_of_month(maturity)
        if dc == DayCountConvention.ACT_ACT_ICMA:
            subs = _icma_subperiods_backward(issue, maturity, months_per_period, eom_active)
            dcf = icma_year_fraction_subperiods(subs, freq)
            if settle <= issue:
                yf_acc = 0.0
            else:
                clipped = [
                    ICMAReferenceSubperiod(
                        sub_start=s.sub_start,
                        sub_end=min(s.sub_end, settle),
                        ref_start=s.ref_start,
                        ref_end=s.ref_end,
                    )
                    for s in subs
                    if s.sub_start < settle
                ]
                yf_acc = icma_year_fraction_subperiods(clipped, freq)
        else:
            dcf = year_fraction(issue, maturity, dc)
            yf_acc = year_fraction(issue, settle, dc) if settle > issue else 0.0

        yf_rem = max(0.0, dcf - yf_acc)
        pay_date = (
            ts.holiday_calendar.adjust(maturity, ts.business_day_convention)
            if (discount_on_payment_date or (curve_as_of_date is not None and curve_time_basis == "act365f"))
            else maturity
        )
        if discount_on_payment_date:
            t_yr = payment_date_year_fraction(settle, pay_date, dc)
            t_per = t_yr * f_float
        elif yield_time_basis == "day_count" and dc != DayCountConvention.ACT_ACT_ICMA:
            t_yr = year_fraction(settle, maturity, dc)
            t_per = t_yr * f_float
        else:
            t_per = f_float * yf_rem
            t_yr = t_per / f_float
        if curve_as_of_date is not None and curve_time_basis == "act365f":
            t_yr = max(0.0, (pay_date - curve_as_of_date).days / 365.0)
        principal = ts.face_value * (ts.redemption_percent / 100.0)
        return False, 0.0, [principal], [t_per], [t_yr]

    anchor = ts.last_regular_date or maturity
    eom_active = ts.end_of_month and _is_end_of_month(anchor)
    stop_boundary = ts.first_coupon_date or issue

    interior_desc: list[date] = []
    k = 1
    while True:
        candidate = _add_months(anchor, -k * months_per_period, eom_active)
        if candidate <= stop_boundary:
            break
        interior_desc.append(candidate)
        k += 1

    boundaries: list[date] = [issue]
    if ts.first_coupon_date is not None and ts.first_coupon_date > issue:
        boundaries.append(ts.first_coupon_date)
    boundaries.extend(reversed(interior_desc))
    if anchor > boundaries[-1]:
        boundaries.append(anchor)
    if maturity > boundaries[-1]:
        boundaries.append(maturity)

    grid_dates = list(boundaries)
    has_off_grid_amort = False
    amort_map: dict[date, float] = {}
    if ts.amortization_schedule is not None:
        coupon_grid_set = set(grid_dates)
        for step in ts.amortization_schedule:
            amort_map[step.payment_date] = step.principal_amount
            if step.payment_date not in coupon_grid_set:
                boundaries.append(step.payment_date)
                has_off_grid_amort = True
        if has_off_grid_amort:
            boundaries = sorted(set(boundaries))

    remaining_notional = ts.face_value
    redemption_factor = ts.redemption_percent / 100.0
    bullet_principal = ts.face_value * redemption_factor
    first_cpn = ts.first_coupon_date
    last_reg = ts.last_regular_date
    has_step_up = ts.step_up_schedule is not None

    accrued_interest = 0.0
    cum_periods = 0.0
    amounts: list[float] = []
    t_periods_list: list[float] = []
    t_years_list: list[float] = []
    is_first_future = True

    for idx in range(len(boundaries) - 1):
        p_start = boundaries[idx]
        p_end = boundaries[idx + 1]
        principal_pay = amort_map.get(p_end, 0.0) if amort_map else (bullet_principal if p_end == maturity else 0.0)

        if p_end <= settle:
            remaining_notional = max(0.0, remaining_notional - principal_pay / redemption_factor)
            continue

        if not has_off_grid_amort:
            g_start, g_end = p_start, p_end
        else:
            g_start = grid_dates[bisect_right(grid_dates, p_start) - 1]
            g_end = grid_dates[bisect_left(grid_dates, p_end)]

        is_stub = False
        subperiods: tuple[ICMAReferenceSubperiod, ...] | None = None

        if g_start == issue:
            expected_prev = _add_months(g_end, -months_per_period, eom_active)
            if g_start != expected_prev:
                is_stub = True
                if dc == DayCountConvention.ACT_ACT_ICMA:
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
        elif g_end == maturity and last_reg is not None:
            expected_next = _add_months(g_start, months_per_period, eom_active)
            if g_end != expected_next:
                is_stub = True
                if dc == DayCountConvention.ACT_ACT_ICMA:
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
        elif first_cpn is not None and g_start == first_cpn:
            expected_prev = _add_months(g_end, -months_per_period, eom_active)
            if g_start != expected_prev:
                is_stub = True
                if dc == DayCountConvention.ACT_ACT_ICMA:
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

        if dc == DayCountConvention.ACT_ACT_ICMA:
            if subperiods is None:
                subperiods = (
                    ICMAReferenceSubperiod(
                        sub_start=p_start,
                        sub_end=p_end,
                        ref_start=g_start,
                        ref_end=g_end,
                    ),
                )
            dcf = icma_year_fraction_subperiods(subperiods, freq)
        else:
            dcf = year_fraction(p_start, p_end, dc)

        c_rate = _coupon_rate_for_period(ts, p_start) if has_step_up else ts.coupon_rate

        if is_first_future:
            is_first_future = False
            if settle <= p_start:
                yf_acc = 0.0
            elif dc == DayCountConvention.ACT_ACT_ICMA:
                assert subperiods is not None
                clipped = [
                    ICMAReferenceSubperiod(
                        sub_start=s.sub_start,
                        sub_end=min(s.sub_end, settle),
                        ref_start=s.ref_start,
                        ref_end=s.ref_end,
                    )
                    for s in subperiods
                    if s.sub_start < settle
                ]
                yf_acc = icma_year_fraction_subperiods(clipped, freq)
            else:
                yf_acc = year_fraction(p_start, settle, dc)

            accrued_interest = remaining_notional * c_rate * yf_acc
            yf_rem = max(0.0, dcf - yf_acc)
            if is_stub:
                delta_p = f_float * yf_rem
            else:
                delta_p = yf_rem / dcf if dcf > 0.0 else 0.0
        else:
            delta_p = f_float * dcf if is_stub else 1.0

        cum_periods += delta_p
        amounts.append(remaining_notional * c_rate * dcf + principal_pay)
        pay_date = (
            ts.holiday_calendar.adjust(p_end, ts.business_day_convention)
            if (discount_on_payment_date or (curve_as_of_date is not None and curve_time_basis == "act365f"))
            else p_end
        )
        if discount_on_payment_date:
            t_yr = payment_date_year_fraction(settle, pay_date, dc)
            t_per = t_yr * f_float
        elif yield_time_basis == "day_count" and dc != DayCountConvention.ACT_ACT_ICMA:
            t_yr = year_fraction(settle, p_end, dc)
            t_per = t_yr * f_float
        else:
            t_per = cum_periods
            t_yr = cum_periods / f_float
        if curve_as_of_date is not None and curve_time_basis == "act365f":
            t_yr = max(0.0, (pay_date - curve_as_of_date).days / 365.0)
        t_periods_list.append(t_per)
        t_years_list.append(t_yr)
        remaining_notional = max(0.0, remaining_notional - principal_pay / redemption_factor)

    return not amounts, accrued_interest, amounts, t_periods_list, t_years_list


def run_batch(
    requests: Sequence[BatchBondRequest],
    curve: ZeroCurve | None = None,
    max_batch_size: int = 250_000,
    allow_curve_date_mismatch: bool = False,
    time_basis: CurveTimeBasis | str = "period_count",
) -> BatchResult:
    """Price or solve yields for a batch of bonds in vectorized NumPy while preserving order.

    - Invalid rows are isolated into typed error records and never abort the batch.
    - No Python per-cash-flow loops occur in the discounting, risk, or Newton-Raphson hot paths.
    """
    t0 = time.perf_counter()
    resolved_basis: CurveTimeBasis = validate_curve_time_basis(time_basis) if curve is not None else "period_count"
    n_total = len(requests)
    if n_total > max_batch_size:
        raise BondEngineError(
            ErrorCode.BATCH_SIZE_LIMIT_EXCEEDED,
            f"Batch size {n_total} exceeds maximum allowed limit {max_batch_size}.",
            fix_hint=f"Split batch into chunks of at most {max_batch_size} rows.",
        )

    row_outputs: list[BatchRowResult | None] = [None] * n_total

    # Per-valid-bond buffers partitioned by mode: yield pricing, curve pricing, yield solving
    prepared_yield: list[tuple[int, BondTermSheet, date, float, float, Compounding, RoundingMode]] = []
    y_amounts: list[float] = []
    y_tp: list[float] = []
    y_ty: list[float] = []
    y_counts: list[int] = []

    prepared_curve: list[tuple[int, BondTermSheet, date, float, RoundingMode]] = []
    c_amounts: list[float] = []
    c_tp: list[float] = []
    c_ty: list[float] = []
    c_counts: list[int] = []

    prepared_solve: list[tuple[int, BondTermSheet, date, float, float, bool, Compounding, RoundingMode]] = []
    s_amounts: list[float] = []
    s_tp: list[float] = []
    s_ty: list[float] = []
    s_counts: list[int] = []

    cf_cache: dict[tuple[Any, ...], tuple[bool, float, list[float], list[float], list[float]]] = {}

    for pos, req in enumerate(requests):
        fallback_id = (
            req.term_sheet.identifier
            if isinstance(req.term_sheet, BondTermSheet)
            else str(req.term_sheet.get("identifier", f"ROW-{pos}"))
            if isinstance(req.term_sheet, dict)
            else f"ROW-{pos}"
        )
        if req.pre_error is not None:
            row_outputs[pos] = BatchRowResult(
                row_index=req.row_index,
                identifier=fallback_id,
                status="error",
                error=req.pre_error,
            )
            continue
        try:
            ts = (
                req.term_sheet
                if isinstance(req.term_sheet, BondTermSheet)
                else parse_term_sheet(req.term_sheet)
            )
            settle = _parse_settlement_date(req.settlement_date)
            comp = parse_compounding(req.compounding)
            req_y_basis = validate_yield_time_basis(req.yield_time_basis)
            is_curve_row = curve is not None and req.yield_value is None and req.target_price is None
            if is_curve_row and curve is not None:
                validate_curve_settlement(curve, settle, allow_mismatch=allow_curve_date_mismatch)
            uses_pay_date = req.discount_on_payment_date or (is_curve_row and resolved_basis == "act365f")

            cf_key = (
                ts.face_value,
                ts.coupon_rate,
                ts.frequency,
                ts.day_count,
                ts.issue_date,
                ts.maturity_date,
                ts.first_coupon_date,
                ts.last_regular_date,
                ts.end_of_month,
                ts.redemption_percent,
                ts.step_up_schedule,
                ts.amortization_schedule,
                settle,
                req.discount_on_payment_date,
                req_y_basis,
                resolved_basis if is_curve_row else "period_count",
                curve.as_of_date if (is_curve_row and curve is not None and resolved_basis == "act365f") else None,
                ts.business_day_convention if uses_pay_date else None,
                ts.holiday_calendar.holidays if uses_pay_date else None,
                ts.holiday_calendar.weekend_days if uses_pay_date else None,
            )
            cached = cf_cache.get(cf_key)
            if cached is None:
                cached = _extract_bond_cf_arrays(
                    ts,
                    settle,
                    discount_on_payment_date=req.discount_on_payment_date,
                    curve_as_of_date=curve.as_of_date if (is_curve_row and curve is not None) else None,
                    curve_time_basis=resolved_basis if is_curve_row else "period_count",
                    yield_time_basis=req_y_basis,
                )
                cf_cache[cf_key] = cached
            is_matured, acc_val, amts, tps, tys = cached

            if is_curve_row and curve is not None:
                if is_matured or not amts:
                    row_outputs[pos] = BatchRowResult(
                        row_index=req.row_index,
                        identifier=ts.identifier,
                        status="ok",
                        clean_price=0.0,
                        accrued_interest=0.0,
                        dirty_price=0.0,
                        clean_price_rounded=0.0,
                        accrued_interest_rounded=0.0,
                        dirty_price_rounded=0.0,
                        curve_hash=curve.content_hash,
                        time_basis=resolved_basis,
                    )
                else:
                    prepared_curve.append((pos, ts, settle, acc_val, req.rounding))
                    c_amounts.extend(amts)
                    c_tp.extend(tps)
                    c_ty.extend(tys)
                    c_counts.append(len(amts))
            elif req.target_price is not None:
                if isinstance(req.target_price, bool) or not math.isfinite(req.target_price):
                    raise BondEngineError(
                        ErrorCode.INVALID_PRICE,
                        f"target_price must be finite, got {req.target_price!r}.",
                    )
                if is_matured or not amts:
                    raise BondEngineError(
                        ErrorCode.NO_YIELD_SOLUTION,
                        "Cannot solve yield at maturity with zero future cash flows.",
                    )
                dirty_target = float(req.target_price) + (acc_val if req.is_clean_price else 0.0)
                if dirty_target <= 0.0:
                    raise BondEngineError(
                        ErrorCode.NO_YIELD_SOLUTION,
                        f"Target dirty price ({dirty_target}) must be positive.",
                    )
                prepared_solve.append(
                    (pos, ts, settle, acc_val, float(req.target_price), req.is_clean_price, comp, req.rounding)
                )
                s_amounts.extend(amts)
                s_tp.extend(tps)
                s_ty.extend(tys)
                s_counts.append(len(amts))
            elif req.yield_value is not None:
                yf = validate_yield_for_compounding(req.yield_value, ts.frequency.value, comp)
                if is_matured or not amts:
                    row_outputs[pos] = BatchRowResult(
                        row_index=req.row_index,
                        identifier=ts.identifier,
                        status="ok",
                        clean_price=0.0,
                        accrued_interest=0.0,
                        dirty_price=0.0,
                        clean_price_rounded=0.0,
                        accrued_interest_rounded=0.0,
                        dirty_price_rounded=0.0,
                        yield_value=yf,
                    )
                else:
                    prepared_yield.append((pos, ts, settle, acc_val, yf, comp, req.rounding))
                    y_amounts.extend(amts)
                    y_tp.extend(tps)
                    y_ty.extend(tys)
                    y_counts.append(len(amts))
            else:
                raise BondEngineError(
                    ErrorCode.INVALID_INPUT,
                    "Row must supply either yield_value, target_price, or a batch curve.",
                )
        except BondEngineError as exc:
            row_outputs[pos] = BatchRowResult(
                row_index=req.row_index,
                identifier=fallback_id,
                status="error",
                error=exc.to_dict(),
            )
        except Exception as exc:  # pragma: no cover - defensive error isolation
            err = BondEngineError(ErrorCode.INVALID_INPUT, f"Unexpected batch row error: {exc}")
            row_outputs[pos] = BatchRowResult(
                row_index=req.row_index,
                identifier=fallback_id,
                status="error",
                error=err.to_dict(),
            )

    # 1. Execute vectorized yield pricing
    if prepared_yield:
        _run_yield_price_kernel(
            prepared_yield, y_amounts, y_tp, y_ty, y_counts, requests, row_outputs
        )

    # 2. Execute vectorized curve pricing
    if prepared_curve and curve is not None:
        _run_curve_price_kernel(
            prepared_curve,
            c_amounts,
            c_tp,
            c_ty,
            c_counts,
            curve,
            resolved_basis,
            requests,
            row_outputs,
        )

    # 3. Execute vectorized yield solving (with Brent fallback for non-converged rows)
    if prepared_solve:
        _run_yield_solve_kernel(
            prepared_solve, s_amounts, s_tp, s_ty, s_counts, requests, row_outputs
        )

    final_rows = tuple(r for r in row_outputs if r is not None)
    elapsed = time.perf_counter() - t0
    succeeded = sum(1 for r in final_rows if r.status == "ok")
    failed = len(final_rows) - succeeded
    bps = float(n_total) / elapsed if elapsed > 0.0 else float("inf")
    out_hash = _compute_batch_output_hash(final_rows)
    raw_hash = _compute_raw_batch_output_hash(final_rows)

    return BatchResult(
        total_rows=n_total,
        succeeded=succeeded,
        failed=failed,
        elapsed_seconds=elapsed,
        bonds_per_second=bps,
        output_hash=out_hash,
        results=final_rows,
        raw_hash=raw_hash,
    )


def _pack_flat_csr(
    amounts: list[float],
    t_periods: list[float],
    t_years: list[float],
    counts_list: list[int],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Convert pre-flattened cash-flow buffers into CSR NumPy arrays."""
    counts = np.asarray(counts_list, dtype=np.int64)
    row_starts = np.empty(counts.shape[0], dtype=np.int64)
    row_starts[0] = 0
    if counts.shape[0] > 1:
        np.cumsum(counts[:-1], out=row_starts[1:])

    cf_amounts = np.asarray(amounts, dtype=np.float64)
    cf_t_periods = np.asarray(t_periods, dtype=np.float64)
    cf_t_years = np.asarray(t_years, dtype=np.float64)
    cf_bond_idx = np.repeat(np.arange(counts.shape[0], dtype=np.int64), counts)
    return cf_amounts, cf_t_periods, cf_t_years, cf_bond_idx, row_starts


def _run_yield_price_kernel(
    prepared: list[tuple[int, BondTermSheet, date, float, float, Compounding, RoundingMode]],
    amounts: list[float],
    t_periods: list[float],
    t_years: list[float],
    counts: list[int],
    requests: Sequence[BatchBondRequest],
    row_outputs: list[BatchRowResult | None],
) -> None:
    cf_amounts, cf_t_periods, cf_t_years, cf_bond_idx, row_starts = _pack_flat_csr(
        amounts, t_periods, t_years, counts
    )
    n = len(prepared)
    yields = np.fromiter((p[4] for p in prepared), dtype=np.float64, count=n)
    freqs = np.fromiter((float(p[1].frequency.value) for p in prepared), dtype=np.float64, count=n)
    comp_codes = np.fromiter((_COMP_CODE[p[5]] for p in prepared), dtype=np.int8, count=n)
    accrued = np.fromiter((p[3] for p in prepared), dtype=np.float64, count=n)
    faces = np.fromiter((p[1].face_value for p in prepared), dtype=np.float64, count=n)

    dirty, clean, mac_dur, mod_dur, convexity, dv01 = _vectorized_price_and_risk(
        cf_amounts,
        cf_t_periods,
        cf_t_years,
        cf_bond_idx,
        row_starts,
        yields,
        freqs,
        comp_codes,
        accrued,
        faces,
    )

    for i, (pos, ts, _, acc_val, yf, _, rounding) in enumerate(prepared):
        c_val = float(clean[i])
        d_val = float(dirty[i])
        row_outputs[pos] = BatchRowResult(
            row_index=requests[pos].row_index,
            identifier=ts.identifier,
            status="ok",
            clean_price=c_val,
            accrued_interest=acc_val,
            dirty_price=d_val,
            clean_price_rounded=round_price(c_val, 4, rounding),
            accrued_interest_rounded=round_price(acc_val, 4, rounding),
            dirty_price_rounded=round_price(d_val, 4, rounding),
            yield_value=yf,
            macaulay_duration=float(mac_dur[i]),
            modified_duration=float(mod_dur[i]),
            convexity=float(convexity[i]),
            dv01_per_100_face=float(dv01[i]),
        )


def _run_curve_price_kernel(
    prepared: list[tuple[int, BondTermSheet, date, float, RoundingMode]],
    amounts: list[float],
    t_periods: list[float],
    t_years: list[float],
    counts: list[int],
    curve: ZeroCurve,
    time_basis: CurveTimeBasis,
    requests: Sequence[BatchBondRequest],
    row_outputs: list[BatchRowResult | None],
) -> None:
    cf_amounts, _, cf_t_years, _, row_starts = _pack_flat_csr(amounts, t_periods, t_years, counts)
    dfs = _vectorized_curve_dfs(cf_t_years, curve)
    pvs = cf_amounts * dfs
    dirty = np.add.reduceat(pvs, row_starts)
    n = len(prepared)
    accrued = np.fromiter((p[3] for p in prepared), dtype=np.float64, count=n)
    clean = dirty - accrued

    for i, (pos, ts, _, acc_val, rounding) in enumerate(prepared):
        c_val = float(clean[i])
        d_val = float(dirty[i])
        row_outputs[pos] = BatchRowResult(
            row_index=requests[pos].row_index,
            identifier=ts.identifier,
            status="ok",
            clean_price=c_val,
            accrued_interest=acc_val,
            dirty_price=d_val,
            clean_price_rounded=round_price(c_val, 4, rounding),
            accrued_interest_rounded=round_price(acc_val, 4, rounding),
            dirty_price_rounded=round_price(d_val, 4, rounding),
            curve_hash=curve.content_hash,
            time_basis=time_basis,
        )


def _run_yield_solve_kernel(
    prepared: list[tuple[int, BondTermSheet, date, float, float, bool, Compounding, RoundingMode]],
    amounts: list[float],
    t_periods: list[float],
    t_years: list[float],
    counts: list[int],
    requests: Sequence[BatchBondRequest],
    row_outputs: list[BatchRowResult | None],
) -> None:
    cf_amounts, cf_t_periods, cf_t_years, cf_bond_idx, row_starts = _pack_flat_csr(
        amounts, t_periods, t_years, counts
    )
    n = len(prepared)
    accrued = np.fromiter((p[3] for p in prepared), dtype=np.float64, count=n)
    target_dirty = np.fromiter(
        (p[4] + (p[3] if p[5] else 0.0) for p in prepared),
        dtype=np.float64,
        count=n,
    )
    freqs = np.fromiter((float(p[1].frequency.value) for p in prepared), dtype=np.float64, count=n)
    comp_codes = np.fromiter((_COMP_CODE[p[6]] for p in prepared), dtype=np.int8, count=n)
    faces = np.fromiter((p[1].face_value for p in prepared), dtype=np.float64, count=n)
    init_y = np.fromiter(
        (p[1].coupon_rate if p[1].coupon_rate > 0.0 else 0.05 for p in prepared),
        dtype=np.float64,
        count=n,
    )

    solved_y, conv_mask, iters = _vectorized_newton_yields(
        cf_amounts,
        cf_t_periods,
        cf_t_years,
        cf_bond_idx,
        row_starts,
        target_dirty,
        init_y,
        freqs,
        comp_codes,
    )

    methods = ["newton"] * n
    iter_counts = iters.tolist()

    for i, ok in enumerate(conv_mask):
        if ok:
            continue
        pos, ts, settle, _, t_price, is_clean, comp, _ = prepared[i]
        try:
            res = yield_from_price(
                ts,
                settle,
                t_price,
                is_clean=is_clean,
                compounding=comp,
                discount_on_payment_date=requests[pos].discount_on_payment_date,
                yield_time_basis=validate_yield_time_basis(requests[pos].yield_time_basis),
            )
            solved_y[i] = res.yield_value
            methods[i] = res.method
            iter_counts[i] = res.iterations
            conv_mask[i] = True
        except BondEngineError as exc:
            row_outputs[pos] = BatchRowResult(
                row_index=requests[pos].row_index,
                identifier=ts.identifier,
                status="error",
                error=exc.to_dict(),
            )

    dirty, clean, mac_dur, mod_dur, convexity, dv01 = _vectorized_price_and_risk(
        cf_amounts,
        cf_t_periods,
        cf_t_years,
        cf_bond_idx,
        row_starts,
        np.where(conv_mask, solved_y, 0.05),
        freqs,
        comp_codes,
        accrued,
        faces,
    )

    for i, (pos, ts, _, acc_val, _, _, _, rounding) in enumerate(prepared):
        if not conv_mask[i]:
            continue
        c_val = float(clean[i])
        d_val = float(dirty[i])
        row_outputs[pos] = BatchRowResult(
            row_index=requests[pos].row_index,
            identifier=ts.identifier,
            status="ok",
            clean_price=c_val,
            accrued_interest=acc_val,
            dirty_price=d_val,
            clean_price_rounded=round_price(c_val, 4, rounding),
            accrued_interest_rounded=round_price(acc_val, 4, rounding),
            dirty_price_rounded=round_price(d_val, 4, rounding),
            yield_value=float(solved_y[i]),
            macaulay_duration=float(mac_dur[i]),
            modified_duration=float(mod_dur[i]),
            convexity=float(convexity[i]),
            dv01_per_100_face=float(dv01[i]),
            solver_method=methods[i],
            solver_iterations=int(iter_counts[i]),
        )
