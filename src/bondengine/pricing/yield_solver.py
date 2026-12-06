"""Yield-from-price and Z-spread root solvers (Newton-Raphson with bracketed Brent fallback)."""

from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import date
from typing import Callable

from bondengine.domain.errors import BondEngineError, ErrorCode
from bondengine.domain.schedule import BondSchedule
from bondengine.domain.termsheet import BondTermSheet
from bondengine.pricing.cashflows import CashFlowSchedule, YieldTimeBasis, build_cash_flows
from bondengine.pricing.curve import (
    CurveTimeBasis,
    ZeroCurve,
    validate_curve_settlement,
    validate_curve_time_basis,
)
from bondengine.pricing.pricer import (
    Compounding,
    discount_factor_from_yield,
    parse_compounding,
)

_SOLVER_TOL = 1e-12
_SOLVER_ABS_FLOOR = 1e-15
_MAX_NEWTON_ITERS = 50
_MAX_BRENT_ITERS = 200


def compute_price_tolerance(
    target_dirty: float,
    notional: float,
    rel_tol: float = _SOLVER_TOL,
) -> float:
    """Compute relative + tiny-floor price tolerance across sub-unit (1e-3) and large (1e15) faces.

    Uses ``1e-15 + 0.1 * rel_tol * max(abs(target_dirty), abs(notional))``:
    - Sub-unit faces (e.g. ``1e-3``) converge to ``~1e-15`` in price (``~1e-12`` in yield).
    - Standard faces (``1..1000``) converge tightly without 1-day stub drift.
    - Large faces (``1e9..1e15``) scale safely above IEEE-754 float64 ULP quantization.
    """
    scale = max(abs(target_dirty), abs(notional))
    return _SOLVER_ABS_FLOOR + 0.1 * rel_tol * scale


@dataclass(frozen=True)
class YieldSolveResult:
    """Result of solving yield-to-maturity from a target clean or dirty price."""

    yield_value: float
    iterations: int
    method: str
    residual: float
    clean_price: float
    accrued_interest: float
    dirty_price: float


@dataclass(frozen=True)
class ZSpreadResult:
    """Result of solving continuous Z-spread over a zero curve."""

    z_spread: float
    iterations: int
    method: str
    residual: float
    curve_hash: str


def _brent_solve(
    fn: Callable[[float], float],
    a: float,
    b: float,
    fa: float,
    fb: float,
    tol: float = 1e-13,
    max_iter: int = _MAX_BRENT_ITERS,
    price_tol: float | None = None,
) -> tuple[float, int, float]:
    """Deterministic Brent-Dekker bracketed root finder on [a, b] where fa * fb <= 0."""
    if fa == 0.0:
        return a, 0, 0.0
    if fb == 0.0:
        return b, 0, 0.0

    c = a
    fc = fa
    d = b - a
    e = d
    eps = 2.220446049250313e-16

    for it in range(1, max_iter + 1):
        if (fb > 0.0 and fc > 0.0) or (fb < 0.0 and fc < 0.0):
            c = a
            fc = fa
            d = b - a
            e = d

        if abs(fc) < abs(fb):
            a, b, c = b, c, b
            fa, fb, fc = fb, fc, fb

        tol1 = 2.0 * eps * abs(b) + 0.5 * tol
        xm = 0.5 * (c - b)
        p_tol = tol if price_tol is None else price_tol

        if abs(xm) <= tol1 or abs(fb) <= p_tol:
            return b, it, abs(fb)

        if abs(e) >= tol1 and abs(fa) > abs(fb):
            s = fb / fa
            if a == c:
                p = 2.0 * xm * s
                q = 1.0 - s
            else:
                q = fa / fc
                r = fb / fc
                p = s * (2.0 * xm * q * (q - r) - (b - a) * (r - 1.0))
                q = (q - 1.0) * (r - 1.0) * (s - 1.0)
            if p > 0.0:
                q = -q
            p = abs(p)
            min1 = 3.0 * xm * q - abs(tol1 * q)
            min2 = abs(e * q)
            if 2.0 * p < (min1 if min1 < min2 else min2):
                e = d
                d = p / q
            else:
                d = xm
                e = d
        else:
            d = xm
            e = d

        a = b
        fa = fb
        if abs(d) > tol1:
            b = b + d
        else:
            b = b + (tol1 if xm >= 0.0 else -tol1)
        fb = fn(b)

    return b, max_iter, abs(fb)


def _find_bracket(
    fn: Callable[[float], float],
    y_init: float,
    domain_min: float,
) -> tuple[float, float, float, float] | None:
    """Expand a bracket [lo, hi] inside (domain_min, +inf) with fn(lo) * fn(hi) <= 0."""
    # Evaluate around y_init and step left toward domain_min and right toward high yields.
    lo = y_init
    hi = y_init
    f_lo = fn(lo)
    f_hi = f_lo

    if abs(f_lo) == 0.0:
        return lo, hi, f_lo, f_hi

    # Step left if f_lo < 0 (need larger price -> lower yield).
    step = 0.05
    for _ in range(80):
        if f_lo >= 0.0:
            break
        candidate = max(domain_min + 1e-12, lo - step)
        if candidate <= domain_min + 1e-12:
            candidate = domain_min + 0.5 * (lo - domain_min)
        if candidate == lo:
            break
        try:
            f_cand = fn(candidate)
        except OverflowError:
            f_cand = math.inf
        if math.isfinite(f_cand):
            lo = candidate
            f_lo = f_cand
        else:
            # Overflowed (+inf): binary-shrink between candidate and lo to find finite f >= 0.
            bad_left = candidate
            for _ in range(30):
                mid = 0.5 * (bad_left + lo)
                if mid == lo or mid == bad_left:
                    break
                try:
                    f_mid = fn(mid)
                except OverflowError:
                    f_mid = math.inf
                if math.isfinite(f_mid):
                    lo = mid
                    f_lo = f_mid
                    if f_lo >= 0.0:
                        break
                else:
                    bad_left = mid
        step *= 2.0

    # Step right if f_hi > 0 (need smaller price -> higher yield).
    step = 0.05
    for _ in range(80):
        if f_hi <= 0.0:
            break
        candidate = hi + step
        try:
            f_cand = fn(candidate)
        except OverflowError:
            f_cand = -math.inf
        if math.isfinite(f_cand):
            hi = candidate
            f_hi = f_cand
        if candidate > 1e4:
            break
        step *= 2.0

    if math.isfinite(f_lo) and math.isfinite(f_hi) and f_lo * f_hi <= 0.0:
        return lo, hi, f_lo, f_hi
    return None


def _price_and_deriv_yield(
    cf_schedule: CashFlowSchedule,
    y: float,
    frequency: int,
    compounding: Compounding,
) -> tuple[float, float]:
    """Return (dirty_price(y), d_dirty_price/dy)."""
    dirty = 0.0
    deriv = 0.0
    f_float = float(frequency)

    if compounding == Compounding.PERIODIC:
        inv_base = 1.0 / (1.0 + y / f_float)
        for item in cf_schedule.items:
            df = discount_factor_from_yield(
                y, item.time_in_periods, item.time_in_years, frequency, compounding
            )
            pv = item.total_amount * df
            dirty += pv
            deriv += -pv * (item.time_in_periods / f_float) * inv_base
    elif compounding == Compounding.ANNUAL:
        inv_base = 1.0 / (1.0 + y)
        for item in cf_schedule.items:
            df = discount_factor_from_yield(
                y, item.time_in_periods, item.time_in_years, frequency, compounding
            )
            pv = item.total_amount * df
            dirty += pv
            deriv += -pv * item.time_in_years * inv_base
    else:  # CONTINUOUS
        for item in cf_schedule.items:
            df = discount_factor_from_yield(
                y, item.time_in_periods, item.time_in_years, frequency, compounding
            )
            pv = item.total_amount * df
            dirty += pv
            deriv += -pv * item.time_in_years
    return dirty, deriv


def yield_from_price(
    term_sheet: BondTermSheet,
    settlement_date: date,
    price: float,
    is_clean: bool = True,
    compounding: Compounding | str = Compounding.PERIODIC,
    schedule: BondSchedule | None = None,
    initial_guess: float | None = None,
    tol: float = _SOLVER_TOL,
    discount_on_payment_date: bool = False,
    yield_time_basis: YieldTimeBasis = "period_count",
) -> YieldSolveResult:
    """Solve yield-to-maturity from clean or dirty price via Newton-Raphson with Brent fallback.

    Convergence criteria: ``|P(y) - target| <= tol`` (default ``1e-12``) within bounded
    iterations (50 Newton + 200 Brent). Raises ``NO_YIELD_SOLUTION`` if unsolvable.
    """
    if isinstance(price, bool) or not isinstance(price, (int, float)) or not math.isfinite(price):
        raise BondEngineError(
            ErrorCode.INVALID_PRICE,
            f"Target price must be a finite number, got {price!r}.",
        )

    comp = parse_compounding(compounding)
    cf_sched = build_cash_flows(
        term_sheet,
        settlement_date,
        schedule=schedule,
        discount_on_payment_date=discount_on_payment_date,
        yield_time_basis=yield_time_basis,
    )
    if cf_sched.is_matured or not cf_sched.items:
        raise BondEngineError(
            ErrorCode.NO_YIELD_SOLUTION,
            "Cannot solve yield at or after maturity when no future cash flows remain.",
            fix_hint="Use settlement_date strictly before maturity_date.",
        )

    target_dirty = float(price) + (cf_sched.accrued_interest if is_clean else 0.0)
    if target_dirty <= 0.0:
        raise BondEngineError(
            ErrorCode.NO_YIELD_SOLUTION,
            f"Target dirty price ({target_dirty}) must be positive for positive cash flows.",
            fix_hint="Provide a positive price (dirty > 0).",
        )

    freq = term_sheet.frequency.value
    if comp == Compounding.PERIODIC:
        domain_min = -float(freq)
    elif comp == Compounding.ANNUAL:
        domain_min = -1.0
    else:
        domain_min = -50.0  # Safe continuous lower bound (exp(50*T) guard)

    def objective(y_val: float) -> float:
        p_val, _ = _price_and_deriv_yield(cf_sched, y_val, freq, comp)
        return p_val - target_dirty

    if initial_guess is not None and math.isfinite(initial_guess):
        y = max(domain_min + 1e-4, float(initial_guess))
    else:
        y = max(domain_min + 1e-4, term_sheet.coupon_rate if term_sheet.coupon_rate > 0.0 else 0.05)

    # Track best bracket observed during Newton iterations.
    bracket_lo: float | None = None
    bracket_hi: float | None = None
    f_lo: float = 0.0
    f_hi: float = 0.0

    # Relative price tolerance scales with max(|target|, |notional|) plus 1e-15 floor
    eff_tol = compute_price_tolerance(target_dirty, term_sheet.face_value, rel_tol=tol)

    for it in range(1, _MAX_NEWTON_ITERS + 1):
        try:
            p_val, dp_dy = _price_and_deriv_yield(cf_sched, y, freq, comp)
        except OverflowError:
            break
        err = p_val - target_dirty
        if not math.isfinite(err) or not math.isfinite(dp_dy):
            break

        if err >= 0.0 and (bracket_lo is None or y > bracket_lo):
            bracket_lo, f_lo = y, err
        if err <= 0.0 and (bracket_hi is None or y < bracket_hi):
            bracket_hi, f_hi = y, err

        if abs(err) <= eff_tol:
            return YieldSolveResult(
                yield_value=y,
                iterations=it,
                method="newton",
                residual=abs(err),
                clean_price=p_val - cf_sched.accrued_interest,
                accrued_interest=cf_sched.accrued_interest,
                dirty_price=p_val,
            )

        if abs(dp_dy) < 1e-18:
            break

        step = err / dp_dy
        y_next = y - step
        if y_next <= domain_min + 1e-9 or y_next > 1e4 or not math.isfinite(y_next):
            break
        # If step overshoots an existing bracket, fall back to Brent within the established sign-changing bracket.
        if bracket_lo is not None and y_next < bracket_lo:
            break
        if bracket_hi is not None and y_next > bracket_hi:
            break
        if abs(step) <= 1e-14 and abs(err) <= eff_tol:
            y = y_next
            p_val, _ = _price_and_deriv_yield(cf_sched, y, freq, comp)
            return YieldSolveResult(
                yield_value=y,
                iterations=it,
                method="newton",
                residual=abs(p_val - target_dirty),
                clean_price=p_val - cf_sched.accrued_interest,
                accrued_interest=cf_sched.accrued_interest,
                dirty_price=p_val,
            )
        y = y_next

    # Brent fallback
    if bracket_lo is not None and bracket_hi is not None and f_lo * f_hi <= 0.0:
        lo, hi, fa, fb = bracket_lo, bracket_hi, f_lo, f_hi
    else:
        bracket = _find_bracket(objective, y_init=max(domain_min + 1e-4, 0.05), domain_min=domain_min)
        if bracket is None:
            raise BondEngineError(
                ErrorCode.NO_YIELD_SOLUTION,
                f"Unable to bracket a yield solution for target dirty price {target_dirty}.",
                fix_hint="Check that target price is consistent with future cash flows.",
            )
        lo, hi, fa, fb = bracket

    y_root, b_iters, b_res = _brent_solve(
        objective,
        lo,
        hi,
        fa,
        fb,
        tol=min(tol, 1e-13),
        price_tol=eff_tol,
    )
    p_final, _ = _price_and_deriv_yield(cf_sched, y_root, freq, comp)
    final_res = abs(p_final - target_dirty)
    post_tol = max(eff_tol * 100.0, 1e-9 * max(abs(target_dirty), term_sheet.face_value, 1e-3))
    if not math.isfinite(final_res) or final_res > post_tol:
        raise BondEngineError(
            ErrorCode.NO_YIELD_SOLUTION,
            f"Yield solver failed to converge within tolerance {tol}; final residual {final_res}.",
        )
    return YieldSolveResult(
        yield_value=y_root,
        iterations=b_iters,
        method="brent",
        residual=final_res,
        clean_price=p_final - cf_sched.accrued_interest,
        accrued_interest=cf_sched.accrued_interest,
        dirty_price=p_final,
    )


def z_spread(
    term_sheet: BondTermSheet,
    settlement_date: date,
    price: float,
    curve: ZeroCurve,
    is_clean: bool = True,
    schedule: BondSchedule | None = None,
    tol: float = _SOLVER_TOL,
    discount_on_payment_date: bool = False,
    allow_curve_date_mismatch: bool = False,
    time_basis: CurveTimeBasis = "period_count",
) -> ZSpreadResult:
    """Solve constant continuous zero-spread ``z`` over ``curve`` matching target price.

    Definition:
        ``P(z) = sum_i CF_i * curve.discount_factor(t_i) * exp(-z * t_i)``
    """
    if isinstance(price, bool) or not isinstance(price, (int, float)) or not math.isfinite(price):
        raise BondEngineError(
            ErrorCode.INVALID_PRICE,
            f"Target price must be a finite number, got {price!r}.",
        )
    basis = validate_curve_time_basis(time_basis)
    validate_curve_settlement(curve, settlement_date, allow_mismatch=allow_curve_date_mismatch)
    cf_sched = build_cash_flows(
        term_sheet,
        settlement_date,
        schedule=schedule,
        discount_on_payment_date=discount_on_payment_date,
    )
    if cf_sched.is_matured or not cf_sched.items:
        raise BondEngineError(
            ErrorCode.NO_YIELD_SOLUTION,
            "Cannot solve Z-spread at or after maturity when no future cash flows remain.",
        )

    target_dirty = float(price) + (cf_sched.accrued_interest if is_clean else 0.0)
    if target_dirty <= 0.0:
        raise BondEngineError(
            ErrorCode.NO_YIELD_SOLUTION,
            f"Target dirty price ({target_dirty}) must be positive.",
        )

    t_curves = [
        max(0.0, float((item.payment_date - curve.as_of_date).days) / 365.0)
        if basis == "act365f"
        else item.time_in_years
        for item in cf_sched.items
    ]
    base_dfs = [curve.discount_factor(t) for t in t_curves]

    def eval_and_deriv(z_val: float) -> tuple[float, float]:
        dirty = 0.0
        deriv = 0.0
        for item, t, b_df in zip(cf_sched.items, t_curves, base_dfs):
            pv = item.total_amount * b_df * math.exp(-z_val * t)
            dirty += pv
            deriv += -pv * t
        return dirty, deriv

    eff_tol = compute_price_tolerance(target_dirty, term_sheet.face_value, rel_tol=tol)
    z = 0.0
    for it in range(1, _MAX_NEWTON_ITERS + 1):
        try:
            p_val, dp_dz = eval_and_deriv(z)
        except OverflowError:
            break
        err = p_val - target_dirty
        if not math.isfinite(err) or not math.isfinite(dp_dz):
            break
        if abs(err) <= eff_tol:
            return ZSpreadResult(
                z_spread=z,
                iterations=it,
                method="newton",
                residual=abs(err),
                curve_hash=curve.content_hash,
            )
        if abs(dp_dz) < 1e-18:
            break
        z_next = z - err / dp_dz
        if z_next < -5.0 or z_next > 50.0:
            break
        z = z_next

    def obj(z_val: float) -> float:
        p_val, _ = eval_and_deriv(z_val)
        return p_val - target_dirty

    bracket = _find_bracket(obj, y_init=0.0, domain_min=-20.0)
    if bracket is None:
        raise BondEngineError(
            ErrorCode.NO_YIELD_SOLUTION,
            f"Unable to bracket Z-spread for target dirty price {target_dirty}.",
        )
    lo, hi, fa, fb = bracket
    z_root, b_iters, b_res = _brent_solve(obj, lo, hi, fa, fb, tol=min(tol, 1e-13), price_tol=eff_tol)
    p_final, _ = eval_and_deriv(z_root)
    final_res = abs(p_final - target_dirty)
    post_tol = max(eff_tol * 100.0, 1e-9 * max(abs(target_dirty), term_sheet.face_value, 1e-3))
    if not math.isfinite(final_res) or final_res > post_tol:
        raise BondEngineError(
            ErrorCode.NO_YIELD_SOLUTION,
            f"Z-spread solver failed to converge within tolerance {tol}; final residual {final_res}.",
        )
    return ZSpreadResult(
        z_spread=z_root,
        iterations=b_iters,
        method="brent",
        residual=final_res,
        curve_hash=curve.content_hash,
    )
