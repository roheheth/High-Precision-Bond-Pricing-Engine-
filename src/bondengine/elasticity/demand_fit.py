"""Log-log OLS demand elasticity fitting with seeded bootstrap confidence intervals."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Sequence

import numpy as np

from bondengine.domain.errors import BondEngineError, ErrorCode

MIN_RECOMMENDED_N = 30
ESTIMATOR_NAME = "log_log_ols"
DEFAULT_LIMITATIONS: tuple[str, ...] = (
    "Associational OLS fit on price and quantity only; no instrumental variables or cost/liquidity shifters.",
    "Potential price-quantity endogeneity (simultaneity or omitted dealer/credit shocks) may bias epsilon.",
    "Revenue band assumes constant elasticity locally around the anchor price; do not extrapolate out of support.",
)


@dataclass(frozen=True)
class DemandElasticityResult:
    """Estimated constant-elasticity demand curve ``log Q = a + epsilon * log P``."""

    n_observations: int
    intercept_a: float
    epsilon: float
    r_squared: float
    ci_level: float
    ci_low: float
    ci_high: float
    seed: int
    n_bootstrap: int
    regime: str
    suggested_price_band: tuple[float, float]
    recommendation_rationale: str
    assumptions: tuple[str, ...]
    estimator: str = ESTIMATOR_NAME
    low_confidence: bool = False
    warnings: tuple[str, ...] = ()
    limitations: tuple[str, ...] = DEFAULT_LIMITATIONS
    anchor_price: float = 0.0
    anchor_source: str = "sample_median_illustrative"
    revenue_band_formula: str = ""


def fit_demand_elasticity(
    prices: Sequence[float],
    quantities: Sequence[float],
    seed: int = 42,
    n_bootstrap: int = 1000,
    ci_level: float = 0.95,
    reference_price: float | None = None,
) -> DemandElasticityResult:
    """Fit ``log Q = a + epsilon * log P`` by OLS and estimate bootstrap CI with seeded RNG.

    Conventions & CI-Based Regime + Formulaic Revenue Band:
    - Revenue ``R(P) = P * Q(P) = exp(a) * P^(1 + epsilon)``, so local revenue elasticity is ``1 + epsilon``.
    - Regime is inferred strictly from the bootstrap confidence interval ``[ci_low, ci_high]``:
      - ``"elastic"`` iff ``ci_high < -1.0``;
      - ``"inelastic"`` iff ``ci_low > -1.0 and ci_high <= 0.0``;
      - ``"positive_slope"`` iff ``ci_low > 0.0``;
      - ``"inconclusive"`` whenever the CI straddles ``-1.0`` or ``0.0``.
    - Anchor price ``P0`` is the supplied engine ``reference_price`` (``anchor_source="engine_price"``) or
      illustrative ``median(prices)`` (``anchor_source="sample_median_illustrative"``).
    - Local step ``step = clip(0.015 * |1 + epsilon|, 0.005, 0.03)`` defines the suggested band:
      ``[P0 * exp(-step), P0]`` (elastic), ``[P0, P0 * exp(+step)]`` (inelastic/positive_slope),
      or ``[P0 * exp(-0.005), P0 * exp(+0.005)]`` (inconclusive), clipped to observed support when unanchored.
    """
    if len(prices) != len(quantities):
        raise BondEngineError(
            ErrorCode.INVALID_INPUT,
            f"prices ({len(prices)}) and quantities ({len(quantities)}) must have the same length.",
        )
    if len(prices) < 3:
        raise BondEngineError(
            ErrorCode.INVALID_INPUT,
            f"At least 3 observations are required for demand elasticity OLS, got {len(prices)}.",
        )
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0 or seed > (2**32 - 1):
        raise BondEngineError(
            ErrorCode.INVALID_INPUT,
            f"seed must be an integer in [0, 2^32 - 1], got {seed!r}.",
        )
    if isinstance(n_bootstrap, bool) or not isinstance(n_bootstrap, int) or n_bootstrap < 10:
        raise BondEngineError(ErrorCode.INVALID_INPUT, f"n_bootstrap must be >= 10, got {n_bootstrap!r}.")
    if len(prices) * n_bootstrap > 50_000_000:
        raise BondEngineError(
            ErrorCode.INVALID_INPUT,
            f"Bootstrap sample matrix n * n_bootstrap ({len(prices) * n_bootstrap:,}) exceeds cap 50,000,000.",
            fix_hint="Reduce observation count or n_bootstrap so n * n_bootstrap <= 5e7.",
        )
    if isinstance(ci_level, bool) or not (0.0 < ci_level < 1.0):
        raise BondEngineError(ErrorCode.INVALID_INPUT, f"ci_level must be in (0, 1), got {ci_level!r}.")
    if reference_price is not None:
        if isinstance(reference_price, bool) or not isinstance(reference_price, (int, float)):
            raise BondEngineError(ErrorCode.INVALID_INPUT, "reference_price must be a positive finite number.")
        if not math.isfinite(float(reference_price)) or float(reference_price) <= 0.0:
            raise BondEngineError(ErrorCode.INVALID_INPUT, f"reference_price must be finite and > 0, got {reference_price!r}.")

    p_arr = np.asarray(prices, dtype=np.float64)
    q_arr = np.asarray(quantities, dtype=np.float64)
    if not (np.all(np.isfinite(p_arr)) and np.all(np.isfinite(q_arr))):
        raise BondEngineError(ErrorCode.INVALID_INPUT, "prices and quantities must be finite.")
    if np.any(p_arr <= 0.0) or np.any(q_arr <= 0.0):
        raise BondEngineError(
            ErrorCode.INVALID_INPUT,
            "All prices and quantities must be strictly positive (> 0) for log-log OLS.",
        )

    log_p = np.log(p_arr)
    log_q = np.log(q_arr)

    x_mean = float(np.mean(log_p))
    y_mean = float(np.mean(log_q))
    dx = log_p - x_mean
    dy = log_q - y_mean
    s_xx = float(np.dot(dx, dx))
    if s_xx <= 1e-15:
        raise BondEngineError(
            ErrorCode.INVALID_INPUT,
            "Distinct price variation is required (variance of log P is zero).",
        )
    s_xy = float(np.dot(dx, dy))
    s_yy = float(np.dot(dy, dy))

    epsilon = s_xy / s_xx
    intercept_a = y_mean - epsilon * x_mean
    r_squared = (s_xy * s_xy) / (s_xx * s_yy) if s_yy > 1e-15 else 1.0

    # Deterministic seeded pairs bootstrap processed in bounded ~2e6-element chunks.
    rng = np.random.default_rng(seed)
    n = len(p_arr)
    chunk_rows = max(1, min(n_bootstrap, 2_000_000 // max(1, n)))
    eps_chunks: list[np.ndarray] = []
    done = 0
    while done < n_bootstrap:
        cur = min(chunk_rows, n_bootstrap - done)
        idx = rng.integers(0, n, size=(cur, n))
        xb = log_p[idx]
        yb = log_q[idx]
        xb_mean = np.mean(xb, axis=1, keepdims=True)
        yb_mean = np.mean(yb, axis=1, keepdims=True)
        dxb = xb - xb_mean
        dyb = yb - yb_mean
        sxx_b = np.sum(dxb * dxb, axis=1)
        sxy_b = np.sum(dxb * dyb, axis=1)
        valid = sxx_b > 1e-15
        if np.any(valid):
            eps_chunks.append(sxy_b[valid] / sxx_b[valid])
        done += cur

    if not eps_chunks:
        ci_low, ci_high = epsilon, epsilon
    else:
        eps_boot = np.concatenate(eps_chunks)
        alpha = 1.0 - ci_level
        ci_low = float(np.percentile(eps_boot, 100.0 * (alpha / 2.0)))
        ci_high = float(np.percentile(eps_boot, 100.0 * (1.0 - alpha / 2.0)))

    p_min = float(np.min(p_arr))
    p_median = float(np.median(p_arr))
    p_max = float(np.max(p_arr))

    if reference_price is not None:
        anchor_price = float(reference_price)
        anchor_source = "engine_price"
    else:
        anchor_price = p_median
        anchor_source = "sample_median_illustrative"

    # Infer regime strictly from the bootstrap confidence interval [ci_low, ci_high].
    if ci_high < -1.0:
        regime = "elastic"
    elif ci_low > -1.0 and ci_high <= 0.0:
        regime = "inelastic"
    elif ci_low > 0.0:
        regime = "positive_slope"
    else:
        regime = "inconclusive"

    rev_elasticity = 1.0 + epsilon
    step = min(0.03, max(0.005, 0.015 * abs(rev_elasticity)))
    formula_desc = (
        f"R(P)=P*Q(P)=exp(a)*P^(1+eps) with E_R={rev_elasticity:+.4f}, "
        f"step=clip(0.015*|1+eps|, 0.005, 0.03)={step:.4f} around P0={anchor_price:.4f} ({anchor_source})"
    )

    if regime == "elastic":
        lo_raw = anchor_price * math.exp(-step)
        hi_raw = anchor_price
        rationale = (
            f"Bootstrap CI [{ci_low:.3f}, {ci_high:.3f}] lies strictly below -1.0 (elastic): "
            f"E_R = 1 + epsilon = {rev_elasticity:+.3f} < 0, so modest price discounts below {anchor_price:.2f} increase model-implied revenue."
        )
    elif regime == "inelastic":
        lo_raw = anchor_price
        hi_raw = anchor_price * math.exp(step)
        rationale = (
            f"Bootstrap CI [{ci_low:.3f}, {ci_high:.3f}] lies strictly in (-1.0, 0.0] (inelastic): "
            f"E_R = 1 + epsilon = {rev_elasticity:+.3f} > 0, so modest price increases above {anchor_price:.2f} increase model-implied revenue."
        )
    elif regime == "positive_slope":
        lo_raw = anchor_price
        hi_raw = anchor_price * math.exp(step)
        rationale = (
            f"Bootstrap CI [{ci_low:.3f}, {ci_high:.3f}] lies strictly above 0.0 (positive slope in sample): "
            "investigate omitted-variable / simultaneity confounding before acting on upward price elasticity."
        )
    else:
        lo_raw = anchor_price * math.exp(-0.005)
        hi_raw = anchor_price * math.exp(0.005)
        rationale = (
            f"Bootstrap CI [{ci_low:.3f}, {ci_high:.3f}] straddles a threshold (-1.0 or 0.0): "
            "regime is statistically inconclusive, so band stays tightly centered on anchor price."
        )

    if anchor_source == "sample_median_illustrative":
        lo_raw = max(p_min, lo_raw)
        hi_raw = min(p_max, hi_raw)
        if lo_raw > hi_raw:
            lo_raw, hi_raw = min(anchor_price, hi_raw), max(anchor_price, lo_raw)

    band = (round(lo_raw, 6), round(hi_raw, 6))

    warnings_list: list[str] = []
    low_confidence = n < MIN_RECOMMENDED_N
    if low_confidence:
        warnings_list.append(
            f"Small sample size (n={n} < {MIN_RECOMMENDED_N}): OLS slope and percentile bootstrap CI carry high sampling uncertainty."
        )
    if regime == "inconclusive":
        warnings_list.append(
            "Bootstrap CI straddles decision threshold (-1.0 or 0.0); directional pricing guidance is inconclusive."
        )
    if anchor_source == "sample_median_illustrative":
        warnings_list.append(
            "No engine reference_price supplied; suggested_price_band is anchored to sample median price (illustrative only)."
        )

    assumptions = (
        "Constant-elasticity log-log OLS: log Q = a + epsilon * log P (associational fit; no IV/cost shifters).",
        "Ceteris paribus: no unobserved credit, liquidity, or benchmark-curve shifts across RFQs.",
        f"Anchored to {anchor_source} P0 = {anchor_price:.4f}; sample support is [{p_min:.4f}, {p_max:.4f}].",
        "Bundled sample RFQ dataset is synthetically generated with a fixed deterministic seed.",
    )

    return DemandElasticityResult(
        n_observations=n,
        intercept_a=intercept_a,
        epsilon=epsilon,
        r_squared=r_squared,
        ci_level=ci_level,
        ci_low=ci_low,
        ci_high=ci_high,
        seed=seed,
        n_bootstrap=n_bootstrap,
        regime=regime,
        suggested_price_band=band,
        recommendation_rationale=rationale,
        assumptions=assumptions,
        estimator=ESTIMATOR_NAME,
        low_confidence=low_confidence,
        warnings=tuple(warnings_list),
        limitations=DEFAULT_LIMITATIONS,
        anchor_price=anchor_price,
        anchor_source=anchor_source,
        revenue_band_formula=formula_desc,
    )
