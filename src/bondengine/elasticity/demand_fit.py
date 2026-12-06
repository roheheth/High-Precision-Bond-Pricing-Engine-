"""Log-log OLS demand elasticity fitting with seeded bootstrap confidence intervals."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Sequence

import numpy as np

from bondengine.domain.errors import BondEngineError, ErrorCode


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


def fit_demand_elasticity(
    prices: Sequence[float],
    quantities: Sequence[float],
    seed: int = 42,
    n_bootstrap: int = 1000,
    ci_level: float = 0.95,
) -> DemandElasticityResult:
    """Fit ``log Q = a + epsilon * log P`` by OLS and estimate bootstrap CI with seeded RNG.

    Conventions & Revenue-Maximization Logic:
    - Revenue ``R(P) = P * Q(P) = exp(a) * P^(1 + epsilon)``.
    - ``dR / dP = (1 + epsilon) * Q(P)``:
      - If ``|epsilon| > 1`` and ``epsilon < 0`` (elastic): lowering price increases revenue;
        suggested band focuses on the lower quartile ``[min_P, q25_P]`` of observed support.
      - If ``|epsilon| < 1`` (inelastic) or ``epsilon > 0``: raising price increases revenue;
        suggested band focuses on the upper quartile ``[q75_P, max_P]`` of observed support.
      - If ``|epsilon|`` is close to ``1`` (within ``0.05``): revenue is locally flat;
        suggested band focuses on the interquartile region ``[q25_P, q75_P]``.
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
    p_q25 = float(np.percentile(p_arr, 25.0))
    p_q75 = float(np.percentile(p_arr, 75.0))
    p_max = float(np.max(p_arr))

    if abs(abs(epsilon) - 1.0) <= 0.05 and epsilon < 0.0:
        regime = "unit_elastic"
        band = (p_q25, p_q75)
        rationale = (
            "Demand is near unit-elastic (|epsilon| ~ 1); expected revenue is locally flat, "
            "so the central interquartile band [P25, P75] minimizes model-extrapolation risk."
        )
    elif epsilon < -1.0:
        regime = "elastic"
        band = (p_min, p_q25)
        rationale = (
            "Demand is elastic (|epsilon| > 1, epsilon < 0): percentage quantity response exceeds "
            "percentage price cut, so pricing in the lower band [min(P), P25] increases expected revenue."
        )
    elif epsilon > 0.0:
        regime = "positive_slope"
        band = (p_q75, p_max)
        rationale = (
            "Estimated elasticity is positive (epsilon > 0) in sample; expected revenue strictly rises "
            "with price inside observed support [P75, max(P)] (verify potential omitted-variable confounding)."
        )
    else:
        regime = "inelastic"
        band = (p_q75, p_max)
        rationale = (
            "Demand is inelastic (|epsilon| < 1): quantity drops less than proportionally when price rises, "
            "so pricing in the upper band [P75, max(P)] increases expected revenue."
        )

    assumptions = (
        "Constant-elasticity log-log functional form: log Q = a + epsilon * log P.",
        "Ceteris paribus: no unobserved credit, liquidity, or benchmark-curve shifts across RFQs.",
        f"Recommendations are bounded to the observed sample price support [{p_min:.4f}, {p_max:.4f}].",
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
    )
