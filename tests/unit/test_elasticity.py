"""Unit tests for demand elasticity OLS fitting, seeded bootstrap CI, and error cases."""

import numpy as np
import pytest

from bondengine.domain.errors import BondEngineError, ErrorCode
from bondengine.elasticity.demand_fit import fit_demand_elasticity


@pytest.mark.unit
@pytest.mark.parametrize(
    "true_epsilon,expected_regime",
    [
        (-1.85, "elastic"),
        (-0.45, "inelastic"),
    ],
)
def test_demand_fit_recovers_known_epsilon_independent_seed(
    true_epsilon: float,
    expected_regime: str,
) -> None:
    # Independent seed (999) different from default sample seed (42)
    rng = np.random.default_rng(999)
    prices = rng.uniform(90.0, 110.0, size=120)
    noise = rng.normal(0.0, 0.005, size=120)
    log_q = 12.0 + true_epsilon * np.log(prices) + noise
    quantities = np.exp(log_q)

    fit = fit_demand_elasticity(prices.tolist(), quantities.tolist(), seed=77, n_bootstrap=500)
    assert fit.epsilon == pytest.approx(true_epsilon, abs=0.08)
    assert fit.r_squared > 0.90
    assert fit.ci_low <= fit.epsilon <= fit.ci_high
    assert fit.ci_low <= true_epsilon <= fit.ci_high
    assert fit.regime == expected_regime
    assert len(fit.assumptions) >= 3

    p_min, p_max = float(np.min(prices)), float(np.max(prices))
    lo_band, hi_band = fit.suggested_price_band
    assert p_min <= lo_band < hi_band <= p_max
    # Revenue-elasticity formula anchors around sample median when unanchored (engine reference_price omitted)
    assert fit.anchor_source == "sample_median_illustrative"
    assert fit.estimator == "log_log_ols"
    assert fit.low_confidence is False
    if expected_regime == "elastic":
        assert lo_band < fit.anchor_price
        assert hi_band == pytest.approx(fit.anchor_price, abs=1e-6)
    else:
        assert lo_band == pytest.approx(fit.anchor_price, abs=1e-6)
        assert fit.anchor_price < hi_band

    # Determinism check
    fit2 = fit_demand_elasticity(prices.tolist(), quantities.tolist(), seed=77, n_bootstrap=500)
    assert fit == fit2


@pytest.mark.unit
def test_demand_fit_rejects_invalid_inputs() -> None:
    with pytest.raises(BondEngineError) as e1:
        fit_demand_elasticity([100.0, 101.0], [10.0, 9.0])
    assert e1.value.code == ErrorCode.INVALID_INPUT

    with pytest.raises(BondEngineError) as e2:
        fit_demand_elasticity([100.0, 0.0, 102.0], [10.0, 9.0, 8.0])
    assert e2.value.code == ErrorCode.INVALID_INPUT

    with pytest.raises(BondEngineError) as e3:
        fit_demand_elasticity([100.0, 100.0, 100.0], [10.0, 11.0, 12.0])
    assert e3.value.code == ErrorCode.INVALID_INPUT
