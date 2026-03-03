"""
Smoke tests for the mathematical models.
"""

import numpy as np
import pytest


class TestGARCH:
    """Tests for GARCH volatility models."""

    def _make_returns(self, n=500):
        """Generate synthetic return series with volatility clustering."""
        rng = np.random.default_rng(42)
        returns = rng.normal(0.0005, 0.015, n)
        # Add some clustering
        for i in range(1, n):
            if abs(returns[i - 1]) > 0.02:
                returns[i] *= 1.5
        return returns

    def test_fit_garch_basic(self):
        from models.garch import fit_garch

        returns = self._make_returns()
        result = fit_garch(returns)

        assert result.model_type == "GARCH(1,1)"
        assert result.omega > 0
        assert 0 <= result.alpha <= 1
        assert 0 <= result.beta <= 1
        assert result.alpha + result.beta < 1  # stationarity
        assert result.latest_forecast > 0
        assert len(result.conditional_volatility) > 0

    def test_fit_gjr_garch_basic(self):
        from models.garch import fit_gjr_garch

        returns = self._make_returns()
        result = fit_gjr_garch(returns)

        assert result.model_type == "GJR-GARCH(1,1)"
        assert result.gamma is not None
        assert result.latest_forecast > 0


class TestMonteCarlo:
    """Tests for Monte Carlo VaR."""

    def test_simulate_paths_shape(self):
        from models.monte_carlo import simulate_paths

        paths = simulate_paths(S0=100, mu=0.10, sigma=0.20, horizon_days=10, n_paths=1000)
        assert paths.shape == (1000, 11)  # n_paths x (n_steps+1)
        assert np.all(paths[:, 0] == 100.0)  # all start at S0

    def test_compute_var_positive(self):
        from models.monte_carlo import compute_var

        result = compute_var(S0=100, mu=0.10, sigma=0.20, horizon_days=10, n_paths=5000)
        assert result.var_95 > 0  # loss is positive
        assert result.var_99 >= result.var_95  # 99% VaR >= 95% VaR
        assert result.expected_shortfall_95 >= result.var_95  # ES >= VaR

    def test_compute_var_result_fields(self):
        from models.monte_carlo import compute_var

        result = compute_var(S0=1000, mu=0.08, sigma=0.25, horizon_days=5, n_paths=2000)
        assert result.n_paths == 2000
        assert result.horizon_days == 5
        assert result.mean_final_price > 0
        assert result.median_final_price > 0


class TestZScore:
    """Tests for Z-score calculations."""

    def test_calculate_zscore_normal(self):
        from models.zscore import calculate_zscore

        # Standard normal-like data with known last element
        data = [0.0, 0.0, 0.0, 0.0, 3.0]  # last is 3 std above
        z = calculate_zscore(data)
        assert z > 1.5  # should be significantly positive

    def test_calculate_zscore_zero_std(self):
        from models.zscore import calculate_zscore

        z = calculate_zscore([1.0, 1.0, 1.0])
        assert z == 0.0

    def test_rolling_zscore_length(self):
        from models.zscore import rolling_zscore

        z = rolling_zscore(np.random.randn(100), window=20)
        assert len(z) == 100

    def test_interpret_zscore(self):
        from models.zscore import interpret_zscore

        result = interpret_zscore(2.5)
        assert "significantly unusual" in result

        result = interpret_zscore(0.3)
        assert "normal range" in result


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
