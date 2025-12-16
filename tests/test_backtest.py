"""Tests for backtesting engine"""

import pytest
import numpy as np
import pandas as pd
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from alpha.data.loader import DataLoader
from alpha.strategies.momentum import MomentumStrategy
from alpha.strategies.mean_reversion import MeanReversionStrategy
from alpha.engine.backtest import BacktestEngine, BacktestConfig
from alpha.engine.performance import PerformanceAnalytics


@pytest.fixture
def sample_data():
    """Generate sample data for testing"""
    loader = DataLoader()
    return loader.generate_sample_data(n_periods=500, seed=42)


@pytest.fixture
def momentum_strategy():
    """Create a momentum strategy"""
    return MomentumStrategy(
        symbols=["ASSET"],
        lookback=20,
        threshold=0.01,
    )


@pytest.fixture
def backtest_engine():
    """Create a backtest engine"""
    return BacktestEngine(
        initial_capital=1_000_000,
        transaction_cost=0.001,
        slippage=0.0005,
    )


class TestBacktestEngine:
    """Tests for backtesting engine"""
    
    def test_run_returns_result(self, backtest_engine, momentum_strategy, sample_data):
        """Test that run returns a BacktestResult"""
        result = backtest_engine.run(momentum_strategy, sample_data)
        assert result is not None
        assert hasattr(result, 'equity_curve')
        assert hasattr(result, 'returns')
        assert hasattr(result, 'metrics')
        
    def test_equity_curve_starts_at_initial_capital(
        self, backtest_engine, momentum_strategy, sample_data
    ):
        """Test that equity curve starts at initial capital"""
        result = backtest_engine.run(momentum_strategy, sample_data)
        # Should be close to initial capital (within transaction costs)
        assert abs(result.equity_curve.iloc[0] - 1_000_000) < 10_000
        
    def test_metrics_are_computed(
        self, backtest_engine, momentum_strategy, sample_data
    ):
        """Test that metrics are computed"""
        result = backtest_engine.run(momentum_strategy, sample_data)
        
        assert 'sharpe_ratio' in result.metrics
        assert 'max_drawdown' in result.metrics
        assert 'total_return' in result.metrics
        assert 'annual_return' in result.metrics
        
    def test_transaction_costs_reduce_returns(self, momentum_strategy, sample_data):
        """Test that higher transaction costs reduce returns"""
        engine_low_cost = BacktestEngine(
            initial_capital=1_000_000,
            transaction_cost=0.0001,
        )
        engine_high_cost = BacktestEngine(
            initial_capital=1_000_000,
            transaction_cost=0.01,
        )
        
        result_low = engine_low_cost.run(momentum_strategy, sample_data)
        result_high = engine_high_cost.run(momentum_strategy, sample_data)
        
        # Higher costs should result in lower final equity
        assert result_low.equity_curve.iloc[-1] >= result_high.equity_curve.iloc[-1]


class TestPerformanceAnalytics:
    """Tests for performance analytics"""
    
    def test_sharpe_ratio_calculation(self):
        """Test Sharpe ratio calculation"""
        # Create sample returns
        np.random.seed(42)
        returns = pd.Series(np.random.normal(0.001, 0.02, 252))
        equity = 100 * (1 + returns).cumprod()
        
        analytics = PerformanceAnalytics(
            returns=returns,
            equity_curve=equity,
            risk_free_rate=0.02,
        )
        
        sharpe = analytics.sharpe_ratio()
        assert isinstance(sharpe, float)
        assert not np.isnan(sharpe)
        
    def test_max_drawdown_calculation(self):
        """Test max drawdown calculation"""
        # Create sample equity curve with known drawdown
        equity = pd.Series([100, 110, 105, 100, 95, 90, 100, 110])
        returns = equity.pct_change().dropna()
        
        analytics = PerformanceAnalytics(
            returns=returns,
            equity_curve=equity,
        )
        
        mdd = analytics.max_drawdown()
        # Max drawdown from 110 to 90 is (90-110)/110 = -18.18%
        assert mdd < 0
        assert mdd >= -0.20
        
    def test_compute_all_metrics(self):
        """Test that all metrics are computed"""
        np.random.seed(42)
        returns = pd.Series(np.random.normal(0.001, 0.02, 252))
        equity = 100 * (1 + returns).cumprod()
        
        analytics = PerformanceAnalytics(
            returns=returns,
            equity_curve=equity,
        )
        
        metrics = analytics.compute_all_metrics()
        
        expected_metrics = [
            'total_return', 'annual_return', 'annual_volatility',
            'sharpe_ratio', 'sortino_ratio', 'calmar_ratio',
            'max_drawdown', 'win_rate', 'profit_factor'
        ]
        
        for metric in expected_metrics:
            assert metric in metrics


if __name__ == "__main__":
    pytest.main([__file__, "-v"])

