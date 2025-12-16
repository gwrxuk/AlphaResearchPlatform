"""Tests for alpha models"""

import pytest
import numpy as np
import pandas as pd
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from alpha.data.loader import DataLoader
from alpha.models.momentum import MomentumAlpha, AdaptiveMomentumAlpha
from alpha.models.mean_reversion import MeanReversionAlpha
from alpha.models.stat_arb import StatArbAlpha
from alpha.models.factor import FactorAlpha


@pytest.fixture
def sample_data():
    """Generate sample data for testing"""
    loader = DataLoader()
    return loader.generate_sample_data(n_periods=500, seed=42)


class TestMomentumAlpha:
    """Tests for momentum alpha models"""
    
    def test_compute_returns_series(self, sample_data):
        """Test that compute returns a pandas Series"""
        alpha = MomentumAlpha(lookback=20)
        result = alpha.compute(sample_data)
        assert isinstance(result, pd.Series)
        
    def test_signal_range(self, sample_data):
        """Test that normalized signals are in [-1, 1] range"""
        alpha = MomentumAlpha(lookback=20, normalize=True)
        result = alpha.compute(sample_data)
        assert result.dropna().min() >= -1
        assert result.dropna().max() <= 1
        
    def test_different_momentum_types(self, sample_data):
        """Test different momentum calculation types"""
        for mom_type in ["price", "rsi", "macd", "composite"]:
            alpha = MomentumAlpha(lookback=20, momentum_type=mom_type)
            result = alpha.compute(sample_data)
            assert len(result) == len(sample_data)
            

class TestMeanReversionAlpha:
    """Tests for mean reversion alpha models"""
    
    def test_compute_returns_series(self, sample_data):
        """Test that compute returns a pandas Series"""
        alpha = MeanReversionAlpha(lookback=20)
        result = alpha.compute(sample_data)
        assert isinstance(result, pd.Series)
        
    def test_signal_is_inverse_of_deviation(self, sample_data):
        """Test that signal is inversely related to price deviation"""
        alpha = MeanReversionAlpha(lookback=20, reversion_type="zscore")
        result = alpha.compute(sample_data)
        
        # Mean reversion: when price is high, signal should be negative
        close = sample_data['close']
        ma = close.rolling(20).mean()
        deviation = close - ma
        
        # Check correlation is negative (inverse relationship)
        valid_idx = ~(result.isna() | deviation.isna())
        corr = result[valid_idx].corr(deviation[valid_idx])
        assert corr < 0


class TestStatArbAlpha:
    """Tests for statistical arbitrage alpha models"""
    
    def test_half_life_estimation(self, sample_data):
        """Test half-life estimation"""
        alpha = StatArbAlpha(lookback=60)
        half_life = alpha._estimate_half_life(sample_data['close'])
        assert isinstance(half_life, float)
        
    def test_single_asset_signal(self, sample_data):
        """Test signal generation for single asset"""
        alpha = StatArbAlpha(lookback=60)
        result = alpha.compute(sample_data)
        assert isinstance(result, pd.Series)


class TestFactorAlpha:
    """Tests for factor alpha models"""
    
    def test_compute_returns_series(self, sample_data):
        """Test that compute returns a pandas Series"""
        alpha = FactorAlpha(lookback=20)
        result = alpha.compute(sample_data)
        assert isinstance(result, pd.Series)
        
    def test_factor_exposures(self, sample_data):
        """Test factor exposure calculation"""
        alpha = FactorAlpha(lookback=20)
        exposures = alpha.get_factor_exposures(sample_data)
        assert isinstance(exposures, pd.DataFrame)
        assert 'momentum' in exposures.columns


if __name__ == "__main__":
    pytest.main([__file__, "-v"])

