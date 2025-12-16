"""Factor-Based Alpha Models"""

import numpy as np
import pandas as pd
from typing import Dict, List, Optional
from alpha.models.base import BaseAlpha


class FactorAlpha(BaseAlpha):
    """
    Multi-factor alpha model combining classic factors:
    - Value (P/E, P/B ratios)
    - Momentum (price momentum)
    - Quality (ROE, profit margins)
    - Volatility (low vol anomaly)
    - Size (small cap premium)
    """
    
    def __init__(
        self,
        lookback: int = 20,
        factor_weights: Optional[Dict[str, float]] = None,
        **kwargs
    ):
        super().__init__(name="factor", lookback=lookback, **kwargs)
        self.factor_weights = factor_weights or {
            "momentum": 0.3,
            "volatility": 0.25,
            "mean_reversion": 0.25,
            "trend": 0.2,
        }
        
    def compute(self, data: pd.DataFrame) -> pd.Series:
        """Compute multi-factor alpha"""
        close = data['close'] if 'close' in data.columns else data['Close']
        
        factors = {}
        
        # Momentum factor
        factors['momentum'] = self._momentum_factor(close)
        
        # Volatility factor (low vol premium)
        factors['volatility'] = self._volatility_factor(close)
        
        # Mean reversion factor
        factors['mean_reversion'] = self._mean_reversion_factor(close)
        
        # Trend factor
        factors['trend'] = self._trend_factor(close)
        
        # Combine factors with weights
        combined = pd.Series(0, index=close.index)
        for factor_name, weight in self.factor_weights.items():
            if factor_name in factors:
                combined += weight * factors[factor_name].fillna(0)
                
        return combined
    
    def _momentum_factor(self, close: pd.Series) -> pd.Series:
        """12-1 month momentum (skip most recent month)"""
        momentum = close.pct_change(self.lookback).shift(5)
        return np.tanh(momentum * 10)
    
    def _volatility_factor(self, close: pd.Series) -> pd.Series:
        """Low volatility factor (inverse of realized vol)"""
        returns = close.pct_change()
        vol = returns.rolling(self.lookback).std()
        vol_percentile = vol.rolling(252).apply(
            lambda x: pd.Series(x).rank(pct=True).iloc[-1] if len(x) > 0 else 0.5,
            raw=False
        )
        # Lower vol = higher score
        return 1 - 2 * vol_percentile.fillna(0.5)
    
    def _mean_reversion_factor(self, close: pd.Series) -> pd.Series:
        """Short-term mean reversion"""
        returns_5d = close.pct_change(5)
        z_score = (returns_5d - returns_5d.rolling(60).mean()) / (
            returns_5d.rolling(60).std() + 1e-8
        )
        return -np.tanh(z_score / 2)
    
    def _trend_factor(self, close: pd.Series) -> pd.Series:
        """Trend following factor using dual moving averages"""
        ma_fast = close.rolling(self.lookback // 2).mean()
        ma_slow = close.rolling(self.lookback).mean()
        
        trend = (ma_fast - ma_slow) / (ma_slow + 1e-8)
        return np.tanh(trend * 50)
    
    def get_factor_exposures(self, data: pd.DataFrame) -> pd.DataFrame:
        """Return individual factor values for analysis"""
        close = data['close'] if 'close' in data.columns else data['Close']
        
        return pd.DataFrame({
            'momentum': self._momentum_factor(close),
            'volatility': self._volatility_factor(close),
            'mean_reversion': self._mean_reversion_factor(close),
            'trend': self._trend_factor(close),
        })


class FundamentalFactorAlpha(BaseAlpha):
    """
    Fundamental factor alpha using financial ratios.
    Requires fundamental data columns.
    """
    
    def __init__(
        self,
        lookback: int = 60,
        value_weight: float = 0.3,
        quality_weight: float = 0.3,
        growth_weight: float = 0.2,
        profitability_weight: float = 0.2,
        **kwargs
    ):
        super().__init__(name="fundamental_factor", lookback=lookback, **kwargs)
        self.value_weight = value_weight
        self.quality_weight = quality_weight
        self.growth_weight = growth_weight
        self.profitability_weight = profitability_weight
        
    def compute(self, data: pd.DataFrame) -> pd.Series:
        """
        Compute fundamental factor alpha.
        
        Expected columns: pe_ratio, pb_ratio, roe, profit_margin, 
                         revenue_growth, debt_equity
        """
        factors = {}
        
        # Value factor (lower P/E, P/B = higher value)
        if 'pe_ratio' in data.columns:
            pe_rank = data['pe_ratio'].rank(pct=True)
            factors['value_pe'] = 1 - pe_rank
        if 'pb_ratio' in data.columns:
            pb_rank = data['pb_ratio'].rank(pct=True)
            factors['value_pb'] = 1 - pb_rank
            
        # Quality factor (higher ROE, lower debt)
        if 'roe' in data.columns:
            roe_rank = data['roe'].rank(pct=True)
            factors['quality_roe'] = roe_rank
        if 'debt_equity' in data.columns:
            de_rank = data['debt_equity'].rank(pct=True)
            factors['quality_leverage'] = 1 - de_rank
            
        # Growth factor
        if 'revenue_growth' in data.columns:
            growth_rank = data['revenue_growth'].rank(pct=True)
            factors['growth'] = growth_rank
            
        # Profitability
        if 'profit_margin' in data.columns:
            margin_rank = data['profit_margin'].rank(pct=True)
            factors['profitability'] = margin_rank
            
        # Combine available factors
        if not factors:
            # Fallback to price-based factors
            close = data['close'] if 'close' in data.columns else data['Close']
            returns = close.pct_change(self.lookback)
            return np.tanh(returns * 5)
            
        combined = pd.concat(factors.values(), axis=1).mean(axis=1)
        # Convert to signal [-1, 1]
        return 2 * combined - 1


class CustomFactorAlpha(BaseAlpha):
    """
    Customizable factor alpha allowing user-defined factor functions.
    """
    
    def __init__(
        self,
        lookback: int = 20,
        factors: Optional[List[Dict]] = None,
        **kwargs
    ):
        """
        Args:
            factors: List of dicts with 'name', 'func', 'weight' keys
                    func should be callable taking (data, lookback) -> Series
        """
        super().__init__(name="custom_factor", lookback=lookback, **kwargs)
        self.factors = factors or []
        
    def compute(self, data: pd.DataFrame) -> pd.Series:
        """Compute custom factor alpha"""
        if not self.factors:
            # Default: simple momentum
            close = data['close'] if 'close' in data.columns else data['Close']
            return np.tanh(close.pct_change(self.lookback) * 10)
            
        combined = pd.Series(0, index=data.index)
        total_weight = 0
        
        for factor in self.factors:
            try:
                factor_values = factor['func'](data, self.lookback)
                weight = factor.get('weight', 1.0)
                combined += weight * factor_values.fillna(0)
                total_weight += weight
            except Exception:
                continue
                
        if total_weight > 0:
            combined /= total_weight
            
        return combined
    
    def add_factor(self, name: str, func: callable, weight: float = 1.0):
        """Add a custom factor"""
        self.factors.append({
            'name': name,
            'func': func,
            'weight': weight,
        })
        
    def remove_factor(self, name: str):
        """Remove a factor by name"""
        self.factors = [f for f in self.factors if f['name'] != name]

