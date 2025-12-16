"""Multi-Factor Trading Strategies"""

import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Callable
from alpha.strategies.base import BaseStrategy
from alpha.models.factor import FactorAlpha
from alpha.models.momentum import MomentumAlpha
from alpha.models.mean_reversion import MeanReversionAlpha


class MultiFactorStrategy(BaseStrategy):
    """
    Multi-factor trading strategy combining multiple alpha sources.
    
    Weights and combines signals from:
    - Momentum factors
    - Mean reversion factors
    - Volatility factors
    - Custom factors
    """
    
    def __init__(
        self,
        symbols: List[str],
        lookback: int = 20,
        factor_weights: Optional[Dict[str, float]] = None,
        rebalance_frequency: int = 5,
        **kwargs
    ):
        super().__init__(
            name="multi_factor_strategy",
            symbols=symbols,
            lookback=lookback,
            **kwargs
        )
        
        self.factor_weights = factor_weights or {
            "momentum": 0.3,
            "mean_reversion": 0.3,
            "volatility": 0.2,
            "trend": 0.2,
        }
        self.rebalance_frequency = rebalance_frequency
        
        # Initialize factor models
        self.factors = {
            "momentum": MomentumAlpha(lookback=lookback, momentum_type="composite"),
            "mean_reversion": MeanReversionAlpha(lookback=lookback, reversion_type="zscore"),
            "factor": FactorAlpha(lookback=lookback),
        }
        
        self._days_since_rebalance = 0
        self._last_signals: Dict[str, float] = {}
        
    def generate_signals(self, data: pd.DataFrame) -> Dict[str, float]:
        """Generate multi-factor signals"""
        self._days_since_rebalance += 1
        
        # Only rebalance at specified frequency
        if (self._days_since_rebalance < self.rebalance_frequency and 
            self._last_signals):
            return self._last_signals
            
        self._days_since_rebalance = 0
        
        # Compute factor signals
        factor_signals = {}
        
        # Momentum
        if "momentum" in self.factor_weights:
            mom_signal = self.factors["momentum"].compute(data)
            factor_signals["momentum"] = mom_signal.iloc[-1] if isinstance(mom_signal, pd.Series) else mom_signal
            
        # Mean reversion
        if "mean_reversion" in self.factor_weights:
            mr_signal = self.factors["mean_reversion"].compute(data)
            factor_signals["mean_reversion"] = mr_signal.iloc[-1] if isinstance(mr_signal, pd.Series) else mr_signal
            
        # Volatility factor
        if "volatility" in self.factor_weights:
            vol_signal = self._volatility_factor(data)
            factor_signals["volatility"] = vol_signal
            
        # Trend factor
        if "trend" in self.factor_weights:
            trend_signal = self._trend_factor(data)
            factor_signals["trend"] = trend_signal
            
        # Combine factors
        combined_signal = 0.0
        total_weight = 0.0
        
        for factor_name, weight in self.factor_weights.items():
            if factor_name in factor_signals:
                combined_signal += weight * factor_signals[factor_name]
                total_weight += weight
                
        if total_weight > 0:
            combined_signal /= total_weight
            
        # Apply to all symbols
        signals = {}
        for symbol in self.symbols:
            signals[symbol] = combined_signal
            
        self._last_signals = signals
        return signals
    
    def _volatility_factor(self, data: pd.DataFrame) -> float:
        """Low volatility factor signal"""
        close = data['close'] if 'close' in data.columns else data['Close']
        returns = close.pct_change()
        
        # Current volatility vs historical
        current_vol = returns.tail(20).std()
        historical_vol = returns.rolling(252).std().iloc[-1]
        
        # Low vol = positive signal
        vol_ratio = current_vol / (historical_vol + 1e-8)
        return float(-np.tanh(vol_ratio - 1))
    
    def _trend_factor(self, data: pd.DataFrame) -> float:
        """Trend following factor signal"""
        close = data['close'] if 'close' in data.columns else data['Close']
        
        # Multiple MA crossovers
        ma_10 = close.rolling(10).mean()
        ma_20 = close.rolling(20).mean()
        ma_50 = close.rolling(50).mean()
        
        # Trend scores
        score_10_20 = 1 if ma_10.iloc[-1] > ma_20.iloc[-1] else -1
        score_20_50 = 1 if ma_20.iloc[-1] > ma_50.iloc[-1] else -1
        price_vs_50 = 1 if close.iloc[-1] > ma_50.iloc[-1] else -1
        
        return float((score_10_20 + score_20_50 + price_vs_50) / 3)
    
    def get_factor_contributions(self, data: pd.DataFrame) -> Dict[str, float]:
        """Get individual factor contributions to the combined signal"""
        contributions = {}
        
        for factor_name, model in self.factors.items():
            signal = model.compute(data)
            current = signal.iloc[-1] if isinstance(signal, pd.Series) else signal
            weight = self.factor_weights.get(factor_name, 0)
            contributions[factor_name] = current * weight
            
        return contributions


class AdaptiveMultiFactorStrategy(BaseStrategy):
    """
    Adaptive multi-factor strategy that adjusts weights based on
    recent factor performance.
    """
    
    def __init__(
        self,
        symbols: List[str],
        lookback: int = 20,
        adaptation_window: int = 60,
        min_weight: float = 0.05,
        **kwargs
    ):
        super().__init__(
            name="adaptive_multi_factor",
            symbols=symbols,
            lookback=lookback,
            **kwargs
        )
        self.adaptation_window = adaptation_window
        self.min_weight = min_weight
        
        self.factors = {
            "momentum": MomentumAlpha(lookback=lookback),
            "mean_reversion": MeanReversionAlpha(lookback=lookback),
            "factor": FactorAlpha(lookback=lookback),
        }
        
        # Track factor performance
        self._factor_signals_history: Dict[str, List[float]] = {
            name: [] for name in self.factors
        }
        self._returns_history: List[float] = []
        self._current_weights: Dict[str, float] = {
            name: 1/len(self.factors) for name in self.factors
        }
        
    def generate_signals(self, data: pd.DataFrame) -> Dict[str, float]:
        """Generate adaptive multi-factor signals"""
        close = data['close'] if 'close' in data.columns else data['Close']
        
        # Compute current factor signals
        current_signals = {}
        for name, model in self.factors.items():
            signal = model.compute(data)
            current = signal.iloc[-1] if isinstance(signal, pd.Series) else signal
            current_signals[name] = current
            self._factor_signals_history[name].append(current)
            
        # Track returns
        if len(close) > 1:
            ret = close.iloc[-1] / close.iloc[-2] - 1
            self._returns_history.append(ret)
            
        # Update weights based on factor performance
        if len(self._returns_history) >= self.adaptation_window:
            self._update_weights()
            
        # Combine with adaptive weights
        combined = 0.0
        for name, signal in current_signals.items():
            combined += self._current_weights[name] * signal
            
        # Apply to symbols
        signals = {symbol: combined for symbol in self.symbols}
        return signals
    
    def _update_weights(self):
        """Update factor weights based on recent performance"""
        factor_ics = {}
        
        for name in self.factors:
            signals = self._factor_signals_history[name][-self.adaptation_window:]
            returns = self._returns_history[-self.adaptation_window:]
            
            # Calculate IC (information coefficient)
            if len(signals) != len(returns):
                continue
                
            signals_series = pd.Series(signals[:-1])  # Lag signals
            returns_series = pd.Series(returns[1:])
            
            ic = signals_series.corr(returns_series)
            factor_ics[name] = max(ic, 0)  # Only use positive IC
            
        # Normalize weights
        total_ic = sum(factor_ics.values())
        if total_ic > 0:
            for name in factor_ics:
                self._current_weights[name] = max(
                    factor_ics[name] / total_ic,
                    self.min_weight
                )
                
            # Re-normalize
            total_weight = sum(self._current_weights.values())
            for name in self._current_weights:
                self._current_weights[name] /= total_weight


class RiskParityFactorStrategy(BaseStrategy):
    """
    Risk parity multi-factor strategy that weights factors
    by inverse volatility.
    """
    
    def __init__(
        self,
        symbols: List[str],
        lookback: int = 20,
        vol_lookback: int = 60,
        **kwargs
    ):
        super().__init__(
            name="risk_parity_factor",
            symbols=symbols,
            lookback=lookback,
            **kwargs
        )
        self.vol_lookback = vol_lookback
        
        self.factors = {
            "momentum": MomentumAlpha(lookback=lookback),
            "mean_reversion": MeanReversionAlpha(lookback=lookback),
        }
        
        self._factor_history: Dict[str, List[float]] = {
            name: [] for name in self.factors
        }
        
    def generate_signals(self, data: pd.DataFrame) -> Dict[str, float]:
        """Generate risk parity weighted factor signals"""
        # Compute factor signals
        current_signals = {}
        for name, model in self.factors.items():
            signal = model.compute(data)
            current = signal.iloc[-1] if isinstance(signal, pd.Series) else signal
            current_signals[name] = current
            self._factor_history[name].append(current)
            
        # Calculate factor volatilities
        weights = {}
        inv_vols = {}
        
        for name in self.factors:
            history = self._factor_history[name][-self.vol_lookback:]
            if len(history) >= 10:
                vol = np.std(history) + 1e-8
                inv_vols[name] = 1 / vol
            else:
                inv_vols[name] = 1
                
        # Normalize weights (risk parity)
        total_inv_vol = sum(inv_vols.values())
        for name in inv_vols:
            weights[name] = inv_vols[name] / total_inv_vol
            
        # Combine
        combined = sum(
            weights[name] * current_signals[name] 
            for name in current_signals
        )
        
        return {symbol: combined for symbol in self.symbols}

