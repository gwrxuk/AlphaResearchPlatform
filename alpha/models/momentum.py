"""Momentum Alpha Models"""

import numpy as np
import pandas as pd
from typing import Optional
from alpha.models.base import BaseAlpha


class MomentumAlpha(BaseAlpha):
    """
    Momentum-based alpha model.
    
    Captures trending behavior using various momentum indicators:
    - Price momentum (returns over lookback period)
    - Rate of change (ROC)
    - Relative Strength Index (RSI)
    - Moving Average Convergence Divergence (MACD)
    """
    
    def __init__(
        self,
        lookback: int = 20,
        fast_period: int = 12,
        slow_period: int = 26,
        signal_period: int = 9,
        momentum_type: str = "composite",
        **kwargs
    ):
        super().__init__(name="momentum", lookback=lookback, **kwargs)
        self.fast_period = fast_period
        self.slow_period = slow_period
        self.signal_period = signal_period
        self.momentum_type = momentum_type
        
    def compute(self, data: pd.DataFrame) -> pd.Series:
        """Compute momentum alpha"""
        close = data['close'] if 'close' in data.columns else data['Close']
        
        if self.momentum_type == "price":
            return self._price_momentum(close)
        elif self.momentum_type == "rsi":
            return self._rsi_momentum(close)
        elif self.momentum_type == "macd":
            return self._macd_momentum(close)
        else:  # composite
            return self._composite_momentum(close)
    
    def _price_momentum(self, close: pd.Series) -> pd.Series:
        """Simple price momentum (returns)"""
        returns = close.pct_change(self.lookback)
        return returns
    
    def _rsi_momentum(self, close: pd.Series, period: Optional[int] = None) -> pd.Series:
        """RSI-based momentum, normalized to [-1, 1]"""
        period = period or self.lookback
        delta = close.diff()
        
        gain = delta.where(delta > 0, 0)
        loss = (-delta).where(delta < 0, 0)
        
        avg_gain = gain.ewm(span=period, adjust=False).mean()
        avg_loss = loss.ewm(span=period, adjust=False).mean()
        
        rs = avg_gain / (avg_loss + 1e-8)
        rsi = 100 - (100 / (1 + rs))
        
        # Normalize RSI from [0, 100] to [-1, 1]
        return (rsi - 50) / 50
    
    def _macd_momentum(self, close: pd.Series) -> pd.Series:
        """MACD-based momentum signal"""
        ema_fast = close.ewm(span=self.fast_period, adjust=False).mean()
        ema_slow = close.ewm(span=self.slow_period, adjust=False).mean()
        
        macd_line = ema_fast - ema_slow
        signal_line = macd_line.ewm(span=self.signal_period, adjust=False).mean()
        
        # MACD histogram normalized by price
        histogram = (macd_line - signal_line) / close
        return histogram
    
    def _composite_momentum(self, close: pd.Series) -> pd.Series:
        """Composite momentum combining multiple signals"""
        # Price momentum
        price_mom = self._price_momentum(close)
        price_mom_norm = np.tanh(price_mom * 10)  # Scale and normalize
        
        # RSI momentum
        rsi_mom = self._rsi_momentum(close)
        
        # MACD momentum
        macd_mom = self._macd_momentum(close)
        macd_mom_norm = np.tanh(macd_mom * 100)
        
        # Rate of change momentum (shorter term)
        roc = close.pct_change(self.lookback // 2)
        roc_norm = np.tanh(roc * 10)
        
        # Combine with equal weights
        composite = (price_mom_norm + rsi_mom + macd_mom_norm + roc_norm) / 4
        
        return composite


class AdaptiveMomentumAlpha(BaseAlpha):
    """
    Adaptive momentum that adjusts lookback based on volatility regime.
    
    Uses volatility clustering to determine optimal momentum lookback:
    - High volatility: shorter lookback (faster adaptation)
    - Low volatility: longer lookback (more stable signals)
    """
    
    def __init__(
        self,
        base_lookback: int = 20,
        min_lookback: int = 5,
        max_lookback: int = 60,
        vol_window: int = 20,
        **kwargs
    ):
        super().__init__(name="adaptive_momentum", lookback=base_lookback, **kwargs)
        self.base_lookback = base_lookback
        self.min_lookback = min_lookback
        self.max_lookback = max_lookback
        self.vol_window = vol_window
        
    def compute(self, data: pd.DataFrame) -> pd.Series:
        """Compute adaptive momentum with dynamic lookback"""
        close = data['close'] if 'close' in data.columns else data['Close']
        
        # Calculate rolling volatility
        returns = close.pct_change()
        vol = returns.rolling(self.vol_window).std()
        vol_percentile = vol.rolling(252).apply(
            lambda x: pd.Series(x).rank(pct=True).iloc[-1], raw=False
        )
        
        # Adaptive lookback: inverse relationship with volatility
        adaptive_lookback = (
            self.max_lookback - 
            (self.max_lookback - self.min_lookback) * vol_percentile
        ).fillna(self.base_lookback).astype(int)
        
        # Compute momentum with adaptive lookback
        momentum = pd.Series(index=close.index, dtype=float)
        
        for i in range(len(close)):
            if i < self.max_lookback:
                momentum.iloc[i] = np.nan
                continue
                
            lb = int(adaptive_lookback.iloc[i])
            momentum.iloc[i] = (close.iloc[i] / close.iloc[i - lb]) - 1
            
        return momentum


class CrossSectionalMomentumAlpha(BaseAlpha):
    """
    Cross-sectional momentum for multi-asset universes.
    
    Ranks assets by their momentum and generates long/short signals
    based on relative performance.
    """
    
    def __init__(
        self,
        lookback: int = 20,
        skip_period: int = 1,
        top_pct: float = 0.2,
        bottom_pct: float = 0.2,
        **kwargs
    ):
        super().__init__(name="cross_sectional_momentum", lookback=lookback, **kwargs)
        self.skip_period = skip_period
        self.top_pct = top_pct
        self.bottom_pct = bottom_pct
        
    def compute(self, data: pd.DataFrame) -> pd.Series:
        """
        Compute cross-sectional momentum.
        
        Args:
            data: DataFrame with multiple assets as columns
            
        Returns:
            Series with cross-sectional momentum scores
        """
        # If single asset, use time-series momentum
        if isinstance(data, pd.Series) or len(data.columns) == 1:
            close = data if isinstance(data, pd.Series) else data.iloc[:, 0]
            returns = close.pct_change(self.lookback)
            return returns
            
        # Multi-asset: compute returns excluding recent period
        returns = data.pct_change(self.lookback - self.skip_period).shift(self.skip_period)
        
        # Rank assets cross-sectionally
        ranks = returns.rank(axis=1, pct=True)
        
        # Generate signals: long top performers, short bottom performers
        signals = pd.DataFrame(0, index=ranks.index, columns=ranks.columns)
        signals[ranks >= (1 - self.top_pct)] = 1
        signals[ranks <= self.bottom_pct] = -1
        
        # Normalize to sum to zero (dollar neutral)
        row_sums = signals.abs().sum(axis=1)
        signals = signals.div(row_sums.replace(0, 1), axis=0)
        
        return signals.mean(axis=1)  # Return average signal

