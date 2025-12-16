"""Momentum Trading Strategies"""

import numpy as np
import pandas as pd
from typing import Dict, List, Optional
from alpha.strategies.base import BaseStrategy
from alpha.models.momentum import MomentumAlpha, AdaptiveMomentumAlpha


class MomentumStrategy(BaseStrategy):
    """
    Momentum trading strategy.
    
    Goes long assets with strong positive momentum and
    short assets with strong negative momentum.
    """
    
    def __init__(
        self,
        symbols: List[str],
        lookback: int = 20,
        threshold: float = 0.02,
        momentum_type: str = "composite",
        use_adaptive: bool = False,
        **kwargs
    ):
        super().__init__(
            name="momentum_strategy",
            symbols=symbols,
            lookback=lookback,
            **kwargs
        )
        self.threshold = threshold
        self.momentum_type = momentum_type
        self.use_adaptive = use_adaptive
        
        # Initialize alpha model
        if use_adaptive:
            self.alpha = AdaptiveMomentumAlpha(
                base_lookback=lookback,
                min_lookback=5,
                max_lookback=60,
            )
        else:
            self.alpha = MomentumAlpha(
                lookback=lookback,
                momentum_type=momentum_type,
            )
            
    def generate_signals(self, data: pd.DataFrame) -> Dict[str, float]:
        """Generate momentum signals"""
        signals = {}
        
        # Single asset mode
        if len(self.symbols) == 1 or 'close' in data.columns or 'Close' in data.columns:
            signal = self.alpha.compute(data)
            
            # Apply threshold
            current_signal = signal.iloc[-1] if isinstance(signal, pd.Series) else signal
            
            if abs(current_signal) < self.threshold:
                current_signal = 0
                
            for symbol in self.symbols:
                signals[symbol] = current_signal
        else:
            # Multi-asset mode
            for symbol in self.symbols:
                if symbol in data.columns:
                    symbol_data = pd.DataFrame({'close': data[symbol]})
                    signal = self.alpha.compute(symbol_data)
                    current_signal = signal.iloc[-1] if isinstance(signal, pd.Series) else signal
                    
                    if abs(current_signal) < self.threshold:
                        current_signal = 0
                        
                    signals[symbol] = current_signal
                    
        return signals


class TrendFollowingStrategy(BaseStrategy):
    """
    Trend following strategy using multiple timeframes.
    
    Combines short, medium, and long-term trend signals
    for robust trend detection.
    """
    
    def __init__(
        self,
        symbols: List[str],
        short_period: int = 10,
        medium_period: int = 30,
        long_period: int = 60,
        **kwargs
    ):
        super().__init__(
            name="trend_following",
            symbols=symbols,
            lookback=long_period,
            **kwargs
        )
        self.short_period = short_period
        self.medium_period = medium_period
        self.long_period = long_period
        
    def generate_signals(self, data: pd.DataFrame) -> Dict[str, float]:
        """Generate trend following signals"""
        signals = {}
        close = data['close'] if 'close' in data.columns else data['Close']
        
        # Calculate moving averages
        ma_short = close.rolling(self.short_period).mean()
        ma_medium = close.rolling(self.medium_period).mean()
        ma_long = close.rolling(self.long_period).mean()
        
        # Trend signals
        short_trend = np.sign(ma_short.iloc[-1] - ma_medium.iloc[-1])
        long_trend = np.sign(ma_medium.iloc[-1] - ma_long.iloc[-1])
        
        # Price position relative to MAs
        price_vs_short = (close.iloc[-1] - ma_short.iloc[-1]) / (ma_short.iloc[-1] + 1e-8)
        price_vs_long = (close.iloc[-1] - ma_long.iloc[-1]) / (ma_long.iloc[-1] + 1e-8)
        
        # Combined signal
        trend_alignment = (short_trend + long_trend) / 2
        price_signal = np.tanh((price_vs_short + price_vs_long) * 10)
        
        combined_signal = 0.6 * trend_alignment + 0.4 * price_signal
        
        for symbol in self.symbols:
            signals[symbol] = combined_signal
            
        return signals


class BreakoutStrategy(BaseStrategy):
    """
    Breakout strategy that enters on price breakouts from ranges.
    
    Uses Donchian channels and volatility-adjusted breakout levels.
    """
    
    def __init__(
        self,
        symbols: List[str],
        lookback: int = 20,
        atr_multiplier: float = 2.0,
        **kwargs
    ):
        super().__init__(
            name="breakout",
            symbols=symbols,
            lookback=lookback,
            **kwargs
        )
        self.atr_multiplier = atr_multiplier
        
    def generate_signals(self, data: pd.DataFrame) -> Dict[str, float]:
        """Generate breakout signals"""
        signals = {}
        
        high = data['high'] if 'high' in data.columns else data.get('High', data['close'])
        low = data['low'] if 'low' in data.columns else data.get('Low', data['close'])
        close = data['close'] if 'close' in data.columns else data['Close']
        
        # Donchian channels
        upper_channel = high.rolling(self.lookback).max()
        lower_channel = low.rolling(self.lookback).min()
        
        # ATR for volatility adjustment
        tr = pd.concat([
            high - low,
            (high - close.shift()).abs(),
            (low - close.shift()).abs()
        ], axis=1).max(axis=1)
        atr = tr.rolling(self.lookback).mean()
        
        # Breakout detection
        upper_break = close.iloc[-1] > upper_channel.iloc[-2]
        lower_break = close.iloc[-1] < lower_channel.iloc[-2]
        
        # Signal strength based on breakout magnitude
        if upper_break:
            break_magnitude = (close.iloc[-1] - upper_channel.iloc[-2]) / (atr.iloc[-1] + 1e-8)
            signal = min(1.0, break_magnitude / self.atr_multiplier)
        elif lower_break:
            break_magnitude = (lower_channel.iloc[-2] - close.iloc[-1]) / (atr.iloc[-1] + 1e-8)
            signal = max(-1.0, -break_magnitude / self.atr_multiplier)
        else:
            # No breakout - maintain reduced signal based on channel position
            channel_mid = (upper_channel.iloc[-1] + lower_channel.iloc[-1]) / 2
            channel_width = upper_channel.iloc[-1] - lower_channel.iloc[-1]
            position = (close.iloc[-1] - channel_mid) / (channel_width / 2 + 1e-8)
            signal = position * 0.3  # Reduced signal when in range
            
        for symbol in self.symbols:
            signals[symbol] = signal
            
        return signals

