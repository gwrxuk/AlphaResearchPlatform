"""Mean Reversion Trading Strategies"""

import numpy as np
import pandas as pd
from typing import Dict, List, Optional
from alpha.strategies.base import BaseStrategy
from alpha.models.mean_reversion import MeanReversionAlpha, RSIMeanReversionAlpha


class MeanReversionStrategy(BaseStrategy):
    """
    Mean reversion trading strategy.
    
    Buys oversold assets and sells overbought assets
    based on statistical measures.
    """
    
    def __init__(
        self,
        symbols: List[str],
        lookback: int = 20,
        z_entry: float = 2.0,
        z_exit: float = 0.5,
        reversion_type: str = "zscore",
        **kwargs
    ):
        super().__init__(
            name="mean_reversion_strategy",
            symbols=symbols,
            lookback=lookback,
            **kwargs
        )
        self.z_entry = z_entry
        self.z_exit = z_exit
        
        self.alpha = MeanReversionAlpha(
            lookback=lookback,
            z_threshold=z_entry,
            reversion_type=reversion_type,
        )
        
        # Track positions for exit logic
        self._in_position: Dict[str, bool] = {}
        
    def generate_signals(self, data: pd.DataFrame) -> Dict[str, float]:
        """Generate mean reversion signals"""
        signals = {}
        close = data['close'] if 'close' in data.columns else data['Close']
        
        # Get alpha signal
        alpha_signal = self.alpha.compute(data)
        current_alpha = alpha_signal.iloc[-1] if isinstance(alpha_signal, pd.Series) else alpha_signal
        
        # Calculate z-score for entry/exit logic
        ma = close.rolling(self.lookback).mean()
        std = close.rolling(self.lookback).std()
        z_score = (close.iloc[-1] - ma.iloc[-1]) / (std.iloc[-1] + 1e-8)
        
        for symbol in self.symbols:
            in_position = self._in_position.get(symbol, False)
            
            if not in_position:
                # Entry conditions
                if abs(z_score) >= self.z_entry:
                    signals[symbol] = current_alpha
                    self._in_position[symbol] = True
                else:
                    signals[symbol] = 0
            else:
                # Exit conditions
                if abs(z_score) <= self.z_exit:
                    signals[symbol] = 0
                    self._in_position[symbol] = False
                else:
                    # Hold position with reduced signal
                    signals[symbol] = current_alpha * 0.8
                    
        return signals


class RSIMeanReversionStrategy(BaseStrategy):
    """
    RSI-based mean reversion strategy.
    
    Uses RSI for overbought/oversold detection with
    optional divergence confirmation.
    """
    
    def __init__(
        self,
        symbols: List[str],
        rsi_period: int = 14,
        overbought: float = 70,
        oversold: float = 30,
        use_divergence: bool = True,
        **kwargs
    ):
        super().__init__(
            name="rsi_mean_reversion",
            symbols=symbols,
            lookback=rsi_period,
            **kwargs
        )
        self.rsi_period = rsi_period
        self.overbought = overbought
        self.oversold = oversold
        self.use_divergence = use_divergence
        
        self.alpha = RSIMeanReversionAlpha(
            lookback=rsi_period,
            overbought=overbought,
            oversold=oversold,
        )
        
    def generate_signals(self, data: pd.DataFrame) -> Dict[str, float]:
        """Generate RSI mean reversion signals"""
        signals = {}
        close = data['close'] if 'close' in data.columns else data['Close']
        
        # Calculate RSI
        rsi = self._calculate_rsi(close)
        current_rsi = rsi.iloc[-1]
        
        # Get alpha signal
        alpha_signal = self.alpha.compute(data)
        current_alpha = alpha_signal.iloc[-1] if isinstance(alpha_signal, pd.Series) else alpha_signal
        
        # Check for divergence if enabled
        divergence_multiplier = 1.0
        if self.use_divergence:
            divergence = self._detect_divergence(close, rsi)
            divergence_multiplier = 1.5 if divergence else 1.0
            
        # Generate signal
        final_signal = current_alpha * divergence_multiplier
        
        for symbol in self.symbols:
            signals[symbol] = np.clip(final_signal, -1, 1)
            
        return signals
    
    def _calculate_rsi(self, close: pd.Series) -> pd.Series:
        """Calculate RSI"""
        delta = close.diff()
        gain = delta.where(delta > 0, 0)
        loss = (-delta).where(delta < 0, 0)
        
        avg_gain = gain.ewm(span=self.rsi_period, adjust=False).mean()
        avg_loss = loss.ewm(span=self.rsi_period, adjust=False).mean()
        
        rs = avg_gain / (avg_loss + 1e-8)
        return 100 - (100 / (1 + rs))
    
    def _detect_divergence(
        self, 
        price: pd.Series, 
        rsi: pd.Series,
        lookback: int = 14
    ) -> bool:
        """Detect price/RSI divergence"""
        # Get recent highs and lows
        recent_price = price.tail(lookback)
        recent_rsi = rsi.tail(lookback)
        
        # Bullish divergence: price makes lower low, RSI makes higher low
        price_lower_low = recent_price.iloc[-1] < recent_price.min()
        rsi_higher_low = recent_rsi.iloc[-1] > recent_rsi.min()
        bullish_div = price_lower_low and rsi_higher_low
        
        # Bearish divergence: price makes higher high, RSI makes lower high
        price_higher_high = recent_price.iloc[-1] > recent_price.max()
        rsi_lower_high = recent_rsi.iloc[-1] < recent_rsi.max()
        bearish_div = price_higher_high and rsi_lower_high
        
        return bullish_div or bearish_div


class BollingerBandStrategy(BaseStrategy):
    """
    Bollinger Band mean reversion strategy.
    
    Trades reversals at band extremes with volatility-adjusted sizing.
    """
    
    def __init__(
        self,
        symbols: List[str],
        lookback: int = 20,
        num_std: float = 2.0,
        squeeze_threshold: float = 0.5,
        **kwargs
    ):
        super().__init__(
            name="bollinger_band",
            symbols=symbols,
            lookback=lookback,
            **kwargs
        )
        self.num_std = num_std
        self.squeeze_threshold = squeeze_threshold
        
    def generate_signals(self, data: pd.DataFrame) -> Dict[str, float]:
        """Generate Bollinger Band signals"""
        signals = {}
        close = data['close'] if 'close' in data.columns else data['Close']
        
        # Calculate Bollinger Bands
        ma = close.rolling(self.lookback).mean()
        std = close.rolling(self.lookback).std()
        
        upper = ma + self.num_std * std
        lower = ma - self.num_std * std
        
        # Bandwidth for squeeze detection
        bandwidth = (upper - lower) / ma
        bandwidth_percentile = bandwidth.rolling(100).apply(
            lambda x: pd.Series(x).rank(pct=True).iloc[-1] if len(x) > 0 else 0.5,
            raw=False
        )
        
        # Position within bands
        position = (close.iloc[-1] - ma.iloc[-1]) / (self.num_std * std.iloc[-1] + 1e-8)
        
        # Mean reversion signal
        signal = -np.tanh(position)
        
        # Reduce signal during squeeze (low volatility)
        if bandwidth_percentile.iloc[-1] < self.squeeze_threshold:
            signal *= 0.5
        else:
            # Amplify signal when volatility is expanding
            signal *= 1.2
            
        signal = np.clip(signal, -1, 1)
        
        for symbol in self.symbols:
            signals[symbol] = signal
            
        return signals

