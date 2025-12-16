"""Mean Reversion Alpha Models"""

import numpy as np
import pandas as pd
from typing import Optional, Tuple
from alpha.models.base import BaseAlpha


class MeanReversionAlpha(BaseAlpha):
    """
    Mean reversion alpha model.
    
    Identifies overbought/oversold conditions using:
    - Z-score deviation from moving average
    - Bollinger Bands
    - Ornstein-Uhlenbeck process parameters
    """
    
    def __init__(
        self,
        lookback: int = 20,
        z_threshold: float = 2.0,
        reversion_type: str = "zscore",
        **kwargs
    ):
        super().__init__(name="mean_reversion", lookback=lookback, **kwargs)
        self.z_threshold = z_threshold
        self.reversion_type = reversion_type
        
    def compute(self, data: pd.DataFrame) -> pd.Series:
        """Compute mean reversion alpha"""
        close = data['close'] if 'close' in data.columns else data['Close']
        
        if self.reversion_type == "zscore":
            return self._zscore_reversion(close)
        elif self.reversion_type == "bollinger":
            return self._bollinger_reversion(close)
        elif self.reversion_type == "ou":
            return self._ou_reversion(close)
        else:
            return self._composite_reversion(close)
            
    def _zscore_reversion(self, close: pd.Series) -> pd.Series:
        """Z-score based mean reversion"""
        ma = close.rolling(self.lookback).mean()
        std = close.rolling(self.lookback).std()
        
        z_score = (close - ma) / (std + 1e-8)
        
        # Signal is inverse of z-score (buy oversold, sell overbought)
        signal = -np.tanh(z_score / self.z_threshold)
        return signal
    
    def _bollinger_reversion(self, close: pd.Series, num_std: float = 2.0) -> pd.Series:
        """Bollinger Bands based mean reversion"""
        ma = close.rolling(self.lookback).mean()
        std = close.rolling(self.lookback).std()
        
        upper = ma + num_std * std
        lower = ma - num_std * std
        
        # Position within bands: -1 at upper, +1 at lower
        band_position = (close - ma) / (num_std * std + 1e-8)
        signal = -np.tanh(band_position)
        
        return signal
    
    def _ou_reversion(self, close: pd.Series) -> pd.Series:
        """
        Ornstein-Uhlenbeck process based mean reversion.
        Estimates mean reversion speed and equilibrium level.
        """
        log_price = np.log(close)
        
        # Estimate OU parameters using regression
        # dX = theta * (mu - X) * dt + sigma * dW
        dx = log_price.diff()
        x_lag = log_price.shift(1)
        
        # Rolling regression to estimate theta and mu
        window = self.lookback
        
        theta = pd.Series(index=close.index, dtype=float)
        mu = pd.Series(index=close.index, dtype=float)
        
        for i in range(window, len(close)):
            y = dx.iloc[i-window:i].dropna()
            x = x_lag.iloc[i-window:i].dropna()
            
            if len(y) < window - 1:
                continue
                
            # OLS: dx = a + b * x_lag
            x_mean = x.mean()
            y_mean = y.mean()
            
            b = ((x - x_mean) * (y - y_mean)).sum() / ((x - x_mean) ** 2).sum()
            a = y_mean - b * x_mean
            
            if b < 0:  # Mean reverting
                theta.iloc[i] = -b
                mu.iloc[i] = -a / b
                
        # Signal based on deviation from equilibrium
        deviation = log_price - mu
        half_life = np.log(2) / (theta + 1e-8)
        
        # Stronger signal when half-life is short and deviation is large
        signal = -deviation * theta / (theta.rolling(window).mean() + 1e-8)
        signal = np.tanh(signal)
        
        return signal
    
    def _composite_reversion(self, close: pd.Series) -> pd.Series:
        """Composite of multiple mean reversion signals"""
        zscore = self._zscore_reversion(close)
        bollinger = self._bollinger_reversion(close)
        ou = self._ou_reversion(close)
        
        # Weight by signal quality (inverse of volatility)
        composite = (zscore + bollinger + ou.fillna(0)) / 3
        return composite


class RSIMeanReversionAlpha(BaseAlpha):
    """
    RSI-based mean reversion for overbought/oversold detection.
    """
    
    def __init__(
        self,
        lookback: int = 14,
        overbought: float = 70,
        oversold: float = 30,
        **kwargs
    ):
        super().__init__(name="rsi_mean_reversion", lookback=lookback, **kwargs)
        self.overbought = overbought
        self.oversold = oversold
        
    def compute(self, data: pd.DataFrame) -> pd.Series:
        """Compute RSI mean reversion signal"""
        close = data['close'] if 'close' in data.columns else data['Close']
        
        delta = close.diff()
        gain = delta.where(delta > 0, 0)
        loss = (-delta).where(delta < 0, 0)
        
        avg_gain = gain.ewm(span=self.lookback, adjust=False).mean()
        avg_loss = loss.ewm(span=self.lookback, adjust=False).mean()
        
        rs = avg_gain / (avg_loss + 1e-8)
        rsi = 100 - (100 / (1 + rs))
        
        # Generate mean reversion signal
        signal = pd.Series(0, index=close.index)
        signal[rsi > self.overbought] = -(rsi[rsi > self.overbought] - self.overbought) / (100 - self.overbought)
        signal[rsi < self.oversold] = (self.oversold - rsi[rsi < self.oversold]) / self.oversold
        
        return signal


class BandsReversionAlpha(BaseAlpha):
    """
    Multi-band mean reversion using Keltner Channels and Bollinger Bands.
    """
    
    def __init__(
        self,
        lookback: int = 20,
        atr_period: int = 10,
        atr_multiplier: float = 2.0,
        bb_std: float = 2.0,
        **kwargs
    ):
        super().__init__(name="bands_reversion", lookback=lookback, **kwargs)
        self.atr_period = atr_period
        self.atr_multiplier = atr_multiplier
        self.bb_std = bb_std
        
    def compute(self, data: pd.DataFrame) -> pd.Series:
        """Compute multi-band mean reversion signal"""
        high = data['high'] if 'high' in data.columns else data['High']
        low = data['low'] if 'low' in data.columns else data['Low']
        close = data['close'] if 'close' in data.columns else data['Close']
        
        # Bollinger Bands
        bb_ma = close.rolling(self.lookback).mean()
        bb_std = close.rolling(self.lookback).std()
        bb_upper = bb_ma + self.bb_std * bb_std
        bb_lower = bb_ma - self.bb_std * bb_std
        
        # Keltner Channels (using ATR)
        tr = pd.concat([
            high - low,
            (high - close.shift()).abs(),
            (low - close.shift()).abs()
        ], axis=1).max(axis=1)
        atr = tr.rolling(self.atr_period).mean()
        
        kc_ma = close.ewm(span=self.lookback).mean()
        kc_upper = kc_ma + self.atr_multiplier * atr
        kc_lower = kc_ma - self.atr_multiplier * atr
        
        # Squeeze detection: BB inside KC indicates low volatility
        squeeze = (bb_upper < kc_upper) & (bb_lower > kc_lower)
        
        # Position signals
        bb_position = (close - bb_ma) / (self.bb_std * bb_std + 1e-8)
        kc_position = (close - kc_ma) / (self.atr_multiplier * atr + 1e-8)
        
        # Combined signal
        signal = -(bb_position + kc_position) / 2
        signal = np.tanh(signal)
        
        # Amplify signal during squeeze (volatility expansion expected)
        signal[squeeze] = signal[squeeze] * 1.5
        
        return np.clip(signal, -1, 1)

