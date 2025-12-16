"""Statistical Arbitrage Alpha Models"""

import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Tuple
from alpha.models.base import BaseAlpha


class StatArbAlpha(BaseAlpha):
    """
    Statistical Arbitrage alpha model.
    
    Implements pairs trading and spread-based strategies:
    - Cointegration-based pair selection
    - Spread z-score signals
    - Half-life estimation for mean reversion
    """
    
    def __init__(
        self,
        lookback: int = 60,
        z_entry: float = 2.0,
        z_exit: float = 0.5,
        half_life_max: int = 30,
        **kwargs
    ):
        super().__init__(name="stat_arb", lookback=lookback, **kwargs)
        self.z_entry = z_entry
        self.z_exit = z_exit
        self.half_life_max = half_life_max
        
    def compute(self, data: pd.DataFrame) -> pd.Series:
        """
        Compute stat arb signal.
        
        For single series: compute mean reversion signal
        For multiple series: compute pairs trading signals
        """
        if isinstance(data, pd.Series) or len(data.columns) <= 2:
            return self._single_asset_signal(data)
        else:
            return self._pairs_signal(data)
            
    def _single_asset_signal(self, data: pd.DataFrame) -> pd.Series:
        """Mean reversion signal for single asset"""
        close = data['close'] if 'close' in data.columns else data['Close']
        
        # Estimate mean reversion parameters
        half_life = self._estimate_half_life(close)
        
        # Use half-life for lookback if valid
        effective_lookback = min(int(half_life), self.lookback) if half_life > 0 else self.lookback
        
        # Z-score
        ma = close.rolling(effective_lookback).mean()
        std = close.rolling(effective_lookback).std()
        z_score = (close - ma) / (std + 1e-8)
        
        # Generate signal
        signal = pd.Series(0, index=close.index)
        signal[z_score > self.z_entry] = -1  # Sell when overbought
        signal[z_score < -self.z_entry] = 1  # Buy when oversold
        signal[(z_score.abs() < self.z_exit) & (signal.shift(1) != 0)] = 0  # Exit
        
        # Forward fill positions
        signal = signal.replace(0, np.nan).ffill().fillna(0)
        
        return signal
    
    def _pairs_signal(self, data: pd.DataFrame) -> pd.Series:
        """
        Generate pairs trading signals for multiple assets.
        Returns average signal across best pairs.
        """
        # Find cointegrated pairs
        pairs = self._find_cointegrated_pairs(data)
        
        if not pairs:
            return pd.Series(0, index=data.index)
            
        all_signals = []
        
        for asset1, asset2, hedge_ratio in pairs:
            spread = data[asset1] - hedge_ratio * data[asset2]
            
            # Z-score of spread
            spread_ma = spread.rolling(self.lookback).mean()
            spread_std = spread.rolling(self.lookback).std()
            z_score = (spread - spread_ma) / (spread_std + 1e-8)
            
            # Signal for asset1 (inverse for asset2)
            signal = -np.tanh(z_score / self.z_entry)
            all_signals.append(signal)
            
        # Combine signals
        return pd.concat(all_signals, axis=1).mean(axis=1)
    
    def _estimate_half_life(self, series: pd.Series) -> float:
        """
        Estimate half-life of mean reversion using OLS regression.
        
        Model: dX = theta * (mu - X) * dt
        Half-life = ln(2) / theta
        """
        log_price = np.log(series)
        lag_price = log_price.shift(1)
        delta_price = log_price - lag_price
        
        # Remove NaN
        valid_idx = ~(delta_price.isna() | lag_price.isna())
        y = delta_price[valid_idx].values
        x = lag_price[valid_idx].values
        
        if len(y) < 20:
            return self.lookback
            
        # OLS regression
        x_mean = x.mean()
        y_mean = y.mean()
        
        beta = np.sum((x - x_mean) * (y - y_mean)) / (np.sum((x - x_mean) ** 2) + 1e-8)
        
        if beta >= 0:
            return -1  # No mean reversion
            
        theta = -beta
        half_life = np.log(2) / theta
        
        return min(half_life, self.half_life_max)
    
    def _find_cointegrated_pairs(
        self, 
        data: pd.DataFrame, 
        p_value_threshold: float = 0.05
    ) -> List[Tuple[str, str, float]]:
        """
        Find cointegrated pairs using Engle-Granger test.
        
        Returns list of (asset1, asset2, hedge_ratio) tuples.
        """
        try:
            from statsmodels.tsa.stattools import coint
        except ImportError:
            return []
            
        pairs = []
        assets = data.columns.tolist()
        n = len(assets)
        
        for i in range(n):
            for j in range(i + 1, n):
                asset1, asset2 = assets[i], assets[j]
                
                try:
                    # Test cointegration
                    score, p_value, _ = coint(data[asset1], data[asset2])
                    
                    if p_value < p_value_threshold:
                        # Estimate hedge ratio
                        hedge_ratio = self._estimate_hedge_ratio(
                            data[asset1], data[asset2]
                        )
                        pairs.append((asset1, asset2, hedge_ratio))
                except Exception:
                    continue
                    
        return pairs
    
    def _estimate_hedge_ratio(self, y: pd.Series, x: pd.Series) -> float:
        """Estimate hedge ratio using OLS"""
        x_valid = x.dropna()
        y_valid = y.loc[x_valid.index].dropna()
        common_idx = x_valid.index.intersection(y_valid.index)
        
        x_vals = x.loc[common_idx].values
        y_vals = y.loc[common_idx].values
        
        # OLS: y = beta * x + alpha
        x_mean = x_vals.mean()
        y_mean = y_vals.mean()
        
        beta = np.sum((x_vals - x_mean) * (y_vals - y_mean)) / (
            np.sum((x_vals - x_mean) ** 2) + 1e-8
        )
        
        return beta


class KalmanFilterAlpha(BaseAlpha):
    """
    Kalman Filter based alpha for dynamic hedge ratio estimation
    and spread trading.
    """
    
    def __init__(
        self,
        lookback: int = 60,
        observation_covariance: float = 1.0,
        transition_covariance: float = 0.01,
        **kwargs
    ):
        super().__init__(name="kalman_filter", lookback=lookback, **kwargs)
        self.observation_covariance = observation_covariance
        self.transition_covariance = transition_covariance
        
    def compute(self, data: pd.DataFrame) -> pd.Series:
        """Compute Kalman Filter alpha"""
        close = data['close'] if 'close' in data.columns else data['Close']
        
        # Use Kalman filter to estimate dynamic mean
        filtered_mean = self._kalman_filter(close)
        
        # Generate signal based on deviation from filtered mean
        deviation = (close - filtered_mean) / (close.rolling(20).std() + 1e-8)
        signal = -np.tanh(deviation / 2)
        
        return signal
    
    def _kalman_filter(self, series: pd.Series) -> pd.Series:
        """Apply Kalman filter for state estimation"""
        n = len(series)
        
        # Initialize state
        x = series.iloc[0]  # State estimate
        P = 1.0  # State covariance
        
        Q = self.transition_covariance  # Process noise
        R = self.observation_covariance  # Observation noise
        
        filtered = np.zeros(n)
        filtered[0] = x
        
        for i in range(1, n):
            # Prediction step
            x_pred = x
            P_pred = P + Q
            
            # Update step
            y = series.iloc[i]
            K = P_pred / (P_pred + R)  # Kalman gain
            x = x_pred + K * (y - x_pred)
            P = (1 - K) * P_pred
            
            filtered[i] = x
            
        return pd.Series(filtered, index=series.index)


class SpreadTradingAlpha(BaseAlpha):
    """
    Spread trading alpha for known asset pairs or baskets.
    """
    
    def __init__(
        self,
        lookback: int = 20,
        spread_weights: Optional[Dict[str, float]] = None,
        z_threshold: float = 2.0,
        **kwargs
    ):
        super().__init__(name="spread_trading", lookback=lookback, **kwargs)
        self.spread_weights = spread_weights or {}
        self.z_threshold = z_threshold
        
    def compute(self, data: pd.DataFrame) -> pd.Series:
        """Compute spread trading signal"""
        if not self.spread_weights:
            # Default: use first two columns
            cols = data.columns[:2]
            if len(cols) < 2:
                close = data['close'] if 'close' in data.columns else data['Close']
                return pd.Series(0, index=close.index)
            self.spread_weights = {cols[0]: 1, cols[1]: -1}
            
        # Compute spread
        spread = pd.Series(0, index=data.index)
        for asset, weight in self.spread_weights.items():
            if asset in data.columns:
                spread += weight * data[asset]
                
        # Z-score
        spread_ma = spread.rolling(self.lookback).mean()
        spread_std = spread.rolling(self.lookback).std()
        z_score = (spread - spread_ma) / (spread_std + 1e-8)
        
        # Signal
        signal = -np.tanh(z_score / self.z_threshold)
        
        return signal
    
    def analyze_spread(self, data: pd.DataFrame) -> Dict[str, float]:
        """Analyze spread characteristics"""
        if not self.spread_weights:
            return {}
            
        spread = pd.Series(0, index=data.index)
        for asset, weight in self.spread_weights.items():
            if asset in data.columns:
                spread += weight * data[asset]
                
        # Statistics
        adf_stat = self._adf_test(spread)
        half_life = self._estimate_half_life(spread)
        
        return {
            "mean": spread.mean(),
            "std": spread.std(),
            "adf_statistic": adf_stat,
            "half_life": half_life,
            "current_z": (spread.iloc[-1] - spread.mean()) / (spread.std() + 1e-8),
        }
    
    def _adf_test(self, series: pd.Series) -> float:
        """Augmented Dickey-Fuller test statistic"""
        try:
            from statsmodels.tsa.stattools import adfuller
            result = adfuller(series.dropna())
            return result[0]
        except Exception:
            return 0.0
            
    def _estimate_half_life(self, series: pd.Series) -> float:
        """Estimate half-life of mean reversion"""
        log_price = np.log(series.abs() + 1)
        lag_price = log_price.shift(1)
        delta_price = log_price - lag_price
        
        valid_idx = ~(delta_price.isna() | lag_price.isna())
        y = delta_price[valid_idx].values
        x = lag_price[valid_idx].values
        
        if len(y) < 20:
            return self.lookback
            
        x_mean = x.mean()
        y_mean = y.mean()
        
        beta = np.sum((x - x_mean) * (y - y_mean)) / (np.sum((x - x_mean) ** 2) + 1e-8)
        
        if beta >= 0:
            return -1
            
        return np.log(2) / (-beta)

