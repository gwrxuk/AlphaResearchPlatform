"""Time Series Analysis Module"""

import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass


@dataclass
class TimeSeriesStats:
    """Container for time series statistics"""
    mean: float
    std: float
    skewness: float
    kurtosis: float
    adf_statistic: float
    adf_pvalue: float
    half_life: float
    hurst_exponent: float
    autocorrelation: Dict[int, float]


class TimeSeriesAnalysis:
    """
    Time series analysis tools for quantitative research.
    
    Includes:
    - Stationarity tests
    - Mean reversion analysis
    - Regime detection
    - Cointegration testing
    """
    
    def analyze(self, series: pd.Series) -> TimeSeriesStats:
        """Compute comprehensive time series statistics"""
        # Basic stats
        mean = series.mean()
        std = series.std()
        skew = series.skew()
        kurt = series.kurtosis()
        
        # Stationarity test
        adf_stat, adf_pval = self.adf_test(series)
        
        # Mean reversion
        half_life = self.calculate_half_life(series)
        
        # Long-memory
        hurst = self.calculate_hurst_exponent(series)
        
        # Autocorrelation
        acf = {}
        for lag in [1, 5, 10, 20]:
            acf[lag] = series.autocorr(lag=lag)
            
        return TimeSeriesStats(
            mean=mean,
            std=std,
            skewness=skew,
            kurtosis=kurt,
            adf_statistic=adf_stat,
            adf_pvalue=adf_pval,
            half_life=half_life,
            hurst_exponent=hurst,
            autocorrelation=acf,
        )
    
    def adf_test(self, series: pd.Series) -> Tuple[float, float]:
        """
        Augmented Dickey-Fuller test for stationarity.
        
        Returns:
            Tuple of (test_statistic, p_value)
        """
        try:
            from statsmodels.tsa.stattools import adfuller
            result = adfuller(series.dropna())
            return result[0], result[1]
        except ImportError:
            # Simple alternative
            return self._simple_adf(series)
    
    def _simple_adf(self, series: pd.Series) -> Tuple[float, float]:
        """Simple ADF-like test without statsmodels"""
        y = series.dropna().values
        n = len(y)
        
        if n < 20:
            return 0.0, 1.0
            
        # Regression: dy = alpha + beta * y_{t-1} + error
        dy = np.diff(y)
        y_lag = y[:-1]
        
        # OLS for beta
        x_mean = y_lag.mean()
        y_mean = dy.mean()
        
        beta = np.sum((y_lag - x_mean) * (dy - y_mean)) / (np.sum((y_lag - x_mean) ** 2) + 1e-8)
        
        # T-statistic
        residuals = dy - (y_mean + beta * (y_lag - x_mean))
        se = np.sqrt(np.sum(residuals ** 2) / (n - 2))
        se_beta = se / (np.sqrt(np.sum((y_lag - x_mean) ** 2)) + 1e-8)
        
        t_stat = beta / (se_beta + 1e-8)
        
        # Approximate p-value (simplified)
        if t_stat < -2.86:
            p_value = 0.05
        elif t_stat < -1.94:
            p_value = 0.10
        else:
            p_value = 0.50
            
        return t_stat, p_value
    
    def calculate_half_life(self, series: pd.Series) -> float:
        """
        Calculate half-life of mean reversion.
        
        Uses Ornstein-Uhlenbeck model:
        dX = theta * (mu - X) * dt + sigma * dW
        Half-life = ln(2) / theta
        """
        log_series = np.log(series.dropna())
        lag = log_series.shift(1)
        delta = log_series - lag
        
        # Remove NaN
        valid = ~(delta.isna() | lag.isna())
        y = delta[valid].values
        x = lag[valid].values
        
        if len(y) < 20:
            return -1  # Not enough data
            
        # OLS regression
        x_mean = x.mean()
        y_mean = y.mean()
        
        beta = np.sum((x - x_mean) * (y - y_mean)) / (np.sum((x - x_mean) ** 2) + 1e-8)
        
        if beta >= 0:
            return -1  # No mean reversion
            
        theta = -beta
        half_life = np.log(2) / theta
        
        return half_life
    
    def calculate_hurst_exponent(
        self, 
        series: pd.Series, 
        max_lag: int = 100
    ) -> float:
        """
        Calculate Hurst exponent for long-memory detection.
        
        H < 0.5: Mean reverting
        H = 0.5: Random walk
        H > 0.5: Trending
        """
        ts = series.dropna().values
        n = len(ts)
        
        if n < max_lag * 2:
            max_lag = n // 4
            
        if max_lag < 4:
            return 0.5
            
        # R/S analysis
        lags = range(4, max_lag)
        rs_values = []
        
        for lag in lags:
            # Split into subseries
            n_subseries = n // lag
            rs_subseries = []
            
            for i in range(n_subseries):
                subseries = ts[i * lag:(i + 1) * lag]
                
                # Mean-adjusted cumulative deviation
                mean_adj = subseries - subseries.mean()
                cum_dev = np.cumsum(mean_adj)
                
                # Range
                R = cum_dev.max() - cum_dev.min()
                
                # Standard deviation
                S = subseries.std()
                
                if S > 0:
                    rs_subseries.append(R / S)
                    
            if rs_subseries:
                rs_values.append((lag, np.mean(rs_subseries)))
                
        if len(rs_values) < 2:
            return 0.5
            
        # Log-log regression for Hurst exponent
        log_lags = np.log([x[0] for x in rs_values])
        log_rs = np.log([x[1] for x in rs_values])
        
        # OLS
        x_mean = log_lags.mean()
        y_mean = log_rs.mean()
        
        H = np.sum((log_lags - x_mean) * (log_rs - y_mean)) / (
            np.sum((log_lags - x_mean) ** 2) + 1e-8
        )
        
        return np.clip(H, 0, 1)
    
    def detect_regimes(
        self,
        series: pd.Series,
        n_regimes: int = 2,
        method: str = "simple",
    ) -> pd.Series:
        """
        Detect market regimes.
        
        Args:
            series: Price or return series
            n_regimes: Number of regimes to detect
            method: 'simple' (volatility-based) or 'hmm' (Hidden Markov Model)
            
        Returns:
            Series of regime labels
        """
        if method == "hmm":
            return self._hmm_regimes(series, n_regimes)
        else:
            return self._simple_regimes(series, n_regimes)
    
    def _simple_regimes(
        self, 
        series: pd.Series, 
        n_regimes: int
    ) -> pd.Series:
        """Simple volatility-based regime detection"""
        returns = series.pct_change()
        vol = returns.rolling(21).std()
        
        # Quantile-based regime assignment
        regimes = pd.qcut(vol.rank(method='first'), n_regimes, labels=False)
        
        return regimes
    
    def _hmm_regimes(
        self, 
        series: pd.Series, 
        n_regimes: int
    ) -> pd.Series:
        """Hidden Markov Model regime detection"""
        try:
            from sklearn.mixture import GaussianMixture
            
            returns = series.pct_change().dropna().values.reshape(-1, 1)
            
            gmm = GaussianMixture(n_components=n_regimes, random_state=42)
            regimes = gmm.fit_predict(returns)
            
            return pd.Series(regimes, index=series.index[1:])
        except ImportError:
            return self._simple_regimes(series, n_regimes)
    
    def cointegration_test(
        self,
        series1: pd.Series,
        series2: pd.Series,
    ) -> Dict[str, float]:
        """
        Test for cointegration between two series.
        
        Returns:
            Dict with test statistic, p-value, and hedge ratio
        """
        try:
            from statsmodels.tsa.stattools import coint
            
            score, p_value, _ = coint(series1, series2)
            
            # Calculate hedge ratio via OLS
            hedge_ratio = self._calculate_hedge_ratio(series1, series2)
            
            return {
                'test_statistic': score,
                'p_value': p_value,
                'hedge_ratio': hedge_ratio,
                'is_cointegrated': p_value < 0.05,
            }
        except ImportError:
            # Simplified test
            return self._simple_cointegration(series1, series2)
    
    def _simple_cointegration(
        self,
        series1: pd.Series,
        series2: pd.Series,
    ) -> Dict[str, float]:
        """Simple cointegration test without statsmodels"""
        # Calculate hedge ratio
        hedge_ratio = self._calculate_hedge_ratio(series1, series2)
        
        # Calculate spread
        spread = series1 - hedge_ratio * series2
        
        # Test spread for stationarity
        adf_stat, adf_pval = self.adf_test(spread)
        
        return {
            'test_statistic': adf_stat,
            'p_value': adf_pval,
            'hedge_ratio': hedge_ratio,
            'is_cointegrated': adf_pval < 0.05,
        }
    
    def _calculate_hedge_ratio(
        self, 
        y: pd.Series, 
        x: pd.Series
    ) -> float:
        """Calculate hedge ratio using OLS"""
        common_idx = y.index.intersection(x.index)
        y_vals = y.loc[common_idx].values
        x_vals = x.loc[common_idx].values
        
        x_mean = x_vals.mean()
        y_mean = y_vals.mean()
        
        beta = np.sum((x_vals - x_mean) * (y_vals - y_mean)) / (
            np.sum((x_vals - x_mean) ** 2) + 1e-8
        )
        
        return beta
    
    def decompose(
        self,
        series: pd.Series,
        period: int = 252,
    ) -> Dict[str, pd.Series]:
        """
        Decompose time series into trend, seasonal, and residual.
        
        Simple implementation using moving averages.
        """
        # Trend: centered moving average
        trend = series.rolling(period, center=True).mean()
        
        # Detrended
        detrended = series - trend
        
        # Seasonal: average of detrended by position in cycle
        # (simplified - assumes daily data with yearly cycle)
        seasonal = detrended.groupby(detrended.index.dayofyear).transform('mean')
        
        # Residual
        residual = series - trend - seasonal
        
        return {
            'original': series,
            'trend': trend,
            'seasonal': seasonal,
            'residual': residual,
        }
    
    def forecast_volatility(
        self,
        returns: pd.Series,
        method: str = "ewma",
        window: int = 21,
        decay: float = 0.94,
    ) -> pd.Series:
        """
        Forecast volatility using various methods.
        
        Args:
            returns: Return series
            method: 'ewma', 'garch', or 'realized'
            window: Lookback window
            decay: EWMA decay factor (lambda)
            
        Returns:
            Forecasted volatility series
        """
        if method == "ewma":
            # EWMA volatility (RiskMetrics approach)
            var = returns.ewm(span=(2/decay - 1)).var()
            return np.sqrt(var)
            
        elif method == "garch":
            # Simple GARCH(1,1) approximation
            try:
                from arch import arch_model
                model = arch_model(returns.dropna() * 100, vol='GARCH', p=1, q=1)
                result = model.fit(disp='off')
                forecast = result.conditional_volatility / 100
                return pd.Series(forecast, index=returns.dropna().index)
            except ImportError:
                # Fallback to EWMA
                var = returns.ewm(span=window).var()
                return np.sqrt(var)
                
        else:  # realized
            return returns.rolling(window).std()

