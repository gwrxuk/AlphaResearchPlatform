"""Data Loader Module"""

import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Union
from datetime import datetime, timedelta
from pathlib import Path


class DataLoader:
    """
    Data loader for market data.
    
    Supports loading from CSV files and generating synthetic data
    for testing purposes.
    """
    
    def __init__(self, data_path: Optional[str] = None):
        self.data_path = Path(data_path) if data_path else None
        self._cache: Dict[str, pd.DataFrame] = {}
        
    def load_csv(
        self,
        filepath: str,
        date_column: str = 'date',
        parse_dates: bool = True,
    ) -> pd.DataFrame:
        """Load data from CSV file"""
        df = pd.read_csv(filepath)
        
        if parse_dates and date_column in df.columns:
            df[date_column] = pd.to_datetime(df[date_column])
            df.set_index(date_column, inplace=True)
            
        # Standardize column names
        df.columns = df.columns.str.lower()
        
        return df
    
    def generate_sample_data(
        self,
        n_periods: int = 252 * 5,  # 5 years of daily data
        n_assets: int = 1,
        start_date: str = '2019-01-01',
        seed: Optional[int] = 42,
    ) -> pd.DataFrame:
        """
        Generate synthetic market data for testing.
        
        Creates realistic OHLCV data using geometric Brownian motion
        with added intraday patterns.
        """
        if seed is not None:
            np.random.seed(seed)
            
        dates = pd.date_range(start=start_date, periods=n_periods, freq='B')
        
        if n_assets == 1:
            return self._generate_single_asset(dates)
        else:
            return self._generate_multi_asset(dates, n_assets)
            
    def _generate_single_asset(self, dates: pd.DatetimeIndex) -> pd.DataFrame:
        """Generate data for single asset"""
        n = len(dates)
        
        # Parameters
        mu = 0.08  # 8% annual drift
        sigma = 0.20  # 20% annual volatility
        s0 = 100.0
        
        # Generate daily returns with some autocorrelation
        dt = 1/252
        z = np.random.standard_normal(n)
        
        # Add volatility clustering (GARCH-like)
        vol_factor = np.ones(n)
        for i in range(1, n):
            vol_factor[i] = 0.9 * vol_factor[i-1] + 0.1 * abs(z[i-1])
        vol_factor = vol_factor / vol_factor.mean()  # Normalize
        
        # Generate log returns
        drift = (mu - 0.5 * (sigma * vol_factor) ** 2) * dt
        diffusion = sigma * vol_factor * np.sqrt(dt) * z
        log_returns = drift + diffusion
        
        # Generate close prices
        close = s0 * np.exp(np.cumsum(log_returns))
        
        # Generate OHLV from close
        daily_range = sigma * np.sqrt(dt) * vol_factor * close
        
        # High/Low with some randomness
        high_offset = np.random.uniform(0.3, 0.7, n) * daily_range
        low_offset = np.random.uniform(0.3, 0.7, n) * daily_range
        
        high = close + high_offset
        low = close - low_offset
        
        # Open based on previous close with gap
        open_prices = np.zeros(n)
        open_prices[0] = s0
        gap = np.random.normal(0, 0.002, n - 1)  # Small gaps
        open_prices[1:] = close[:-1] * (1 + gap)
        
        # Ensure OHLC consistency
        high = np.maximum(high, np.maximum(open_prices, close))
        low = np.minimum(low, np.minimum(open_prices, close))
        
        # Volume (inversely correlated with price, higher on volatile days)
        base_volume = 1_000_000
        volume = base_volume * (1 + 0.5 * vol_factor + np.random.uniform(-0.2, 0.2, n))
        volume = volume.astype(int)
        
        df = pd.DataFrame({
            'open': open_prices,
            'high': high,
            'low': low,
            'close': close,
            'volume': volume,
        }, index=dates)
        
        return df
    
    def _generate_multi_asset(
        self, 
        dates: pd.DatetimeIndex, 
        n_assets: int
    ) -> pd.DataFrame:
        """Generate correlated multi-asset data"""
        n = len(dates)
        
        # Generate correlation matrix
        # Start with some structure (e.g., sector correlations)
        base_corr = np.eye(n_assets)
        for i in range(n_assets):
            for j in range(i + 1, n_assets):
                corr = np.random.uniform(0.2, 0.7)
                base_corr[i, j] = corr
                base_corr[j, i] = corr
                
        # Cholesky decomposition
        L = np.linalg.cholesky(base_corr)
        
        # Generate independent returns
        z_independent = np.random.standard_normal((n, n_assets))
        z_correlated = z_independent @ L.T
        
        # Asset parameters (random but reasonable)
        mus = np.random.uniform(0.05, 0.15, n_assets)
        sigmas = np.random.uniform(0.15, 0.35, n_assets)
        s0s = np.random.uniform(50, 200, n_assets)
        
        # Generate prices
        data = {}
        dt = 1/252
        
        for i in range(n_assets):
            drift = (mus[i] - 0.5 * sigmas[i] ** 2) * dt
            diffusion = sigmas[i] * np.sqrt(dt) * z_correlated[:, i]
            log_returns = drift + diffusion
            
            close = s0s[i] * np.exp(np.cumsum(log_returns))
            data[f'asset_{i}'] = close
            
        return pd.DataFrame(data, index=dates)
    
    def resample(
        self,
        data: pd.DataFrame,
        frequency: str = 'W',
    ) -> pd.DataFrame:
        """
        Resample OHLCV data to different frequency.
        
        Args:
            data: DataFrame with OHLCV columns
            frequency: Target frequency ('W' weekly, 'M' monthly, etc.)
            
        Returns:
            Resampled DataFrame
        """
        resampled = pd.DataFrame()
        
        if 'open' in data.columns:
            resampled['open'] = data['open'].resample(frequency).first()
        if 'high' in data.columns:
            resampled['high'] = data['high'].resample(frequency).max()
        if 'low' in data.columns:
            resampled['low'] = data['low'].resample(frequency).min()
        if 'close' in data.columns:
            resampled['close'] = data['close'].resample(frequency).last()
        if 'volume' in data.columns:
            resampled['volume'] = data['volume'].resample(frequency).sum()
            
        return resampled.dropna()
    
    def add_returns(
        self,
        data: pd.DataFrame,
        periods: List[int] = [1, 5, 21],
    ) -> pd.DataFrame:
        """Add return columns for various periods"""
        df = data.copy()
        close = df['close'] if 'close' in df.columns else df['Close']
        
        for period in periods:
            df[f'return_{period}d'] = close.pct_change(period)
            
        return df
    
    def split_data(
        self,
        data: pd.DataFrame,
        train_pct: float = 0.7,
        val_pct: float = 0.15,
    ) -> tuple:
        """Split data into train, validation, and test sets"""
        n = len(data)
        train_end = int(n * train_pct)
        val_end = int(n * (train_pct + val_pct))
        
        train = data.iloc[:train_end]
        val = data.iloc[train_end:val_end]
        test = data.iloc[val_end:]
        
        return train, val, test

