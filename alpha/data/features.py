"""Feature Engineering Module"""

import numpy as np
import pandas as pd
from typing import Dict, List, Optional


class FeatureEngineering:
    """
    Feature engineering for alpha research.
    
    Generates technical indicators, statistical features,
    and cross-sectional features.
    """
    
    def __init__(self):
        self.feature_names: List[str] = []
        
    def add_all_features(
        self,
        data: pd.DataFrame,
        include_volume: bool = True,
    ) -> pd.DataFrame:
        """Add all available features"""
        df = data.copy()
        
        df = self.add_price_features(df)
        df = self.add_momentum_features(df)
        df = self.add_volatility_features(df)
        df = self.add_ma_features(df)
        df = self.add_technical_indicators(df)
        
        if include_volume and 'volume' in df.columns:
            df = self.add_volume_features(df)
            
        self.feature_names = [c for c in df.columns if c not in data.columns]
        return df
    
    def add_price_features(self, data: pd.DataFrame) -> pd.DataFrame:
        """Add price-based features"""
        df = data.copy()
        close = df['close'] if 'close' in df.columns else df['Close']
        
        # Returns at various horizons
        for period in [1, 2, 3, 5, 10, 21, 63]:
            df[f'ret_{period}'] = close.pct_change(period)
            
        # Log returns
        df['log_ret_1'] = np.log(close / close.shift(1))
        
        # Price momentum
        df['price_momentum_20'] = close / close.shift(20) - 1
        df['price_momentum_60'] = close / close.shift(60) - 1
        
        return df
    
    def add_momentum_features(self, data: pd.DataFrame) -> pd.DataFrame:
        """Add momentum indicators"""
        df = data.copy()
        close = df['close'] if 'close' in df.columns else df['Close']
        
        # Rate of Change
        for period in [5, 10, 20]:
            df[f'roc_{period}'] = close.pct_change(period)
            
        # RSI
        for period in [7, 14, 21]:
            df[f'rsi_{period}'] = self._calculate_rsi(close, period)
            
        # MACD
        ema_12 = close.ewm(span=12).mean()
        ema_26 = close.ewm(span=26).mean()
        df['macd'] = ema_12 - ema_26
        df['macd_signal'] = df['macd'].ewm(span=9).mean()
        df['macd_hist'] = df['macd'] - df['macd_signal']
        
        # Stochastic
        for period in [14]:
            low_min = df['low'].rolling(period).min() if 'low' in df.columns else close.rolling(period).min()
            high_max = df['high'].rolling(period).max() if 'high' in df.columns else close.rolling(period).max()
            df[f'stoch_{period}'] = (close - low_min) / (high_max - low_min + 1e-8)
            
        return df
    
    def add_volatility_features(self, data: pd.DataFrame) -> pd.DataFrame:
        """Add volatility features"""
        df = data.copy()
        close = df['close'] if 'close' in df.columns else df['Close']
        returns = close.pct_change()
        
        # Realized volatility
        for period in [5, 10, 21, 63]:
            df[f'vol_{period}'] = returns.rolling(period).std()
            
        # Volatility of volatility
        df['vol_of_vol'] = df['vol_21'].rolling(21).std()
        
        # Skewness and kurtosis
        df['skew_21'] = returns.rolling(21).skew()
        df['kurt_21'] = returns.rolling(21).kurt()
        
        # Range volatility (Parkinson)
        if 'high' in df.columns and 'low' in df.columns:
            high = df['high']
            low = df['low']
            df['parkinson_vol'] = np.sqrt(
                (np.log(high / low) ** 2).rolling(21).mean() / (4 * np.log(2))
            )
            
        # ATR
        if 'high' in df.columns and 'low' in df.columns:
            tr = pd.concat([
                df['high'] - df['low'],
                (df['high'] - close.shift()).abs(),
                (df['low'] - close.shift()).abs()
            ], axis=1).max(axis=1)
            df['atr_14'] = tr.rolling(14).mean()
            df['atr_ratio'] = df['atr_14'] / close
            
        return df
    
    def add_ma_features(self, data: pd.DataFrame) -> pd.DataFrame:
        """Add moving average features"""
        df = data.copy()
        close = df['close'] if 'close' in df.columns else df['Close']
        
        # Simple MA
        for period in [5, 10, 20, 50, 200]:
            ma = close.rolling(period).mean()
            df[f'sma_{period}'] = ma
            df[f'price_to_sma_{period}'] = close / ma - 1
            
        # EMA
        for period in [12, 26, 50]:
            ema = close.ewm(span=period).mean()
            df[f'ema_{period}'] = ema
            df[f'price_to_ema_{period}'] = close / ema - 1
            
        # MA crossover signals
        df['sma_cross_20_50'] = (
            (close.rolling(20).mean() > close.rolling(50).mean()).astype(int) -
            (close.rolling(20).mean() < close.rolling(50).mean()).astype(int)
        )
        
        return df
    
    def add_volume_features(self, data: pd.DataFrame) -> pd.DataFrame:
        """Add volume-based features"""
        df = data.copy()
        
        if 'volume' not in df.columns:
            return df
            
        volume = df['volume']
        close = df['close'] if 'close' in df.columns else df['Close']
        
        # Volume ratios
        for period in [5, 10, 20]:
            vol_ma = volume.rolling(period).mean()
            df[f'volume_ratio_{period}'] = volume / (vol_ma + 1e-8)
            
        # Volume trend
        df['volume_trend'] = volume.pct_change(5)
        
        # Money Flow
        if 'high' in df.columns and 'low' in df.columns:
            typical_price = (df['high'] + df['low'] + close) / 3
            money_flow = typical_price * volume
            
            pos_flow = money_flow.where(typical_price > typical_price.shift(1), 0)
            neg_flow = money_flow.where(typical_price < typical_price.shift(1), 0)
            
            mf_ratio = pos_flow.rolling(14).sum() / (neg_flow.rolling(14).sum() + 1e-8)
            df['mfi'] = 100 - 100 / (1 + mf_ratio)
            
        # OBV (On Balance Volume)
        obv = np.where(
            close > close.shift(1), volume,
            np.where(close < close.shift(1), -volume, 0)
        )
        df['obv'] = pd.Series(obv, index=df.index).cumsum()
        df['obv_ma_ratio'] = df['obv'] / (df['obv'].rolling(20).mean() + 1e-8)
        
        return df
    
    def add_technical_indicators(self, data: pd.DataFrame) -> pd.DataFrame:
        """Add additional technical indicators"""
        df = data.copy()
        close = df['close'] if 'close' in df.columns else df['Close']
        
        # Bollinger Bands
        for period in [20]:
            ma = close.rolling(period).mean()
            std = close.rolling(period).std()
            df[f'bb_upper_{period}'] = ma + 2 * std
            df[f'bb_lower_{period}'] = ma - 2 * std
            df[f'bb_position_{period}'] = (close - ma) / (2 * std + 1e-8)
            df[f'bb_width_{period}'] = (4 * std) / ma
            
        # Donchian Channel
        for period in [20]:
            if 'high' in df.columns and 'low' in df.columns:
                upper = df['high'].rolling(period).max()
                lower = df['low'].rolling(period).min()
            else:
                upper = close.rolling(period).max()
                lower = close.rolling(period).min()
            df[f'dc_position_{period}'] = (close - lower) / (upper - lower + 1e-8)
            
        # Williams %R
        for period in [14]:
            if 'high' in df.columns and 'low' in df.columns:
                high_max = df['high'].rolling(period).max()
                low_min = df['low'].rolling(period).min()
            else:
                high_max = close.rolling(period).max()
                low_min = close.rolling(period).min()
            df[f'williams_r_{period}'] = (high_max - close) / (high_max - low_min + 1e-8) * -100
            
        # CCI
        if 'high' in df.columns and 'low' in df.columns:
            typical_price = (df['high'] + df['low'] + close) / 3
            tp_ma = typical_price.rolling(20).mean()
            tp_std = typical_price.rolling(20).std()
            df['cci_20'] = (typical_price - tp_ma) / (0.015 * tp_std + 1e-8)
            
        return df
    
    def _calculate_rsi(self, series: pd.Series, period: int = 14) -> pd.Series:
        """Calculate RSI"""
        delta = series.diff()
        gain = delta.where(delta > 0, 0)
        loss = (-delta).where(delta < 0, 0)
        
        avg_gain = gain.ewm(span=period, adjust=False).mean()
        avg_loss = loss.ewm(span=period, adjust=False).mean()
        
        rs = avg_gain / (avg_loss + 1e-8)
        return 100 - (100 / (1 + rs))
    
    def get_feature_names(self) -> List[str]:
        """Get list of generated feature names"""
        return self.feature_names
    
    def select_features(
        self,
        data: pd.DataFrame,
        target: pd.Series,
        n_features: int = 20,
        method: str = 'correlation',
    ) -> List[str]:
        """
        Select top features based on target correlation or importance.
        
        Args:
            data: Feature DataFrame
            target: Target series (e.g., forward returns)
            n_features: Number of features to select
            method: 'correlation' or 'mutual_info'
            
        Returns:
            List of selected feature names
        """
        # Get only numeric features
        numeric_cols = data.select_dtypes(include=[np.number]).columns
        features = data[numeric_cols]
        
        if method == 'correlation':
            correlations = features.corrwith(target).abs()
            top_features = correlations.nlargest(n_features).index.tolist()
        else:
            # Use sklearn mutual information if available
            try:
                from sklearn.feature_selection import mutual_info_regression
                
                # Handle NaN
                valid_idx = ~(features.isna().any(axis=1) | target.isna())
                X = features.loc[valid_idx]
                y = target.loc[valid_idx]
                
                mi = mutual_info_regression(X, y)
                mi_series = pd.Series(mi, index=X.columns)
                top_features = mi_series.nlargest(n_features).index.tolist()
            except ImportError:
                # Fallback to correlation
                correlations = features.corrwith(target).abs()
                top_features = correlations.nlargest(n_features).index.tolist()
                
        return top_features

