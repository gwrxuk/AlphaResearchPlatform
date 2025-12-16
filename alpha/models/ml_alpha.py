"""Machine Learning Alpha Models"""

import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Tuple, Any
from alpha.models.base import BaseAlpha
import warnings


class MLAlpha(BaseAlpha):
    """
    Machine Learning based alpha model.
    
    Uses ensemble of models for return prediction:
    - XGBoost
    - LightGBM
    - Random Forest
    """
    
    def __init__(
        self,
        lookback: int = 20,
        prediction_horizon: int = 5,
        n_features: int = 50,
        model_type: str = "ensemble",
        retrain_frequency: int = 20,
        **kwargs
    ):
        super().__init__(name="ml_alpha", lookback=lookback, **kwargs)
        self.prediction_horizon = prediction_horizon
        self.n_features = n_features
        self.model_type = model_type
        self.retrain_frequency = retrain_frequency
        self.models: Dict[str, Any] = {}
        self._feature_names: List[str] = []
        self._last_train_idx = 0
        
    def compute(self, data: pd.DataFrame) -> pd.Series:
        """Compute ML alpha predictions"""
        # Generate features
        features = self._generate_features(data)
        
        if features.empty:
            return pd.Series(0, index=data.index)
            
        # Check if we need to train/retrain
        if not self.models or (len(data) - self._last_train_idx > self.retrain_frequency):
            self._train_models(features, data)
            self._last_train_idx = len(data)
            
        # Generate predictions
        predictions = self._predict(features)
        
        return predictions
    
    def _generate_features(self, data: pd.DataFrame) -> pd.DataFrame:
        """Generate feature matrix from market data"""
        close = data['close'] if 'close' in data.columns else data['Close']
        high = data['high'] if 'high' in data.columns else data.get('High', close)
        low = data['low'] if 'low' in data.columns else data.get('Low', close)
        volume = data['volume'] if 'volume' in data.columns else data.get('Volume', pd.Series(1, index=close.index))
        
        features = pd.DataFrame(index=data.index)
        
        # Returns at various horizons
        for period in [1, 2, 3, 5, 10, 20, 40, 60]:
            features[f'ret_{period}'] = close.pct_change(period)
            
        # Volatility features
        returns = close.pct_change()
        for period in [5, 10, 20, 40]:
            features[f'vol_{period}'] = returns.rolling(period).std()
            features[f'vol_skew_{period}'] = returns.rolling(period).skew()
            features[f'vol_kurt_{period}'] = returns.rolling(period).kurt()
            
        # Moving average features
        for period in [5, 10, 20, 50]:
            ma = close.rolling(period).mean()
            features[f'ma_ratio_{period}'] = close / ma - 1
            
        # Momentum indicators
        for period in [5, 10, 20]:
            features[f'roc_{period}'] = close.pct_change(period)
            
        # RSI
        delta = close.diff()
        gain = delta.where(delta > 0, 0)
        loss = (-delta).where(delta < 0, 0)
        for period in [7, 14, 21]:
            avg_gain = gain.ewm(span=period).mean()
            avg_loss = loss.ewm(span=period).mean()
            rs = avg_gain / (avg_loss + 1e-8)
            features[f'rsi_{period}'] = 100 - (100 / (1 + rs))
            
        # MACD
        ema_12 = close.ewm(span=12).mean()
        ema_26 = close.ewm(span=26).mean()
        features['macd'] = (ema_12 - ema_26) / close
        features['macd_signal'] = features['macd'].ewm(span=9).mean()
        features['macd_hist'] = features['macd'] - features['macd_signal']
        
        # Bollinger Bands position
        for period in [10, 20]:
            ma = close.rolling(period).mean()
            std = close.rolling(period).std()
            features[f'bb_position_{period}'] = (close - ma) / (2 * std + 1e-8)
            
        # Volume features
        if isinstance(volume, pd.Series):
            vol_ma = volume.rolling(20).mean()
            features['volume_ratio'] = volume / (vol_ma + 1e-8)
            features['volume_trend'] = volume.pct_change(5)
            
        # High-low features
        if isinstance(high, pd.Series) and isinstance(low, pd.Series):
            features['range'] = (high - low) / close
            features['range_ma'] = features['range'].rolling(10).mean()
            
        # Autocorrelation features
        for lag in [1, 2, 3, 5]:
            features[f'autocorr_{lag}'] = returns.rolling(20).apply(
                lambda x: x.autocorr(lag=lag) if len(x) > lag else 0,
                raw=False
            )
            
        # Store feature names
        self._feature_names = list(features.columns)
        
        # Drop NaN rows
        features = features.dropna()
        
        return features
    
    def _train_models(self, features: pd.DataFrame, data: pd.DataFrame):
        """Train ML models"""
        close = data['close'] if 'close' in data.columns else data['Close']
        
        # Create target: forward returns
        target = close.pct_change(self.prediction_horizon).shift(-self.prediction_horizon)
        
        # Align features and target
        common_idx = features.index.intersection(target.dropna().index)
        X = features.loc[common_idx]
        y = target.loc[common_idx]
        
        if len(X) < 100:
            return
            
        # Use last 20% for validation
        train_size = int(len(X) * 0.8)
        X_train, y_train = X.iloc[:train_size], y.iloc[:train_size]
        
        # Train models
        self.models = {}
        
        try:
            from xgboost import XGBRegressor
            xgb = XGBRegressor(
                n_estimators=100,
                max_depth=4,
                learning_rate=0.05,
                subsample=0.8,
                colsample_bytree=0.8,
                random_state=42,
                verbosity=0
            )
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                xgb.fit(X_train, y_train)
            self.models['xgboost'] = xgb
        except ImportError:
            pass
            
        try:
            from lightgbm import LGBMRegressor
            lgb = LGBMRegressor(
                n_estimators=100,
                max_depth=4,
                learning_rate=0.05,
                subsample=0.8,
                colsample_bytree=0.8,
                random_state=42,
                verbose=-1
            )
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                lgb.fit(X_train, y_train)
            self.models['lightgbm'] = lgb
        except ImportError:
            pass
            
        try:
            from sklearn.ensemble import RandomForestRegressor
            rf = RandomForestRegressor(
                n_estimators=100,
                max_depth=6,
                min_samples_leaf=10,
                random_state=42,
                n_jobs=-1
            )
            rf.fit(X_train, y_train)
            self.models['random_forest'] = rf
        except ImportError:
            pass
            
    def _predict(self, features: pd.DataFrame) -> pd.Series:
        """Generate predictions from trained models"""
        if not self.models:
            return pd.Series(0, index=features.index)
            
        predictions = pd.DataFrame(index=features.index)
        
        for name, model in self.models.items():
            try:
                pred = model.predict(features)
                predictions[name] = pred
            except Exception:
                continue
                
        if predictions.empty:
            return pd.Series(0, index=features.index)
            
        # Ensemble: average predictions
        ensemble_pred = predictions.mean(axis=1)
        
        # Normalize to [-1, 1]
        return np.tanh(ensemble_pred * 50)
    
    def get_feature_importance(self) -> pd.DataFrame:
        """Get feature importance from trained models"""
        importance = pd.DataFrame(index=self._feature_names)
        
        for name, model in self.models.items():
            if hasattr(model, 'feature_importances_'):
                importance[name] = model.feature_importances_
                
        if not importance.empty:
            importance['mean'] = importance.mean(axis=1)
            importance = importance.sort_values('mean', ascending=False)
            
        return importance


class NeuralNetAlpha(BaseAlpha):
    """
    Simple neural network alpha using sklearn MLPRegressor.
    For production, use PyTorch or TensorFlow.
    """
    
    def __init__(
        self,
        lookback: int = 20,
        hidden_layers: Tuple[int, ...] = (64, 32),
        prediction_horizon: int = 5,
        **kwargs
    ):
        super().__init__(name="neural_net_alpha", lookback=lookback, **kwargs)
        self.hidden_layers = hidden_layers
        self.prediction_horizon = prediction_horizon
        self.model = None
        self.scaler = None
        
    def compute(self, data: pd.DataFrame) -> pd.Series:
        """Compute neural network alpha"""
        from sklearn.neural_network import MLPRegressor
        from sklearn.preprocessing import StandardScaler
        
        close = data['close'] if 'close' in data.columns else data['Close']
        
        # Generate simple features
        features = self._generate_features(close)
        
        if len(features) < 200:
            return pd.Series(0, index=data.index)
            
        # Create target
        target = close.pct_change(self.prediction_horizon).shift(-self.prediction_horizon)
        
        # Align
        common_idx = features.index.intersection(target.dropna().index)
        X = features.loc[common_idx]
        y = target.loc[common_idx]
        
        # Train/predict split
        train_size = int(len(X) * 0.8)
        
        # Scale features
        self.scaler = StandardScaler()
        X_scaled = self.scaler.fit_transform(X.iloc[:train_size])
        
        # Train model
        self.model = MLPRegressor(
            hidden_layer_sizes=self.hidden_layers,
            activation='relu',
            solver='adam',
            max_iter=500,
            random_state=42,
            early_stopping=True,
            validation_fraction=0.1
        )
        
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            self.model.fit(X_scaled, y.iloc[:train_size])
        
        # Predict on all data
        X_all_scaled = self.scaler.transform(X)
        predictions = self.model.predict(X_all_scaled)
        
        result = pd.Series(index=data.index, dtype=float)
        result.loc[common_idx] = np.tanh(predictions * 50)
        
        return result.fillna(0)
    
    def _generate_features(self, close: pd.Series) -> pd.DataFrame:
        """Generate features for neural network"""
        features = pd.DataFrame(index=close.index)
        
        returns = close.pct_change()
        
        # Lagged returns
        for i in range(1, 21):
            features[f'ret_lag_{i}'] = returns.shift(i)
            
        # Moving averages
        for period in [5, 10, 20, 50]:
            ma = close.rolling(period).mean()
            features[f'ma_ratio_{period}'] = close / ma - 1
            
        # Volatility
        features['vol_10'] = returns.rolling(10).std()
        features['vol_20'] = returns.rolling(20).std()
        
        return features.dropna()

