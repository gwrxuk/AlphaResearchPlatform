"""Base Alpha Model Class"""

from abc import ABC, abstractmethod
from typing import Dict, Optional, Union
import numpy as np
import pandas as pd
from dataclasses import dataclass, field
from datetime import datetime


@dataclass
class AlphaSignal:
    """Container for alpha signal output"""
    timestamp: datetime
    symbol: str
    signal: float  # -1 to 1, where -1 is strong sell, 1 is strong buy
    confidence: float  # 0 to 1
    metadata: Dict = field(default_factory=dict)
    
    def __post_init__(self):
        self.signal = np.clip(self.signal, -1, 1)
        self.confidence = np.clip(self.confidence, 0, 1)


class BaseAlpha(ABC):
    """
    Abstract base class for all alpha models.
    
    Alpha models generate trading signals based on market data and other inputs.
    Each alpha should be self-contained and produce normalized signals.
    """
    
    def __init__(
        self,
        name: str,
        lookback: int = 20,
        decay: float = 0.0,
        normalize: bool = True,
    ):
        self.name = name
        self.lookback = lookback
        self.decay = decay
        self.normalize = normalize
        self._cache: Dict = {}
        self._last_update: Optional[datetime] = None
        
    @abstractmethod
    def compute(self, data: pd.DataFrame) -> pd.Series:
        """
        Compute raw alpha values from input data.
        
        Args:
            data: DataFrame with OHLCV columns
            
        Returns:
            Series of raw alpha values
        """
        pass
    
    def generate_signals(
        self, 
        data: pd.DataFrame,
        symbols: Optional[list] = None,
    ) -> Dict[str, AlphaSignal]:
        """
        Generate trading signals for given symbols.
        
        Args:
            data: Market data DataFrame
            symbols: List of symbols to generate signals for
            
        Returns:
            Dictionary mapping symbols to AlphaSignal objects
        """
        raw_alpha = self.compute(data)
        
        if self.normalize:
            raw_alpha = self._normalize(raw_alpha)
            
        if self.decay > 0:
            raw_alpha = self._apply_decay(raw_alpha)
            
        signals = {}
        timestamp = data.index[-1] if isinstance(data.index[-1], datetime) else datetime.now()
        
        if symbols is None:
            symbols = [self.name]
            
        for symbol in symbols:
            signal_value = raw_alpha.iloc[-1] if isinstance(raw_alpha, pd.Series) else raw_alpha
            confidence = self._compute_confidence(raw_alpha)
            
            signals[symbol] = AlphaSignal(
                timestamp=timestamp,
                symbol=symbol,
                signal=float(signal_value),
                confidence=confidence,
                metadata={"alpha_name": self.name, "lookback": self.lookback}
            )
            
        self._last_update = timestamp
        return signals
    
    def _normalize(self, alpha: pd.Series) -> pd.Series:
        """Normalize alpha to [-1, 1] range using z-score and tanh"""
        if len(alpha) < 2:
            return alpha
        z_score = (alpha - alpha.mean()) / (alpha.std() + 1e-8)
        return np.tanh(z_score / 2)
    
    def _apply_decay(self, alpha: pd.Series) -> pd.Series:
        """Apply exponential decay to alpha values"""
        weights = np.exp(-self.decay * np.arange(len(alpha))[::-1])
        return alpha * weights
    
    def _compute_confidence(self, alpha: pd.Series) -> float:
        """Compute confidence score based on signal stability"""
        if len(alpha) < 5:
            return 0.5
        recent = alpha.tail(5)
        # Confidence is higher when signals are consistent
        consistency = 1 - recent.std() / (abs(recent.mean()) + 1e-8)
        return float(np.clip(consistency, 0, 1))
    
    def backtest_signal(
        self,
        data: pd.DataFrame,
        forward_returns: pd.Series,
    ) -> Dict[str, float]:
        """
        Evaluate alpha predictive power.
        
        Args:
            data: Historical market data
            forward_returns: Forward looking returns
            
        Returns:
            Dictionary with IC, IR, and other metrics
        """
        alpha = self.compute(data)
        
        # Information Coefficient (rank correlation)
        ic = alpha.corr(forward_returns, method='spearman')
        
        # Rolling IC for IR calculation
        rolling_ic = alpha.rolling(20).corr(forward_returns, pairwise=False)
        ir = rolling_ic.mean() / (rolling_ic.std() + 1e-8)
        
        # Turnover
        alpha_change = alpha.diff().abs()
        turnover = alpha_change.mean()
        
        return {
            "ic": ic,
            "ir": ir,
            "turnover": turnover,
            "ic_mean": rolling_ic.mean(),
            "ic_std": rolling_ic.std(),
        }
    
    def __repr__(self) -> str:
        return f"{self.__class__.__name__}(name={self.name}, lookback={self.lookback})"

