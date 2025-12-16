"""Position Sizing Module"""

import numpy as np
import pandas as pd
from typing import Dict, Optional, List
from abc import ABC, abstractmethod


class BasePositionSizer(ABC):
    """Abstract base class for position sizing methods"""
    
    @abstractmethod
    def calculate_size(
        self,
        signal: float,
        volatility: float,
        portfolio_value: float,
        **kwargs
    ) -> float:
        """Calculate position size"""
        pass


class FixedFractionalSizer(BasePositionSizer):
    """Fixed fractional position sizing"""
    
    def __init__(self, fraction: float = 0.02):
        self.fraction = fraction
        
    def calculate_size(
        self,
        signal: float,
        volatility: float,
        portfolio_value: float,
        **kwargs
    ) -> float:
        """Size position as fixed fraction of portfolio"""
        return signal * self.fraction * portfolio_value


class VolatilityTargetSizer(BasePositionSizer):
    """Volatility-targeted position sizing"""
    
    def __init__(
        self,
        target_volatility: float = 0.15,
        vol_lookback: int = 20,
        max_leverage: float = 2.0,
    ):
        self.target_volatility = target_volatility
        self.vol_lookback = vol_lookback
        self.max_leverage = max_leverage
        
    def calculate_size(
        self,
        signal: float,
        volatility: float,
        portfolio_value: float,
        **kwargs
    ) -> float:
        """
        Size position to target portfolio volatility.
        
        Position = Target_Vol / Asset_Vol * Portfolio
        """
        if volatility <= 0:
            return 0
            
        # Annualize daily volatility
        annual_vol = volatility * np.sqrt(252)
        
        # Calculate target position
        vol_scalar = self.target_volatility / (annual_vol + 1e-8)
        vol_scalar = min(vol_scalar, self.max_leverage)
        
        return signal * vol_scalar * portfolio_value


class KellyCriterionSizer(BasePositionSizer):
    """Kelly Criterion position sizing"""
    
    def __init__(
        self,
        kelly_fraction: float = 0.25,  # Half-Kelly is common
        max_position: float = 0.20,
    ):
        self.kelly_fraction = kelly_fraction
        self.max_position = max_position
        
    def calculate_size(
        self,
        signal: float,
        volatility: float,
        portfolio_value: float,
        win_rate: float = 0.5,
        avg_win: float = 1.0,
        avg_loss: float = 1.0,
        **kwargs
    ) -> float:
        """
        Size position using Kelly Criterion.
        
        Kelly % = (Win_Rate * Avg_Win - (1 - Win_Rate) * Avg_Loss) / Avg_Win
        """
        if avg_win == 0:
            return 0
            
        # Kelly formula
        kelly = (win_rate * avg_win - (1 - win_rate) * avg_loss) / avg_win
        
        # Apply fraction (half-Kelly, quarter-Kelly, etc.)
        kelly *= self.kelly_fraction
        
        # Limit to max position
        kelly = min(kelly, self.max_position)
        kelly = max(kelly, 0)  # No negative sizing
        
        return signal * kelly * portfolio_value


class RiskParitySizer(BasePositionSizer):
    """Risk parity position sizing across multiple assets"""
    
    def __init__(
        self,
        target_risk: float = 0.10,
        max_leverage: float = 2.0,
    ):
        self.target_risk = target_risk
        self.max_leverage = max_leverage
        
    def calculate_size(
        self,
        signal: float,
        volatility: float,
        portfolio_value: float,
        **kwargs
    ) -> float:
        """Size position for equal risk contribution"""
        if volatility <= 0:
            return 0
            
        annual_vol = volatility * np.sqrt(252)
        
        # Equal risk = target_risk / n_assets
        # Position = risk_budget / asset_vol
        position_scalar = self.target_risk / (annual_vol + 1e-8)
        position_scalar = min(position_scalar, self.max_leverage)
        
        return signal * position_scalar * portfolio_value
    
    def calculate_weights(
        self,
        covariance_matrix: np.ndarray,
        target_volatility: float = 0.10,
    ) -> np.ndarray:
        """
        Calculate risk parity weights for multiple assets.
        
        Each asset contributes equally to portfolio risk.
        """
        n_assets = len(covariance_matrix)
        
        # Initialize equal weights
        weights = np.ones(n_assets) / n_assets
        
        # Iterative optimization for risk parity
        for _ in range(100):
            portfolio_vol = np.sqrt(weights @ covariance_matrix @ weights)
            
            # Marginal risk contribution
            mrc = covariance_matrix @ weights
            
            # Risk contribution
            rc = weights * mrc / (portfolio_vol + 1e-8)
            
            # Target equal risk contribution
            target_rc = portfolio_vol / n_assets
            
            # Update weights
            weights = weights * target_rc / (rc + 1e-8)
            weights = weights / weights.sum()
            
        # Scale to target volatility
        current_vol = np.sqrt(weights @ covariance_matrix @ weights)
        scale = target_volatility / (current_vol + 1e-8)
        
        return weights * min(scale, self.max_leverage)


class PositionSizer:
    """
    Combined position sizer with multiple methods.
    """
    
    def __init__(
        self,
        method: str = "volatility_target",
        **kwargs
    ):
        self.method = method
        
        if method == "fixed":
            self.sizer = FixedFractionalSizer(**kwargs)
        elif method == "volatility_target":
            self.sizer = VolatilityTargetSizer(**kwargs)
        elif method == "kelly":
            self.sizer = KellyCriterionSizer(**kwargs)
        elif method == "risk_parity":
            self.sizer = RiskParitySizer(**kwargs)
        else:
            raise ValueError(f"Unknown sizing method: {method}")
            
    def calculate_position(
        self,
        signal: float,
        price: float,
        portfolio_value: float,
        returns: Optional[pd.Series] = None,
        **kwargs
    ) -> float:
        """
        Calculate position size in shares/contracts.
        
        Args:
            signal: Trading signal [-1, 1]
            price: Current price
            portfolio_value: Total portfolio value
            returns: Historical returns for volatility calculation
            **kwargs: Additional parameters for sizing method
            
        Returns:
            Position size in shares/contracts
        """
        # Calculate volatility
        if returns is not None and len(returns) > 5:
            volatility = returns.std()
        else:
            volatility = kwargs.get('volatility', 0.02)
            
        # Get dollar position
        dollar_position = self.sizer.calculate_size(
            signal=signal,
            volatility=volatility,
            portfolio_value=portfolio_value,
            **kwargs
        )
        
        # Convert to shares
        shares = dollar_position / price if price > 0 else 0
        
        return shares
    
    def calculate_portfolio_positions(
        self,
        signals: Dict[str, float],
        prices: Dict[str, float],
        returns_df: Optional[pd.DataFrame],
        portfolio_value: float,
        **kwargs
    ) -> Dict[str, float]:
        """
        Calculate positions for multiple assets.
        
        Args:
            signals: Dict of symbol -> signal
            prices: Dict of symbol -> price
            returns_df: DataFrame of returns (columns = symbols)
            portfolio_value: Total portfolio value
            
        Returns:
            Dict of symbol -> position size
        """
        positions = {}
        
        for symbol, signal in signals.items():
            if symbol not in prices:
                continue
                
            returns = None
            if returns_df is not None and symbol in returns_df.columns:
                returns = returns_df[symbol]
                
            positions[symbol] = self.calculate_position(
                signal=signal,
                price=prices[symbol],
                portfolio_value=portfolio_value,
                returns=returns,
                **kwargs
            )
            
        return positions

