"""Risk Limits Module"""

import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass
from enum import Enum
from datetime import datetime


class LimitType(Enum):
    """Types of risk limits"""
    POSITION_SIZE = "position_size"
    LEVERAGE = "leverage"
    DRAWDOWN = "drawdown"
    VAR = "var"
    CONCENTRATION = "concentration"
    SECTOR = "sector"
    CORRELATION = "correlation"
    VOLATILITY = "volatility"


@dataclass
class LimitBreach:
    """Record of a limit breach"""
    timestamp: datetime
    limit_type: LimitType
    limit_value: float
    current_value: float
    symbol: Optional[str]
    action_taken: str


class RiskLimits:
    """
    Risk limits management system.
    
    Monitors and enforces various risk limits with configurable
    breach handling and alerting.
    """
    
    def __init__(
        self,
        max_position_pct: float = 0.10,
        max_leverage: float = 2.0,
        max_drawdown: float = 0.20,
        max_daily_var: float = 0.05,
        max_concentration: float = 0.25,
        max_sector_exposure: float = 0.30,
        max_correlation: float = 0.80,
        target_volatility: float = 0.15,
        vol_tolerance: float = 0.03,
    ):
        self.limits = {
            LimitType.POSITION_SIZE: max_position_pct,
            LimitType.LEVERAGE: max_leverage,
            LimitType.DRAWDOWN: max_drawdown,
            LimitType.VAR: max_daily_var,
            LimitType.CONCENTRATION: max_concentration,
            LimitType.SECTOR: max_sector_exposure,
            LimitType.CORRELATION: max_correlation,
            LimitType.VOLATILITY: (target_volatility - vol_tolerance, 
                                   target_volatility + vol_tolerance),
        }
        
        self._breaches: List[LimitBreach] = []
        self._warning_threshold = 0.8  # Warn at 80% of limit
        
    def check_all_limits(
        self,
        positions: Dict[str, float],
        prices: Dict[str, float],
        portfolio_value: float,
        returns: Optional[pd.Series] = None,
        sector_map: Optional[Dict[str, str]] = None,
    ) -> List[LimitBreach]:
        """
        Check all risk limits.
        
        Returns list of any breaches detected.
        """
        breaches = []
        
        # Position size limits
        for symbol, qty in positions.items():
            price = prices.get(symbol, 0)
            position_value = abs(qty * price)
            position_pct = position_value / (portfolio_value + 1e-8)
            
            if position_pct > self.limits[LimitType.POSITION_SIZE]:
                breaches.append(LimitBreach(
                    timestamp=datetime.now(),
                    limit_type=LimitType.POSITION_SIZE,
                    limit_value=self.limits[LimitType.POSITION_SIZE],
                    current_value=position_pct,
                    symbol=symbol,
                    action_taken="Reduce position"
                ))
                
        # Leverage limit
        gross_exposure = sum(abs(qty * prices.get(s, 0)) for s, qty in positions.items())
        leverage = gross_exposure / (portfolio_value + 1e-8)
        
        if leverage > self.limits[LimitType.LEVERAGE]:
            breaches.append(LimitBreach(
                timestamp=datetime.now(),
                limit_type=LimitType.LEVERAGE,
                limit_value=self.limits[LimitType.LEVERAGE],
                current_value=leverage,
                symbol=None,
                action_taken="Deleverage portfolio"
            ))
            
        # Concentration limit (top position)
        if positions:
            position_values = {
                s: abs(qty * prices.get(s, 0)) 
                for s, qty in positions.items()
            }
            max_concentration = max(position_values.values()) / (portfolio_value + 1e-8)
            
            if max_concentration > self.limits[LimitType.CONCENTRATION]:
                top_symbol = max(position_values, key=position_values.get)
                breaches.append(LimitBreach(
                    timestamp=datetime.now(),
                    limit_type=LimitType.CONCENTRATION,
                    limit_value=self.limits[LimitType.CONCENTRATION],
                    current_value=max_concentration,
                    symbol=top_symbol,
                    action_taken="Reduce concentrated position"
                ))
                
        # Sector exposure limits
        if sector_map:
            sector_exposure = self._calculate_sector_exposure(
                positions, prices, portfolio_value, sector_map
            )
            
            for sector, exposure in sector_exposure.items():
                if exposure > self.limits[LimitType.SECTOR]:
                    breaches.append(LimitBreach(
                        timestamp=datetime.now(),
                        limit_type=LimitType.SECTOR,
                        limit_value=self.limits[LimitType.SECTOR],
                        current_value=exposure,
                        symbol=sector,
                        action_taken=f"Reduce {sector} exposure"
                    ))
                    
        # VaR limit
        if returns is not None and len(returns) > 20:
            var = np.percentile(returns, 5)
            
            if abs(var) > self.limits[LimitType.VAR]:
                breaches.append(LimitBreach(
                    timestamp=datetime.now(),
                    limit_type=LimitType.VAR,
                    limit_value=self.limits[LimitType.VAR],
                    current_value=abs(var),
                    symbol=None,
                    action_taken="Reduce risk exposure"
                ))
                
        # Volatility bounds
        if returns is not None and len(returns) > 20:
            annual_vol = returns.std() * np.sqrt(252)
            vol_bounds = self.limits[LimitType.VOLATILITY]
            
            if annual_vol < vol_bounds[0] or annual_vol > vol_bounds[1]:
                breaches.append(LimitBreach(
                    timestamp=datetime.now(),
                    limit_type=LimitType.VOLATILITY,
                    limit_value=vol_bounds,
                    current_value=annual_vol,
                    symbol=None,
                    action_taken="Adjust position sizes for volatility target"
                ))
                
        self._breaches.extend(breaches)
        return breaches
    
    def check_new_order(
        self,
        symbol: str,
        quantity: float,
        price: float,
        side: str,
        current_positions: Dict[str, float],
        current_prices: Dict[str, float],
        portfolio_value: float,
    ) -> Tuple[bool, str, float]:
        """
        Check if new order would breach any limits.
        
        Returns:
            Tuple of (approved, reason, max_allowed_quantity)
        """
        # Calculate new position
        current_qty = current_positions.get(symbol, 0)
        new_qty = current_qty + (quantity if side == 'BUY' else -quantity)
        new_position_value = abs(new_qty * price)
        
        # Check position size limit
        position_pct = new_position_value / (portfolio_value + 1e-8)
        if position_pct > self.limits[LimitType.POSITION_SIZE]:
            max_value = self.limits[LimitType.POSITION_SIZE] * portfolio_value
            max_qty = (max_value / price) - abs(current_qty)
            return False, f"Position would be {position_pct:.1%} of portfolio", max(0, max_qty)
            
        # Calculate new leverage
        new_positions = current_positions.copy()
        new_positions[symbol] = new_qty
        
        new_gross = sum(
            abs(qty * current_prices.get(s, price)) 
            for s, qty in new_positions.items()
        )
        new_leverage = new_gross / (portfolio_value + 1e-8)
        
        if new_leverage > self.limits[LimitType.LEVERAGE]:
            return False, f"Leverage would be {new_leverage:.2f}x", 0
            
        return True, "Order approved", quantity
    
    def get_warnings(
        self,
        positions: Dict[str, float],
        prices: Dict[str, float],
        portfolio_value: float,
    ) -> List[str]:
        """Get warning messages for limits approaching breach"""
        warnings = []
        
        # Check position sizes
        for symbol, qty in positions.items():
            price = prices.get(symbol, 0)
            position_pct = abs(qty * price) / (portfolio_value + 1e-8)
            limit = self.limits[LimitType.POSITION_SIZE]
            
            if position_pct > limit * self._warning_threshold:
                warnings.append(
                    f"Position {symbol} at {position_pct:.1%} approaching {limit:.0%} limit"
                )
                
        # Check leverage
        gross = sum(abs(qty * prices.get(s, 0)) for s, qty in positions.items())
        leverage = gross / (portfolio_value + 1e-8)
        limit = self.limits[LimitType.LEVERAGE]
        
        if leverage > limit * self._warning_threshold:
            warnings.append(
                f"Leverage at {leverage:.2f}x approaching {limit:.1f}x limit"
            )
            
        return warnings
    
    def _calculate_sector_exposure(
        self,
        positions: Dict[str, float],
        prices: Dict[str, float],
        portfolio_value: float,
        sector_map: Dict[str, str],
    ) -> Dict[str, float]:
        """Calculate exposure by sector"""
        sector_values = {}
        
        for symbol, qty in positions.items():
            sector = sector_map.get(symbol, "Other")
            value = abs(qty * prices.get(symbol, 0))
            sector_values[sector] = sector_values.get(sector, 0) + value
            
        return {
            sector: value / (portfolio_value + 1e-8)
            for sector, value in sector_values.items()
        }
    
    def get_breach_history(self) -> List[LimitBreach]:
        """Get history of all limit breaches"""
        return self._breaches
    
    def clear_breach_history(self):
        """Clear breach history"""
        self._breaches = []
        
    def update_limit(self, limit_type: LimitType, new_value: float):
        """Update a specific limit"""
        self.limits[limit_type] = new_value
        
    def get_limit_utilization(
        self,
        positions: Dict[str, float],
        prices: Dict[str, float],
        portfolio_value: float,
    ) -> Dict[str, float]:
        """Get current utilization of each limit as percentage"""
        utilization = {}
        
        # Leverage utilization
        gross = sum(abs(qty * prices.get(s, 0)) for s, qty in positions.items())
        leverage = gross / (portfolio_value + 1e-8)
        utilization['leverage'] = leverage / self.limits[LimitType.LEVERAGE]
        
        # Max position utilization
        if positions:
            max_pos = max(
                abs(qty * prices.get(s, 0)) / (portfolio_value + 1e-8)
                for s, qty in positions.items()
            )
            utilization['max_position'] = max_pos / self.limits[LimitType.POSITION_SIZE]
        else:
            utilization['max_position'] = 0
            
        return utilization

