"""Risk Manager Module"""

import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass, field
from datetime import datetime


@dataclass
class RiskConfig:
    """Risk management configuration"""
    max_position_size: float = 0.10  # Max 10% per position
    max_portfolio_leverage: float = 2.0
    max_sector_exposure: float = 0.30
    max_single_stock_exposure: float = 0.15
    max_drawdown_limit: float = 0.20  # 20% max drawdown
    target_volatility: float = 0.15  # 15% annual vol target
    var_limit: float = 0.05  # 5% daily VaR limit
    correlation_threshold: float = 0.80
    min_liquidity_days: int = 5


@dataclass
class RiskMetrics:
    """Current risk metrics snapshot"""
    timestamp: datetime
    portfolio_volatility: float
    gross_exposure: float
    net_exposure: float
    var_95: float
    cvar_95: float
    max_drawdown: float
    current_drawdown: float
    beta: float
    correlation_to_market: float
    sector_exposures: Dict[str, float] = field(default_factory=dict)
    position_concentrations: Dict[str, float] = field(default_factory=dict)


class RiskManager:
    """
    Comprehensive risk management system.
    
    Monitors and controls:
    - Position sizes and concentration
    - Portfolio volatility and VaR
    - Drawdown limits
    - Correlation and diversification
    - Leverage and exposure
    """
    
    def __init__(self, config: Optional[RiskConfig] = None):
        self.config = config or RiskConfig()
        self._positions: Dict[str, float] = {}
        self._portfolio_value: float = 0
        self._returns_history: List[float] = []
        self._equity_history: List[float] = []
        self._peak_equity: float = 0
        
    def update(
        self,
        positions: Dict[str, float],
        prices: Dict[str, float],
        portfolio_value: float,
        returns: Optional[float] = None,
    ):
        """Update risk manager with current state"""
        self._positions = positions
        self._portfolio_value = portfolio_value
        self._peak_equity = max(self._peak_equity, portfolio_value)
        
        if returns is not None:
            self._returns_history.append(returns)
        self._equity_history.append(portfolio_value)
        
    def check_order(
        self,
        symbol: str,
        quantity: float,
        price: float,
        side: str,
    ) -> Tuple[bool, str, float]:
        """
        Check if order passes risk controls.
        
        Args:
            symbol: Asset symbol
            quantity: Order quantity
            price: Order price
            side: 'BUY' or 'SELL'
            
        Returns:
            Tuple of (approved, reason, adjusted_quantity)
        """
        order_value = abs(quantity * price)
        
        # Check position size limit
        position_pct = order_value / (self._portfolio_value + 1e-8)
        if position_pct > self.config.max_position_size:
            max_qty = (self.config.max_position_size * self._portfolio_value) / price
            return False, f"Position size {position_pct:.1%} exceeds limit", max_qty
            
        # Check leverage
        current_exposure = self._calculate_gross_exposure()
        new_exposure = current_exposure + order_value
        leverage = new_exposure / (self._portfolio_value + 1e-8)
        
        if leverage > self.config.max_portfolio_leverage:
            return False, f"Leverage {leverage:.2f}x exceeds limit", 0
            
        # Check drawdown limit
        current_dd = self._calculate_current_drawdown()
        if current_dd < -self.config.max_drawdown_limit:
            return False, f"Drawdown {current_dd:.1%} exceeds limit", 0
            
        # Check single stock concentration
        current_position = self._positions.get(symbol, 0)
        new_position = current_position + (quantity if side == 'BUY' else -quantity)
        new_position_value = abs(new_position * price)
        concentration = new_position_value / (self._portfolio_value + 1e-8)
        
        if concentration > self.config.max_single_stock_exposure:
            return False, f"Concentration {concentration:.1%} exceeds limit", 0
            
        return True, "Approved", quantity
    
    def compute_risk_metrics(
        self,
        returns: Optional[pd.Series] = None,
        benchmark_returns: Optional[pd.Series] = None,
    ) -> RiskMetrics:
        """Compute current risk metrics"""
        if returns is None:
            returns = pd.Series(self._returns_history[-252:]) if self._returns_history else pd.Series([0])
            
        # Calculate volatility
        if len(returns) > 1:
            daily_vol = returns.std()
            annual_vol = daily_vol * np.sqrt(252)
        else:
            annual_vol = 0.0
            
        # Calculate VaR and CVaR
        var_95 = np.percentile(returns, 5) if len(returns) > 10 else 0
        cvar_95 = returns[returns <= var_95].mean() if len(returns[returns <= var_95]) > 0 else var_95
        
        # Calculate exposures
        gross_exp = self._calculate_gross_exposure() / (self._portfolio_value + 1e-8)
        net_exp = self._calculate_net_exposure() / (self._portfolio_value + 1e-8)
        
        # Calculate drawdown
        max_dd = self._calculate_max_drawdown()
        current_dd = self._calculate_current_drawdown()
        
        # Calculate beta if benchmark provided
        beta = 1.0
        corr = 0.0
        if benchmark_returns is not None and len(returns) > 10:
            common_idx = returns.index.intersection(benchmark_returns.index)
            if len(common_idx) > 10:
                port_ret = returns.loc[common_idx]
                bench_ret = benchmark_returns.loc[common_idx]
                
                cov = port_ret.cov(bench_ret)
                var_bench = bench_ret.var()
                beta = cov / (var_bench + 1e-8)
                corr = port_ret.corr(bench_ret)
                
        # Position concentrations
        concentrations = {}
        for symbol, qty in self._positions.items():
            # Approximate value - in production would use actual prices
            concentrations[symbol] = abs(qty) / (self._portfolio_value + 1e-8)
            
        return RiskMetrics(
            timestamp=datetime.now(),
            portfolio_volatility=annual_vol,
            gross_exposure=gross_exp,
            net_exposure=net_exp,
            var_95=var_95,
            cvar_95=cvar_95,
            max_drawdown=max_dd,
            current_drawdown=current_dd,
            beta=beta,
            correlation_to_market=corr,
            position_concentrations=concentrations,
        )
    
    def _calculate_gross_exposure(self) -> float:
        """Calculate gross exposure (sum of absolute positions)"""
        return sum(abs(v) for v in self._positions.values())
    
    def _calculate_net_exposure(self) -> float:
        """Calculate net exposure (long - short)"""
        return sum(self._positions.values())
    
    def _calculate_max_drawdown(self) -> float:
        """Calculate maximum drawdown from equity history"""
        if len(self._equity_history) < 2:
            return 0.0
            
        equity = np.array(self._equity_history)
        peak = np.maximum.accumulate(equity)
        drawdown = (equity - peak) / (peak + 1e-8)
        return drawdown.min()
    
    def _calculate_current_drawdown(self) -> float:
        """Calculate current drawdown from peak"""
        if self._peak_equity == 0:
            return 0.0
        return (self._portfolio_value - self._peak_equity) / self._peak_equity
    
    def calculate_var(
        self,
        returns: pd.Series,
        confidence: float = 0.95,
        method: str = "historical",
    ) -> float:
        """
        Calculate Value at Risk.
        
        Args:
            returns: Return series
            confidence: Confidence level
            method: 'historical', 'parametric', or 'monte_carlo'
            
        Returns:
            VaR value (negative)
        """
        if method == "historical":
            return np.percentile(returns, (1 - confidence) * 100)
            
        elif method == "parametric":
            from scipy.stats import norm
            mean = returns.mean()
            std = returns.std()
            z_score = norm.ppf(1 - confidence)
            return mean + z_score * std
            
        elif method == "monte_carlo":
            # Generate Monte Carlo scenarios
            mean = returns.mean()
            std = returns.std()
            simulated = np.random.normal(mean, std, 10000)
            return np.percentile(simulated, (1 - confidence) * 100)
            
        else:
            raise ValueError(f"Unknown VaR method: {method}")
    
    def calculate_expected_shortfall(
        self,
        returns: pd.Series,
        confidence: float = 0.95,
    ) -> float:
        """Calculate Expected Shortfall (CVaR)"""
        var = self.calculate_var(returns, confidence)
        return returns[returns <= var].mean()
    
    def get_position_adjustments(
        self,
        target_positions: Dict[str, float],
        current_prices: Dict[str, float],
    ) -> Dict[str, float]:
        """
        Calculate position adjustments to meet risk limits.
        
        Args:
            target_positions: Target position values
            current_prices: Current prices
            
        Returns:
            Adjusted position values
        """
        adjusted = {}
        total_exposure = sum(abs(v) for v in target_positions.values())
        
        # Scale down if exceeds leverage limit
        max_exposure = self._portfolio_value * self.config.max_portfolio_leverage
        scale_factor = min(1.0, max_exposure / (total_exposure + 1e-8))
        
        for symbol, value in target_positions.items():
            adjusted_value = value * scale_factor
            
            # Cap individual position
            max_position = self._portfolio_value * self.config.max_single_stock_exposure
            adjusted_value = np.clip(adjusted_value, -max_position, max_position)
            
            adjusted[symbol] = adjusted_value
            
        return adjusted
    
    def should_deleverage(self) -> Tuple[bool, float]:
        """
        Check if portfolio should deleverage.
        
        Returns:
            Tuple of (should_deleverage, target_scale)
        """
        current_dd = abs(self._calculate_current_drawdown())
        dd_limit = self.config.max_drawdown_limit
        
        # Progressive deleveraging as drawdown approaches limit
        if current_dd > dd_limit * 0.5:
            # Linear scale from 100% at 50% of limit to 0% at limit
            remaining_buffer = max(0, dd_limit - current_dd)
            scale = remaining_buffer / (dd_limit * 0.5)
            return True, max(0.1, scale)  # Minimum 10% exposure
            
        return False, 1.0
    
    def reset(self):
        """Reset risk manager state"""
        self._positions = {}
        self._portfolio_value = 0
        self._returns_history = []
        self._equity_history = []
        self._peak_equity = 0

