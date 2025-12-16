"""Performance Analytics Module"""

import numpy as np
import pandas as pd
from typing import Dict, Optional, Tuple
from dataclasses import dataclass


@dataclass
class PerformanceAnalytics:
    """
    Comprehensive performance analytics for trading strategies.
    
    Calculates risk-adjusted returns, drawdown analysis,
    and various performance ratios.
    """
    
    returns: pd.Series
    equity_curve: pd.Series
    risk_free_rate: float = 0.02
    periods_per_year: int = 252
    
    def compute_all_metrics(self) -> Dict[str, float]:
        """Compute all performance metrics"""
        metrics = {}
        
        # Return metrics
        metrics['total_return'] = self.total_return()
        metrics['annual_return'] = self.annual_return()
        metrics['annual_volatility'] = self.annual_volatility()
        
        # Risk-adjusted metrics
        metrics['sharpe_ratio'] = self.sharpe_ratio()
        metrics['sortino_ratio'] = self.sortino_ratio()
        metrics['calmar_ratio'] = self.calmar_ratio()
        
        # Drawdown metrics
        metrics['max_drawdown'] = self.max_drawdown()
        metrics['avg_drawdown'] = self.avg_drawdown()
        metrics['max_drawdown_duration'] = self.max_drawdown_duration()
        
        # Other metrics
        metrics['win_rate'] = self.win_rate()
        metrics['profit_factor'] = self.profit_factor()
        metrics['skewness'] = self.skewness()
        metrics['kurtosis'] = self.kurtosis()
        metrics['var_95'] = self.var(0.05)
        metrics['cvar_95'] = self.cvar(0.05)
        
        return metrics
    
    def total_return(self) -> float:
        """Calculate total return"""
        if len(self.equity_curve) < 2:
            return 0.0
        return (self.equity_curve.iloc[-1] / self.equity_curve.iloc[0]) - 1
    
    def annual_return(self) -> float:
        """Calculate annualized return"""
        total_ret = self.total_return()
        n_years = len(self.returns) / self.periods_per_year
        if n_years <= 0:
            return 0.0
        return (1 + total_ret) ** (1 / n_years) - 1
    
    def annual_volatility(self) -> float:
        """Calculate annualized volatility"""
        if len(self.returns) < 2:
            return 0.0
        return self.returns.std() * np.sqrt(self.periods_per_year)
    
    def sharpe_ratio(self) -> float:
        """Calculate Sharpe ratio"""
        excess_return = self.annual_return() - self.risk_free_rate
        vol = self.annual_volatility()
        if vol == 0:
            return 0.0
        return excess_return / vol
    
    def sortino_ratio(self) -> float:
        """Calculate Sortino ratio (downside risk adjusted)"""
        excess_return = self.annual_return() - self.risk_free_rate
        downside_returns = self.returns[self.returns < 0]
        
        if len(downside_returns) == 0:
            return float('inf') if excess_return > 0 else 0.0
            
        downside_std = downside_returns.std() * np.sqrt(self.periods_per_year)
        if downside_std == 0:
            return 0.0
        return excess_return / downside_std
    
    def calmar_ratio(self) -> float:
        """Calculate Calmar ratio (return / max drawdown)"""
        mdd = abs(self.max_drawdown())
        if mdd == 0:
            return 0.0
        return self.annual_return() / mdd
    
    def max_drawdown(self) -> float:
        """Calculate maximum drawdown"""
        if len(self.equity_curve) < 2:
            return 0.0
        cummax = self.equity_curve.cummax()
        drawdown = (self.equity_curve - cummax) / cummax
        return drawdown.min()
    
    def avg_drawdown(self) -> float:
        """Calculate average drawdown"""
        if len(self.equity_curve) < 2:
            return 0.0
        cummax = self.equity_curve.cummax()
        drawdown = (self.equity_curve - cummax) / cummax
        return drawdown[drawdown < 0].mean() if (drawdown < 0).any() else 0.0
    
    def max_drawdown_duration(self) -> int:
        """Calculate maximum drawdown duration in periods"""
        if len(self.equity_curve) < 2:
            return 0
            
        cummax = self.equity_curve.cummax()
        drawdown = (self.equity_curve - cummax) / cummax
        
        # Find drawdown periods
        in_drawdown = drawdown < 0
        
        # Calculate duration of each drawdown
        max_duration = 0
        current_duration = 0
        
        for is_dd in in_drawdown:
            if is_dd:
                current_duration += 1
                max_duration = max(max_duration, current_duration)
            else:
                current_duration = 0
                
        return max_duration
    
    def win_rate(self) -> float:
        """Calculate win rate (percentage of positive returns)"""
        if len(self.returns) == 0:
            return 0.0
        return (self.returns > 0).mean()
    
    def profit_factor(self) -> float:
        """Calculate profit factor (gross profit / gross loss)"""
        gains = self.returns[self.returns > 0].sum()
        losses = abs(self.returns[self.returns < 0].sum())
        
        if losses == 0:
            return float('inf') if gains > 0 else 0.0
        return gains / losses
    
    def skewness(self) -> float:
        """Calculate return skewness"""
        if len(self.returns) < 3:
            return 0.0
        return self.returns.skew()
    
    def kurtosis(self) -> float:
        """Calculate return kurtosis"""
        if len(self.returns) < 4:
            return 0.0
        return self.returns.kurtosis()
    
    def var(self, alpha: float = 0.05) -> float:
        """Calculate Value at Risk at given confidence level"""
        if len(self.returns) < 10:
            return 0.0
        return np.percentile(self.returns, alpha * 100)
    
    def cvar(self, alpha: float = 0.05) -> float:
        """Calculate Conditional VaR (Expected Shortfall)"""
        var = self.var(alpha)
        return self.returns[self.returns <= var].mean()
    
    def drawdown_series(self) -> pd.Series:
        """Get full drawdown series"""
        cummax = self.equity_curve.cummax()
        return (self.equity_curve - cummax) / cummax
    
    def rolling_sharpe(self, window: int = 63) -> pd.Series:
        """Calculate rolling Sharpe ratio"""
        rolling_ret = self.returns.rolling(window).mean() * self.periods_per_year
        rolling_vol = self.returns.rolling(window).std() * np.sqrt(self.periods_per_year)
        return (rolling_ret - self.risk_free_rate) / (rolling_vol + 1e-8)
    
    def rolling_volatility(self, window: int = 21) -> pd.Series:
        """Calculate rolling volatility"""
        return self.returns.rolling(window).std() * np.sqrt(self.periods_per_year)
    
    def monthly_returns(self) -> pd.DataFrame:
        """Calculate monthly returns table"""
        # Resample to monthly
        monthly = self.returns.resample('M').apply(lambda x: (1 + x).prod() - 1)
        
        # Create pivot table
        monthly_df = pd.DataFrame({
            'year': monthly.index.year,
            'month': monthly.index.month,
            'return': monthly.values
        })
        
        pivot = monthly_df.pivot(index='year', columns='month', values='return')
        pivot.columns = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun',
                        'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec'][:len(pivot.columns)]
        
        return pivot
    
    def information_ratio(self, benchmark_returns: pd.Series) -> float:
        """Calculate Information Ratio vs benchmark"""
        excess = self.returns - benchmark_returns
        if len(excess) < 2:
            return 0.0
        tracking_error = excess.std() * np.sqrt(self.periods_per_year)
        if tracking_error == 0:
            return 0.0
        return (excess.mean() * self.periods_per_year) / tracking_error
    
    def beta(self, benchmark_returns: pd.Series) -> float:
        """Calculate beta vs benchmark"""
        if len(self.returns) < 2:
            return 1.0
        covariance = self.returns.cov(benchmark_returns)
        benchmark_var = benchmark_returns.var()
        if benchmark_var == 0:
            return 1.0
        return covariance / benchmark_var
    
    def alpha(self, benchmark_returns: pd.Series) -> float:
        """Calculate Jensen's alpha"""
        b = self.beta(benchmark_returns)
        return self.annual_return() - (self.risk_free_rate + b * (
            benchmark_returns.mean() * self.periods_per_year - self.risk_free_rate
        ))


def compute_trade_statistics(trades: pd.DataFrame) -> Dict[str, float]:
    """Compute detailed trade statistics"""
    if trades.empty:
        return {}
        
    stats = {}
    
    # Basic counts
    stats['total_trades'] = len(trades)
    stats['buy_trades'] = (trades['side'] == 'BUY').sum()
    stats['sell_trades'] = (trades['side'] == 'SELL').sum()
    
    # P&L statistics if available
    if 'pnl' in trades.columns:
        pnl = trades['pnl']
        stats['total_pnl'] = pnl.sum()
        stats['avg_pnl'] = pnl.mean()
        stats['std_pnl'] = pnl.std()
        
        winning = pnl[pnl > 0]
        losing = pnl[pnl < 0]
        
        stats['winning_trades'] = len(winning)
        stats['losing_trades'] = len(losing)
        stats['win_rate'] = len(winning) / len(pnl) if len(pnl) > 0 else 0
        
        stats['avg_win'] = winning.mean() if len(winning) > 0 else 0
        stats['avg_loss'] = losing.mean() if len(losing) > 0 else 0
        stats['largest_win'] = winning.max() if len(winning) > 0 else 0
        stats['largest_loss'] = losing.min() if len(losing) > 0 else 0
        
        # Profit factor
        gross_profit = winning.sum() if len(winning) > 0 else 0
        gross_loss = abs(losing.sum()) if len(losing) > 0 else 0
        stats['profit_factor'] = gross_profit / gross_loss if gross_loss > 0 else float('inf')
        
    # Trade size statistics
    if 'value' in trades.columns:
        stats['total_volume'] = trades['value'].sum()
        stats['avg_trade_size'] = trades['value'].mean()
        
    # Cost statistics
    if 'cost' in trades.columns:
        stats['total_costs'] = trades['cost'].sum()
        
    return stats

