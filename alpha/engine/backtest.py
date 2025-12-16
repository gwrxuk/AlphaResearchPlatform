"""Backtesting Engine"""

import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Union, Type
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from alpha.strategies.base import BaseStrategy, Order, OrderSide, Position
from alpha.engine.performance import PerformanceAnalytics


@dataclass
class BacktestConfig:
    """Configuration for backtest"""
    initial_capital: float = 1_000_000
    transaction_cost: float = 0.001  # 10 bps
    slippage: float = 0.0005  # 5 bps
    margin_requirement: float = 0.5  # 50% margin
    max_leverage: float = 2.0
    risk_free_rate: float = 0.02  # 2% annual
    rebalance_frequency: str = "daily"  # daily, weekly, monthly


@dataclass
class BacktestResult:
    """Results from backtest"""
    equity_curve: pd.Series
    returns: pd.Series
    positions: pd.DataFrame
    trades: pd.DataFrame
    metrics: Dict[str, float]
    config: BacktestConfig
    strategy_name: str
    
    def summary(self) -> str:
        """Generate summary report"""
        lines = [
            f"\n{'='*60}",
            f"Backtest Results: {self.strategy_name}",
            f"{'='*60}",
            f"Period: {self.equity_curve.index[0]} to {self.equity_curve.index[-1]}",
            f"Initial Capital: ${self.config.initial_capital:,.2f}",
            f"Final Value: ${self.equity_curve.iloc[-1]:,.2f}",
            f"\nPerformance Metrics:",
            f"-"*40,
        ]
        
        for metric, value in self.metrics.items():
            if isinstance(value, float):
                if 'ratio' in metric.lower() or 'sharpe' in metric.lower():
                    lines.append(f"  {metric}: {value:.3f}")
                elif 'return' in metric.lower() or 'drawdown' in metric.lower():
                    lines.append(f"  {metric}: {value:.2%}")
                else:
                    lines.append(f"  {metric}: {value:.4f}")
            else:
                lines.append(f"  {metric}: {value}")
                
        lines.append(f"\nTrade Statistics:")
        lines.append(f"-"*40)
        lines.append(f"  Total Trades: {len(self.trades)}")
        
        if len(self.trades) > 0:
            win_rate = (self.trades['pnl'] > 0).mean() if 'pnl' in self.trades.columns else 0
            lines.append(f"  Win Rate: {win_rate:.2%}")
            
        return "\n".join(lines)
    
    def plot_equity_curve(self):
        """Plot equity curve using matplotlib"""
        try:
            import matplotlib.pyplot as plt
            
            fig, axes = plt.subplots(3, 1, figsize=(12, 10))
            
            # Equity curve
            axes[0].plot(self.equity_curve, label='Portfolio Value', linewidth=2)
            axes[0].set_title(f'Equity Curve - {self.strategy_name}')
            axes[0].set_ylabel('Portfolio Value ($)')
            axes[0].legend()
            axes[0].grid(True, alpha=0.3)
            
            # Returns
            axes[1].plot(self.returns.cumsum(), label='Cumulative Returns', linewidth=2)
            axes[1].set_title('Cumulative Returns')
            axes[1].set_ylabel('Cumulative Return')
            axes[1].legend()
            axes[1].grid(True, alpha=0.3)
            
            # Drawdown
            cummax = self.equity_curve.cummax()
            drawdown = (self.equity_curve - cummax) / cummax
            axes[2].fill_between(drawdown.index, drawdown, 0, alpha=0.3, color='red')
            axes[2].set_title('Drawdown')
            axes[2].set_ylabel('Drawdown')
            axes[2].grid(True, alpha=0.3)
            
            plt.tight_layout()
            return fig
        except ImportError:
            print("matplotlib not available for plotting")
            return None


class BacktestEngine:
    """
    Event-driven backtesting engine.
    
    Simulates trading with realistic transaction costs, slippage,
    and position management.
    """
    
    def __init__(
        self,
        initial_capital: float = 1_000_000,
        transaction_cost: float = 0.001,
        slippage: float = 0.0005,
        **kwargs
    ):
        self.config = BacktestConfig(
            initial_capital=initial_capital,
            transaction_cost=transaction_cost,
            slippage=slippage,
            **kwargs
        )
        
        self._cash: float = initial_capital
        self._positions: Dict[str, Position] = {}
        self._equity_history: List[tuple] = []
        self._trade_history: List[Dict] = []
        self._position_history: List[Dict] = []
        
    def run(
        self,
        strategy: BaseStrategy,
        data: pd.DataFrame,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
    ) -> BacktestResult:
        """
        Run backtest with given strategy and data.
        
        Args:
            strategy: Trading strategy instance
            data: Market data with OHLCV columns
            start_date: Optional start date filter
            end_date: Optional end date filter
            
        Returns:
            BacktestResult with equity curve, metrics, and trades
        """
        # Reset state
        self._reset()
        strategy.reset()
        
        # Filter data by date
        if start_date:
            data = data[data.index >= start_date]
        if end_date:
            data = data[data.index <= end_date]
            
        if len(data) < strategy.lookback + 1:
            raise ValueError("Insufficient data for strategy lookback period")
            
        # Main backtest loop
        for i in range(strategy.lookback, len(data)):
            timestamp = data.index[i]
            current_data = data.iloc[:i+1]
            current_prices = data.iloc[i]
            
            # Update positions with current prices
            self._update_positions(current_prices)
            
            # Calculate portfolio value
            portfolio_value = self._calculate_portfolio_value(current_prices)
            
            # Generate orders from strategy
            orders = strategy.on_data(timestamp, current_data, portfolio_value)
            
            # Execute orders
            for order in orders:
                self._execute_order(order, current_prices, timestamp)
                
            # Record state
            self._equity_history.append((timestamp, portfolio_value))
            self._record_positions(timestamp)
            
        # Compute results
        return self._compute_results(strategy.name)
    
    def _reset(self):
        """Reset engine state"""
        self._cash = self.config.initial_capital
        self._positions = {}
        self._equity_history = []
        self._trade_history = []
        self._position_history = []
        
    def _update_positions(self, prices: pd.Series):
        """Update position prices"""
        for symbol, position in self._positions.items():
            if symbol in prices.index:
                price = prices[symbol]
            elif 'close' in prices.index:
                price = prices['close']
            elif 'Close' in prices.index:
                price = prices['Close']
            else:
                continue
            position.update_price(price)
            
    def _calculate_portfolio_value(self, prices: pd.Series) -> float:
        """Calculate total portfolio value"""
        position_value = 0
        for symbol, position in self._positions.items():
            if symbol in prices.index:
                price = prices[symbol]
            elif 'close' in prices.index:
                price = prices['close']
            elif 'Close' in prices.index:
                price = prices['Close']
            else:
                price = position.current_price
            position_value += position.quantity * price
            
        return self._cash + position_value
    
    def _execute_order(
        self, 
        order: Order, 
        prices: pd.Series,
        timestamp: datetime
    ):
        """Execute order with transaction costs and slippage"""
        # Get execution price
        if order.symbol in prices.index:
            base_price = prices[order.symbol]
        elif 'close' in prices.index:
            base_price = prices['close']
        elif 'Close' in prices.index:
            base_price = prices['Close']
        else:
            return  # Cannot execute
            
        # Apply slippage
        slippage_impact = base_price * self.config.slippage
        if order.side == OrderSide.BUY:
            fill_price = base_price + slippage_impact
        else:
            fill_price = base_price - slippage_impact
            
        # Calculate costs
        trade_value = order.quantity * fill_price
        transaction_cost = trade_value * self.config.transaction_cost
        
        # Check if we have enough cash for buys
        if order.side == OrderSide.BUY:
            total_cost = trade_value + transaction_cost
            if total_cost > self._cash:
                # Reduce order size to fit available cash
                order.quantity = (self._cash - transaction_cost) / fill_price
                if order.quantity <= 0:
                    return
                trade_value = order.quantity * fill_price
                transaction_cost = trade_value * self.config.transaction_cost
                
        # Update cash
        if order.side == OrderSide.BUY:
            self._cash -= (trade_value + transaction_cost)
        else:
            self._cash += (trade_value - transaction_cost)
            
        # Update positions
        symbol = order.symbol
        if symbol in self._positions:
            position = self._positions[symbol]
            
            if order.side == OrderSide.BUY:
                # Add to position
                total_qty = position.quantity + order.quantity
                if total_qty > 0:
                    avg_price = (
                        position.entry_price * position.quantity +
                        fill_price * order.quantity
                    ) / total_qty
                    position.entry_price = avg_price
                position.quantity += order.quantity
            else:
                # Close/reduce position
                pnl = order.quantity * (fill_price - position.entry_price)
                position.realized_pnl += pnl
                position.quantity -= order.quantity
                
            # Remove if closed
            if abs(position.quantity) < 1e-8:
                del self._positions[symbol]
        else:
            # New position
            qty = order.quantity if order.side == OrderSide.BUY else -order.quantity
            self._positions[symbol] = Position(
                symbol=symbol,
                quantity=qty,
                entry_price=fill_price,
                entry_time=timestamp,
                current_price=fill_price,
            )
            
        # Record trade
        self._trade_history.append({
            'timestamp': timestamp,
            'symbol': symbol,
            'side': order.side.value,
            'quantity': order.quantity,
            'price': fill_price,
            'value': trade_value,
            'cost': transaction_cost,
            'pnl': 0,  # Will be calculated on close
        })
        
    def _record_positions(self, timestamp: datetime):
        """Record current positions"""
        for symbol, position in self._positions.items():
            self._position_history.append({
                'timestamp': timestamp,
                'symbol': symbol,
                'quantity': position.quantity,
                'entry_price': position.entry_price,
                'current_price': position.current_price,
                'unrealized_pnl': position.unrealized_pnl,
                'market_value': position.market_value,
            })
            
    def _compute_results(self, strategy_name: str) -> BacktestResult:
        """Compute backtest results and metrics"""
        # Create equity curve
        equity_df = pd.DataFrame(
            self._equity_history, 
            columns=['timestamp', 'value']
        ).set_index('timestamp')
        equity_curve = equity_df['value']
        
        # Calculate returns
        returns = equity_curve.pct_change().dropna()
        
        # Create positions DataFrame
        positions_df = pd.DataFrame(self._position_history)
        
        # Create trades DataFrame
        trades_df = pd.DataFrame(self._trade_history)
        
        # Calculate performance metrics
        analytics = PerformanceAnalytics(
            returns=returns,
            equity_curve=equity_curve,
            risk_free_rate=self.config.risk_free_rate,
        )
        metrics = analytics.compute_all_metrics()
        
        return BacktestResult(
            equity_curve=equity_curve,
            returns=returns,
            positions=positions_df,
            trades=trades_df,
            metrics=metrics,
            config=self.config,
            strategy_name=strategy_name,
        )


class WalkForwardEngine(BacktestEngine):
    """
    Walk-forward optimization engine.
    
    Splits data into in-sample and out-of-sample periods
    for more robust backtesting.
    """
    
    def __init__(
        self,
        in_sample_pct: float = 0.7,
        n_splits: int = 5,
        **kwargs
    ):
        super().__init__(**kwargs)
        self.in_sample_pct = in_sample_pct
        self.n_splits = n_splits
        
    def run_walk_forward(
        self,
        strategy_class: Type[BaseStrategy],
        strategy_params: Dict,
        data: pd.DataFrame,
        param_grid: Optional[Dict] = None,
    ) -> List[BacktestResult]:
        """
        Run walk-forward analysis.
        
        Args:
            strategy_class: Strategy class to instantiate
            strategy_params: Base strategy parameters
            data: Market data
            param_grid: Optional parameter grid for optimization
            
        Returns:
            List of BacktestResult for each out-of-sample period
        """
        results = []
        n_samples = len(data)
        split_size = n_samples // self.n_splits
        
        for i in range(self.n_splits - 1):
            # Define in-sample and out-of-sample periods
            is_start = i * split_size
            is_end = int((i + self.in_sample_pct) * split_size) + is_start
            oos_start = is_end
            oos_end = min((i + 1) * split_size + is_start, n_samples)
            
            is_data = data.iloc[is_start:is_end]
            oos_data = data.iloc[oos_start:oos_end]
            
            # Optimize on in-sample (if param_grid provided)
            if param_grid:
                best_params = self._optimize_params(
                    strategy_class, 
                    strategy_params, 
                    is_data, 
                    param_grid
                )
                strategy_params.update(best_params)
                
            # Test on out-of-sample
            strategy = strategy_class(**strategy_params)
            result = self.run(strategy, oos_data)
            results.append(result)
            
        return results
    
    def _optimize_params(
        self,
        strategy_class: Type[BaseStrategy],
        base_params: Dict,
        data: pd.DataFrame,
        param_grid: Dict,
    ) -> Dict:
        """Optimize parameters on in-sample data"""
        best_sharpe = float('-inf')
        best_params = {}
        
        # Simple grid search
        from itertools import product
        
        param_names = list(param_grid.keys())
        param_values = list(param_grid.values())
        
        for values in product(*param_values):
            params = base_params.copy()
            params.update(dict(zip(param_names, values)))
            
            try:
                strategy = strategy_class(**params)
                result = self.run(strategy, data)
                sharpe = result.metrics.get('sharpe_ratio', float('-inf'))
                
                if sharpe > best_sharpe:
                    best_sharpe = sharpe
                    best_params = dict(zip(param_names, values))
            except Exception:
                continue
                
        return best_params

