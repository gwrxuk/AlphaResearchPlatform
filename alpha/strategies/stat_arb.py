"""Statistical Arbitrage Strategies"""

import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Tuple
from alpha.strategies.base import BaseStrategy
from alpha.models.stat_arb import StatArbAlpha, KalmanFilterAlpha


class StatArbStrategy(BaseStrategy):
    """
    Statistical Arbitrage trading strategy.
    
    Trades mean reversion in spreads between cointegrated assets
    or within single assets using OU process parameters.
    """
    
    def __init__(
        self,
        symbols: List[str],
        lookback: int = 60,
        z_entry: float = 2.0,
        z_exit: float = 0.5,
        max_half_life: int = 30,
        **kwargs
    ):
        super().__init__(
            name="stat_arb_strategy",
            symbols=symbols,
            lookback=lookback,
            **kwargs
        )
        self.z_entry = z_entry
        self.z_exit = z_exit
        self.max_half_life = max_half_life
        
        self.alpha = StatArbAlpha(
            lookback=lookback,
            z_entry=z_entry,
            z_exit=z_exit,
            half_life_max=max_half_life,
        )
        
        self._current_spread_z: float = 0.0
        self._in_trade: bool = False
        
    def generate_signals(self, data: pd.DataFrame) -> Dict[str, float]:
        """Generate stat arb signals"""
        signals = {}
        
        # Compute alpha
        alpha_signal = self.alpha.compute(data)
        current_alpha = alpha_signal.iloc[-1] if isinstance(alpha_signal, pd.Series) else alpha_signal
        
        # Calculate current z-score for position management
        close = data['close'] if 'close' in data.columns else data['Close']
        ma = close.rolling(self.lookback).mean()
        std = close.rolling(self.lookback).std()
        self._current_spread_z = (close.iloc[-1] - ma.iloc[-1]) / (std.iloc[-1] + 1e-8)
        
        # Entry/exit logic
        if not self._in_trade:
            if abs(self._current_spread_z) >= self.z_entry:
                self._in_trade = True
                for symbol in self.symbols:
                    signals[symbol] = current_alpha
            else:
                for symbol in self.symbols:
                    signals[symbol] = 0
        else:
            if abs(self._current_spread_z) <= self.z_exit:
                self._in_trade = False
                for symbol in self.symbols:
                    signals[symbol] = 0
            else:
                for symbol in self.symbols:
                    signals[symbol] = current_alpha
                    
        return signals


class PairsTradingStrategy(BaseStrategy):
    """
    Pairs trading strategy for two cointegrated assets.
    
    Maintains dollar-neutral positions in the pair.
    """
    
    def __init__(
        self,
        symbols: List[str],  # Should be exactly 2 symbols
        lookback: int = 60,
        z_entry: float = 2.0,
        z_exit: float = 0.5,
        hedge_ratio: Optional[float] = None,
        **kwargs
    ):
        if len(symbols) != 2:
            raise ValueError("PairsTradingStrategy requires exactly 2 symbols")
            
        super().__init__(
            name="pairs_trading",
            symbols=symbols,
            lookback=lookback,
            **kwargs
        )
        self.z_entry = z_entry
        self.z_exit = z_exit
        self.hedge_ratio = hedge_ratio
        self._estimated_hedge_ratio: float = 1.0
        
    def generate_signals(self, data: pd.DataFrame) -> Dict[str, float]:
        """Generate pairs trading signals"""
        symbol_a, symbol_b = self.symbols
        
        # Get price series
        if symbol_a in data.columns and symbol_b in data.columns:
            price_a = data[symbol_a]
            price_b = data[symbol_b]
        else:
            # Assume single asset with close price
            close = data['close'] if 'close' in data.columns else data['Close']
            return {symbol_a: 0, symbol_b: 0}
            
        # Estimate hedge ratio if not provided
        if self.hedge_ratio is None:
            self._estimated_hedge_ratio = self._estimate_hedge_ratio(price_a, price_b)
        else:
            self._estimated_hedge_ratio = self.hedge_ratio
            
        # Calculate spread
        spread = price_a - self._estimated_hedge_ratio * price_b
        
        # Z-score of spread
        spread_ma = spread.rolling(self.lookback).mean()
        spread_std = spread.rolling(self.lookback).std()
        z_score = (spread.iloc[-1] - spread_ma.iloc[-1]) / (spread_std.iloc[-1] + 1e-8)
        
        # Generate signals
        signals = {}
        
        if abs(z_score) >= self.z_entry:
            # Entry signal
            if z_score > 0:
                # Spread too high: short A, long B
                signals[symbol_a] = -1
                signals[symbol_b] = self._estimated_hedge_ratio
            else:
                # Spread too low: long A, short B
                signals[symbol_a] = 1
                signals[symbol_b] = -self._estimated_hedge_ratio
        elif abs(z_score) <= self.z_exit:
            # Exit signal
            signals[symbol_a] = 0
            signals[symbol_b] = 0
        else:
            # Hold current position (return current signal direction)
            direction = -1 if z_score > 0 else 1
            signals[symbol_a] = direction * 0.5
            signals[symbol_b] = -direction * 0.5 * self._estimated_hedge_ratio
            
        return signals
    
    def _estimate_hedge_ratio(self, y: pd.Series, x: pd.Series) -> float:
        """Estimate hedge ratio using rolling OLS"""
        # Use last lookback period
        y_recent = y.tail(self.lookback)
        x_recent = x.tail(self.lookback)
        
        # OLS regression
        x_mean = x_recent.mean()
        y_mean = y_recent.mean()
        
        beta = ((x_recent - x_mean) * (y_recent - y_mean)).sum() / (
            ((x_recent - x_mean) ** 2).sum() + 1e-8
        )
        
        return abs(beta)  # Use absolute value for hedge ratio


class BasketStatArbStrategy(BaseStrategy):
    """
    Statistical arbitrage strategy for baskets of assets.
    
    Creates a synthetic spread from weighted basket and trades
    mean reversion.
    """
    
    def __init__(
        self,
        symbols: List[str],
        lookback: int = 60,
        weights: Optional[Dict[str, float]] = None,
        z_entry: float = 2.0,
        z_exit: float = 0.5,
        **kwargs
    ):
        super().__init__(
            name="basket_stat_arb",
            symbols=symbols,
            lookback=lookback,
            **kwargs
        )
        self.z_entry = z_entry
        self.z_exit = z_exit
        
        # Default to equal weights if not provided
        if weights is None:
            n = len(symbols)
            self.weights = {s: 1/n for s in symbols}
        else:
            self.weights = weights
            
    def generate_signals(self, data: pd.DataFrame) -> Dict[str, float]:
        """Generate basket stat arb signals"""
        signals = {}
        
        # Calculate basket value
        basket = pd.Series(0, index=data.index)
        for symbol, weight in self.weights.items():
            if symbol in data.columns:
                basket += weight * data[symbol]
                
        if basket.sum() == 0:
            # Fallback to single asset
            close = data['close'] if 'close' in data.columns else data['Close']
            basket = close
            
        # Z-score
        basket_ma = basket.rolling(self.lookback).mean()
        basket_std = basket.rolling(self.lookback).std()
        z_score = (basket.iloc[-1] - basket_ma.iloc[-1]) / (basket_std.iloc[-1] + 1e-8)
        
        # Generate signals proportional to weights
        if abs(z_score) >= self.z_entry:
            for symbol in self.symbols:
                weight = self.weights.get(symbol, 0)
                signal = -np.sign(z_score) * abs(weight)
                signals[symbol] = signal
        elif abs(z_score) <= self.z_exit:
            for symbol in self.symbols:
                signals[symbol] = 0
        else:
            # Partial signal
            for symbol in self.symbols:
                weight = self.weights.get(symbol, 0)
                signal = -np.sign(z_score) * abs(weight) * 0.5
                signals[symbol] = signal
                
        return signals

