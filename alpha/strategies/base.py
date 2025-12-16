"""Base Strategy Class"""

from abc import ABC, abstractmethod
from typing import Dict, List, Optional, Any
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
import numpy as np
import pandas as pd


class OrderSide(Enum):
    BUY = "BUY"
    SELL = "SELL"


class OrderType(Enum):
    MARKET = "MARKET"
    LIMIT = "LIMIT"
    STOP = "STOP"
    STOP_LIMIT = "STOP_LIMIT"


@dataclass
class Order:
    """Trading order representation"""
    timestamp: datetime
    symbol: str
    side: OrderSide
    quantity: float
    order_type: OrderType = OrderType.MARKET
    limit_price: Optional[float] = None
    stop_price: Optional[float] = None
    metadata: Dict = field(default_factory=dict)
    
    def __post_init__(self):
        if self.quantity <= 0:
            raise ValueError("Order quantity must be positive")


@dataclass
class Position:
    """Current position in an asset"""
    symbol: str
    quantity: float
    entry_price: float
    entry_time: datetime
    current_price: float = 0.0
    unrealized_pnl: float = 0.0
    realized_pnl: float = 0.0
    
    def update_price(self, price: float):
        """Update current price and unrealized P&L"""
        self.current_price = price
        self.unrealized_pnl = self.quantity * (price - self.entry_price)
        
    @property
    def market_value(self) -> float:
        return self.quantity * self.current_price


class BaseStrategy(ABC):
    """
    Abstract base class for trading strategies.
    
    Strategies combine alpha signals with position sizing and
    risk management rules to generate trading orders.
    """
    
    def __init__(
        self,
        name: str,
        symbols: List[str],
        lookback: int = 20,
        max_position_size: float = 0.1,
        transaction_cost: float = 0.001,
    ):
        self.name = name
        self.symbols = symbols
        self.lookback = lookback
        self.max_position_size = max_position_size
        self.transaction_cost = transaction_cost
        
        self.positions: Dict[str, Position] = {}
        self.orders: List[Order] = []
        self.trade_history: List[Dict] = []
        self._portfolio_value = 0.0
        
    @abstractmethod
    def generate_signals(self, data: pd.DataFrame) -> Dict[str, float]:
        """
        Generate trading signals for each symbol.
        
        Args:
            data: Market data DataFrame with OHLCV
            
        Returns:
            Dictionary mapping symbols to signal values [-1, 1]
        """
        pass
    
    def on_data(
        self, 
        timestamp: datetime,
        data: pd.DataFrame,
        portfolio_value: float,
    ) -> List[Order]:
        """
        Process new market data and generate orders.
        
        Args:
            timestamp: Current timestamp
            data: Market data
            portfolio_value: Current portfolio value
            
        Returns:
            List of orders to execute
        """
        self._portfolio_value = portfolio_value
        
        # Update positions with current prices
        self._update_positions(data)
        
        # Generate signals
        signals = self.generate_signals(data)
        
        # Convert signals to orders
        orders = self._signals_to_orders(timestamp, signals, data, portfolio_value)
        
        self.orders.extend(orders)
        return orders
    
    def _update_positions(self, data: pd.DataFrame):
        """Update position prices"""
        for symbol, position in self.positions.items():
            if symbol in data.columns:
                price = data[symbol].iloc[-1]
            elif 'close' in data.columns:
                price = data['close'].iloc[-1]
            elif 'Close' in data.columns:
                price = data['Close'].iloc[-1]
            else:
                continue
            position.update_price(price)
            
    def _signals_to_orders(
        self,
        timestamp: datetime,
        signals: Dict[str, float],
        data: pd.DataFrame,
        portfolio_value: float,
    ) -> List[Order]:
        """Convert trading signals to orders"""
        orders = []
        
        for symbol, signal in signals.items():
            if abs(signal) < 0.01:  # Ignore very small signals
                continue
                
            # Get current position
            current_position = self.positions.get(symbol)
            current_qty = current_position.quantity if current_position else 0
            
            # Get current price
            if symbol in data.columns:
                price = data[symbol].iloc[-1]
            elif 'close' in data.columns:
                price = data['close'].iloc[-1]
            elif 'Close' in data.columns:
                price = data['Close'].iloc[-1]
            else:
                continue
                
            # Calculate target position
            target_value = signal * self.max_position_size * portfolio_value
            target_qty = target_value / price
            
            # Calculate order quantity
            order_qty = target_qty - current_qty
            
            if abs(order_qty * price) < 100:  # Min order value
                continue
                
            # Create order
            side = OrderSide.BUY if order_qty > 0 else OrderSide.SELL
            order = Order(
                timestamp=timestamp,
                symbol=symbol,
                side=side,
                quantity=abs(order_qty),
                order_type=OrderType.MARKET,
                metadata={"signal": signal}
            )
            orders.append(order)
            
        return orders
    
    def on_fill(
        self,
        order: Order,
        fill_price: float,
        fill_quantity: float,
        timestamp: datetime,
    ):
        """Process order fill"""
        symbol = order.symbol
        
        # Update position
        if symbol in self.positions:
            position = self.positions[symbol]
            
            if order.side == OrderSide.BUY:
                # Calculate new average price
                total_qty = position.quantity + fill_quantity
                if total_qty > 0:
                    avg_price = (
                        position.entry_price * position.quantity + 
                        fill_price * fill_quantity
                    ) / total_qty
                    position.entry_price = avg_price
                position.quantity += fill_quantity
            else:
                # Realize P&L on sell
                pnl = fill_quantity * (fill_price - position.entry_price)
                position.realized_pnl += pnl
                position.quantity -= fill_quantity
                
            # Remove position if closed
            if abs(position.quantity) < 1e-8:
                del self.positions[symbol]
        else:
            # New position
            qty = fill_quantity if order.side == OrderSide.BUY else -fill_quantity
            self.positions[symbol] = Position(
                symbol=symbol,
                quantity=qty,
                entry_price=fill_price,
                entry_time=timestamp,
                current_price=fill_price,
            )
            
        # Record trade
        self.trade_history.append({
            "timestamp": timestamp,
            "symbol": symbol,
            "side": order.side.value,
            "quantity": fill_quantity,
            "price": fill_price,
            "value": fill_quantity * fill_price,
        })
        
    def get_portfolio_exposure(self) -> float:
        """Calculate total portfolio exposure"""
        if self._portfolio_value == 0:
            return 0
        total_exposure = sum(abs(p.market_value) for p in self.positions.values())
        return total_exposure / self._portfolio_value
    
    def get_net_exposure(self) -> float:
        """Calculate net long/short exposure"""
        if self._portfolio_value == 0:
            return 0
        net_value = sum(p.market_value for p in self.positions.values())
        return net_value / self._portfolio_value
    
    def reset(self):
        """Reset strategy state"""
        self.positions = {}
        self.orders = []
        self.trade_history = []
        self._portfolio_value = 0.0
        
    def __repr__(self) -> str:
        return f"{self.__class__.__name__}(name={self.name}, symbols={self.symbols})"

