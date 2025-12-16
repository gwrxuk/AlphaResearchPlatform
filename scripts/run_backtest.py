#!/usr/bin/env python
"""
Example backtest script demonstrating the alpha research platform.
"""

import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from alpha.data.loader import DataLoader
from alpha.data.features import FeatureEngineering
from alpha.models.momentum import MomentumAlpha
from alpha.models.mean_reversion import MeanReversionAlpha
from alpha.models.stat_arb import StatArbAlpha
from alpha.strategies.momentum import MomentumStrategy
from alpha.strategies.mean_reversion import MeanReversionStrategy
from alpha.engine.backtest import BacktestEngine
from alpha.risk.manager import RiskManager


def run_momentum_backtest():
    """Run a momentum strategy backtest"""
    print("=" * 60)
    print("MOMENTUM STRATEGY BACKTEST")
    print("=" * 60)
    
    # Load data
    loader = DataLoader()
    data = loader.generate_sample_data(n_periods=252 * 5, seed=42)
    
    # Add features
    fe = FeatureEngineering()
    data = fe.add_all_features(data)
    
    # Initialize strategy
    strategy = MomentumStrategy(
        symbols=["ASSET"],
        lookback=20,
        threshold=0.01,
        momentum_type="composite",
        max_position_size=0.15,
    )
    
    # Run backtest
    engine = BacktestEngine(
        initial_capital=1_000_000,
        transaction_cost=0.001,
        slippage=0.0005,
    )
    
    result = engine.run(strategy, data)
    
    # Print results
    print(result.summary())
    
    return result


def run_mean_reversion_backtest():
    """Run a mean reversion strategy backtest"""
    print("\n" + "=" * 60)
    print("MEAN REVERSION STRATEGY BACKTEST")
    print("=" * 60)
    
    # Load data
    loader = DataLoader()
    data = loader.generate_sample_data(n_periods=252 * 5, seed=42)
    
    # Initialize strategy
    strategy = MeanReversionStrategy(
        symbols=["ASSET"],
        lookback=20,
        z_entry=2.0,
        z_exit=0.5,
        max_position_size=0.15,
    )
    
    # Run backtest
    engine = BacktestEngine(
        initial_capital=1_000_000,
        transaction_cost=0.001,
        slippage=0.0005,
    )
    
    result = engine.run(strategy, data)
    
    # Print results
    print(result.summary())
    
    return result


def compare_alphas():
    """Compare different alpha models"""
    print("\n" + "=" * 60)
    print("ALPHA MODEL COMPARISON")
    print("=" * 60)
    
    # Load data
    loader = DataLoader()
    data = loader.generate_sample_data(n_periods=252 * 3, seed=42)
    
    # Initialize alphas
    alphas = {
        "Momentum": MomentumAlpha(lookback=20),
        "Mean Reversion": MeanReversionAlpha(lookback=20),
        "Stat Arb": StatArbAlpha(lookback=60),
    }
    
    # Forward returns for IC calculation
    forward_returns = data['close'].pct_change(5).shift(-5)
    
    print("\nAlpha Information Coefficients (IC):")
    print("-" * 40)
    
    for name, alpha in alphas.items():
        signal = alpha.compute(data)
        
        # Calculate IC
        valid_idx = ~(signal.isna() | forward_returns.isna())
        ic = signal[valid_idx].corr(forward_returns[valid_idx], method='spearman')
        
        print(f"  {name}: IC = {ic:.4f}")
        
    print()


if __name__ == "__main__":
    # Run all demonstrations
    momentum_result = run_momentum_backtest()
    mean_reversion_result = run_mean_reversion_backtest()
    compare_alphas()
    
    print("\n" + "=" * 60)
    print("BACKTEST COMPARISON")
    print("=" * 60)
    print(f"\nMomentum Sharpe:       {momentum_result.metrics['sharpe_ratio']:.3f}")
    print(f"Mean Reversion Sharpe: {mean_reversion_result.metrics['sharpe_ratio']:.3f}")
    print(f"\nMomentum Max DD:       {momentum_result.metrics['max_drawdown']:.2%}")
    print(f"Mean Reversion Max DD: {mean_reversion_result.metrics['max_drawdown']:.2%}")

