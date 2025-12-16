#!/usr/bin/env python
"""
Generate sample market data for testing and demonstration.
"""

import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from alpha.data.loader import DataLoader
from alpha.engine.simulation import MarketSimulator
import pandas as pd


def generate_all_sample_data():
    """Generate various sample datasets"""
    
    data_dir = Path(__file__).parent.parent / "data"
    data_dir.mkdir(exist_ok=True)
    
    loader = DataLoader()
    simulator = MarketSimulator()
    
    print("Generating sample data...")
    
    # 1. Single asset OHLCV data (5 years)
    print("  - Single asset OHLCV (5 years)...")
    single_asset = loader.generate_sample_data(
        n_periods=252 * 5,
        n_assets=1,
        start_date='2019-01-01',
        seed=42
    )
    single_asset.to_csv(data_dir / "sample_ohlcv.csv")
    
    # 2. Multi-asset data (10 assets)
    print("  - Multi-asset prices (10 assets)...")
    multi_asset = loader.generate_sample_data(
        n_periods=252 * 3,
        n_assets=10,
        start_date='2021-01-01',
        seed=123
    )
    multi_asset.to_csv(data_dir / "multi_asset.csv")
    
    # 3. Correlated assets for pairs trading
    print("  - Correlated pairs for stat arb...")
    correlated = simulator.generate_correlated_assets(
        n_periods=252 * 2,
        n_assets=4,
        seed=456
    )
    correlated.index = pd.date_range(start='2022-01-01', periods=len(correlated), freq='B')
    correlated.to_csv(data_dir / "correlated_assets.csv")
    
    # 4. Regime switching data
    print("  - Regime switching data...")
    regime_prices, regimes = simulator.generate_regime_switching(
        n_periods=252 * 3,
        seed=789
    )
    regime_data = pd.DataFrame({
        'price': regime_prices,
        'regime': regimes
    })
    regime_data.index = pd.date_range(start='2021-01-01', periods=len(regime_data), freq='B')
    regime_data.to_csv(data_dir / "regime_switching.csv")
    
    # 5. Mean reverting data (OU process)
    print("  - Mean reverting spread...")
    ou_data = simulator.generate_ou_process(
        n_periods=252 * 2,
        theta=0.15,
        mu=100,
        sigma=20,
        seed=321
    )
    ou_df = pd.DataFrame({'spread': ou_data})
    ou_df.index = pd.date_range(start='2022-01-01', periods=len(ou_df), freq='B')
    ou_df.to_csv(data_dir / "mean_reverting_spread.csv")
    
    print(f"\nSample data generated in: {data_dir}")
    print("\nFiles created:")
    for f in data_dir.glob("*.csv"):
        print(f"  - {f.name}")


if __name__ == "__main__":
    generate_all_sample_data()

