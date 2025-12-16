"""Market Simulation Module"""

import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass


@dataclass 
class MarketSimulator:
    """
    Market simulator for synthetic data generation and Monte Carlo analysis.
    
    Supports:
    - Geometric Brownian Motion (GBM)
    - Jump diffusion models
    - Mean-reverting processes (OU)
    - Regime-switching models
    """
    
    def generate_gbm(
        self,
        n_periods: int = 252,
        mu: float = 0.08,
        sigma: float = 0.20,
        s0: float = 100.0,
        dt: float = 1/252,
        seed: Optional[int] = None,
    ) -> pd.Series:
        """
        Generate price series using Geometric Brownian Motion.
        
        Args:
            n_periods: Number of periods to simulate
            mu: Annual drift (expected return)
            sigma: Annual volatility
            s0: Initial price
            dt: Time step (1/252 for daily)
            seed: Random seed for reproducibility
            
        Returns:
            Series of simulated prices
        """
        if seed is not None:
            np.random.seed(seed)
            
        # Generate random shocks
        z = np.random.standard_normal(n_periods)
        
        # Calculate returns using GBM formula
        drift = (mu - 0.5 * sigma ** 2) * dt
        diffusion = sigma * np.sqrt(dt) * z
        
        log_returns = drift + diffusion
        
        # Convert to prices
        prices = s0 * np.exp(np.cumsum(log_returns))
        prices = np.insert(prices, 0, s0)[:n_periods]
        
        return pd.Series(prices, name='close')
    
    def generate_jump_diffusion(
        self,
        n_periods: int = 252,
        mu: float = 0.08,
        sigma: float = 0.20,
        jump_intensity: float = 0.1,
        jump_mean: float = 0.0,
        jump_std: float = 0.05,
        s0: float = 100.0,
        dt: float = 1/252,
        seed: Optional[int] = None,
    ) -> pd.Series:
        """
        Generate price series using Jump Diffusion model (Merton).
        
        Args:
            n_periods: Number of periods
            mu: Annual drift
            sigma: Annual volatility
            jump_intensity: Expected number of jumps per year
            jump_mean: Mean jump size
            jump_std: Jump size standard deviation
            s0: Initial price
            dt: Time step
            seed: Random seed
            
        Returns:
            Series of simulated prices
        """
        if seed is not None:
            np.random.seed(seed)
            
        # GBM component
        z = np.random.standard_normal(n_periods)
        drift = (mu - 0.5 * sigma ** 2) * dt
        diffusion = sigma * np.sqrt(dt) * z
        
        # Jump component
        n_jumps = np.random.poisson(jump_intensity * dt, n_periods)
        jump_sizes = np.zeros(n_periods)
        
        for i in range(n_periods):
            if n_jumps[i] > 0:
                jump_sizes[i] = np.sum(
                    np.random.normal(jump_mean, jump_std, n_jumps[i])
                )
                
        # Combined returns
        log_returns = drift + diffusion + jump_sizes
        
        # Convert to prices
        prices = s0 * np.exp(np.cumsum(log_returns))
        prices = np.insert(prices, 0, s0)[:n_periods]
        
        return pd.Series(prices, name='close')
    
    def generate_ou_process(
        self,
        n_periods: int = 252,
        theta: float = 0.15,
        mu: float = 100.0,
        sigma: float = 20.0,
        x0: Optional[float] = None,
        dt: float = 1/252,
        seed: Optional[int] = None,
    ) -> pd.Series:
        """
        Generate series using Ornstein-Uhlenbeck mean-reverting process.
        
        Args:
            n_periods: Number of periods
            theta: Mean reversion speed
            mu: Long-term mean
            sigma: Volatility
            x0: Initial value (defaults to mu)
            dt: Time step
            seed: Random seed
            
        Returns:
            Series of simulated values
        """
        if seed is not None:
            np.random.seed(seed)
            
        x0 = x0 if x0 is not None else mu
        
        prices = np.zeros(n_periods)
        prices[0] = x0
        
        z = np.random.standard_normal(n_periods - 1)
        
        for i in range(1, n_periods):
            dx = theta * (mu - prices[i-1]) * dt + sigma * np.sqrt(dt) * z[i-1]
            prices[i] = prices[i-1] + dx
            
        return pd.Series(prices, name='close')
    
    def generate_regime_switching(
        self,
        n_periods: int = 252,
        regimes: List[Dict] = None,
        transition_matrix: Optional[np.ndarray] = None,
        s0: float = 100.0,
        dt: float = 1/252,
        seed: Optional[int] = None,
    ) -> Tuple[pd.Series, pd.Series]:
        """
        Generate price series with regime-switching dynamics.
        
        Args:
            n_periods: Number of periods
            regimes: List of regime parameters [{'mu': x, 'sigma': y}, ...]
            transition_matrix: Markov transition matrix
            s0: Initial price
            dt: Time step
            seed: Random seed
            
        Returns:
            Tuple of (prices, regime_labels)
        """
        if seed is not None:
            np.random.seed(seed)
            
        # Default regimes: bull and bear
        if regimes is None:
            regimes = [
                {'mu': 0.15, 'sigma': 0.12},  # Bull market
                {'mu': -0.10, 'sigma': 0.25},  # Bear market
            ]
            
        n_regimes = len(regimes)
        
        # Default transition matrix
        if transition_matrix is None:
            # High persistence in each regime
            p_stay = 0.98
            p_switch = (1 - p_stay) / (n_regimes - 1)
            transition_matrix = np.full((n_regimes, n_regimes), p_switch)
            np.fill_diagonal(transition_matrix, p_stay)
            
        # Generate regime sequence
        regime_seq = np.zeros(n_periods, dtype=int)
        regime_seq[0] = 0  # Start in first regime
        
        for i in range(1, n_periods):
            current_regime = regime_seq[i-1]
            regime_seq[i] = np.random.choice(
                n_regimes, 
                p=transition_matrix[current_regime]
            )
            
        # Generate returns based on regime
        z = np.random.standard_normal(n_periods)
        log_returns = np.zeros(n_periods)
        
        for i in range(n_periods):
            regime = regimes[regime_seq[i]]
            drift = (regime['mu'] - 0.5 * regime['sigma'] ** 2) * dt
            diffusion = regime['sigma'] * np.sqrt(dt) * z[i]
            log_returns[i] = drift + diffusion
            
        # Convert to prices
        prices = s0 * np.exp(np.cumsum(log_returns))
        prices = np.insert(prices, 0, s0)[:n_periods]
        
        return pd.Series(prices, name='close'), pd.Series(regime_seq, name='regime')
    
    def generate_correlated_assets(
        self,
        n_periods: int = 252,
        n_assets: int = 5,
        correlation_matrix: Optional[np.ndarray] = None,
        mus: Optional[np.ndarray] = None,
        sigmas: Optional[np.ndarray] = None,
        s0s: Optional[np.ndarray] = None,
        dt: float = 1/252,
        seed: Optional[int] = None,
    ) -> pd.DataFrame:
        """
        Generate correlated asset prices.
        
        Args:
            n_periods: Number of periods
            n_assets: Number of assets
            correlation_matrix: Asset correlation matrix
            mus: Array of drifts for each asset
            sigmas: Array of volatilities for each asset
            s0s: Initial prices
            dt: Time step
            seed: Random seed
            
        Returns:
            DataFrame with correlated price series
        """
        if seed is not None:
            np.random.seed(seed)
            
        # Default parameters
        if correlation_matrix is None:
            # Generate random correlation matrix
            A = np.random.randn(n_assets, n_assets)
            correlation_matrix = A @ A.T
            d = np.sqrt(np.diag(correlation_matrix))
            correlation_matrix = correlation_matrix / np.outer(d, d)
            
        if mus is None:
            mus = np.random.uniform(0.05, 0.15, n_assets)
        if sigmas is None:
            sigmas = np.random.uniform(0.15, 0.30, n_assets)
        if s0s is None:
            s0s = np.full(n_assets, 100.0)
            
        # Cholesky decomposition for correlated shocks
        L = np.linalg.cholesky(correlation_matrix)
        
        # Generate independent shocks
        z_independent = np.random.standard_normal((n_periods, n_assets))
        
        # Correlate shocks
        z_correlated = z_independent @ L.T
        
        # Generate prices for each asset
        prices = {}
        
        for i in range(n_assets):
            drift = (mus[i] - 0.5 * sigmas[i] ** 2) * dt
            diffusion = sigmas[i] * np.sqrt(dt) * z_correlated[:, i]
            log_returns = drift + diffusion
            
            price_series = s0s[i] * np.exp(np.cumsum(log_returns))
            prices[f'asset_{i}'] = np.insert(price_series, 0, s0s[i])[:n_periods]
            
        return pd.DataFrame(prices)
    
    def monte_carlo_simulation(
        self,
        strategy_func,
        n_simulations: int = 1000,
        n_periods: int = 252,
        **sim_params
    ) -> Dict[str, np.ndarray]:
        """
        Run Monte Carlo simulation for strategy robustness testing.
        
        Args:
            strategy_func: Function that takes price data and returns final PnL
            n_simulations: Number of Monte Carlo runs
            n_periods: Length of each simulation
            **sim_params: Parameters for price generation
            
        Returns:
            Dictionary with simulation results
        """
        final_values = []
        max_drawdowns = []
        sharpe_ratios = []
        
        for i in range(n_simulations):
            # Generate synthetic data
            prices = self.generate_gbm(
                n_periods=n_periods, 
                seed=i,
                **sim_params
            )
            
            # Run strategy
            try:
                result = strategy_func(prices)
                
                if isinstance(result, dict):
                    final_values.append(result.get('final_value', 0))
                    max_drawdowns.append(result.get('max_drawdown', 0))
                    sharpe_ratios.append(result.get('sharpe_ratio', 0))
                else:
                    final_values.append(result)
            except Exception:
                final_values.append(0)
                
        return {
            'final_values': np.array(final_values),
            'max_drawdowns': np.array(max_drawdowns) if max_drawdowns else None,
            'sharpe_ratios': np.array(sharpe_ratios) if sharpe_ratios else None,
            'mean_return': np.mean(final_values),
            'std_return': np.std(final_values),
            'median_return': np.median(final_values),
            'percentile_5': np.percentile(final_values, 5),
            'percentile_95': np.percentile(final_values, 95),
        }

