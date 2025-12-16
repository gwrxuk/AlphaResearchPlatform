"""
Alpha Research Platform - FastAPI Application
"""

from fastapi import FastAPI, Request, HTTPException
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from fastapi.responses import HTMLResponse, JSONResponse
from pydantic import BaseModel
from typing import Dict, List, Optional
import numpy as np
import pandas as pd
from datetime import datetime
import json
from pathlib import Path

# Import alpha modules
import sys
sys.path.insert(0, str(Path(__file__).parent.parent))

from alpha.data.loader import DataLoader
from alpha.data.features import FeatureEngineering
from alpha.data.timeseries import TimeSeriesAnalysis
from alpha.models.momentum import MomentumAlpha
from alpha.models.mean_reversion import MeanReversionAlpha
from alpha.models.stat_arb import StatArbAlpha
from alpha.strategies.momentum import MomentumStrategy
from alpha.strategies.mean_reversion import MeanReversionStrategy
from alpha.engine.backtest import BacktestEngine
from alpha.engine.performance import PerformanceAnalytics
from alpha.engine.simulation import MarketSimulator
from alpha.risk.manager import RiskManager

app = FastAPI(
    title="Alpha Research Platform",
    description="Quantitative Research & Systematic Trading Platform",
    version="1.0.0"
)

# Setup templates
templates_dir = Path(__file__).parent / "templates"
templates_dir.mkdir(exist_ok=True)
templates = Jinja2Templates(directory=str(templates_dir))

# Global data cache
_data_cache: Dict[str, pd.DataFrame] = {}
_backtest_results: Dict[str, dict] = {}


class BacktestRequest(BaseModel):
    strategy: str = "momentum"
    lookback: int = 20
    initial_capital: float = 1000000
    transaction_cost: float = 0.001
    start_date: Optional[str] = None
    end_date: Optional[str] = None


class AlphaRequest(BaseModel):
    alpha_type: str = "momentum"
    lookback: int = 20


def get_sample_data() -> pd.DataFrame:
    """Get or generate sample market data"""
    if 'sample' not in _data_cache:
        loader = DataLoader()
        _data_cache['sample'] = loader.generate_sample_data(
            n_periods=252 * 5,
            seed=42
        )
    return _data_cache['sample']


@app.get("/", response_class=HTMLResponse)
async def dashboard(request: Request):
    """Main dashboard page"""
    return templates.TemplateResponse(
        "dashboard.html",
        {"request": request, "title": "Alpha Research Platform"}
    )


@app.get("/api/data/sample")
async def get_data():
    """Get sample market data"""
    data = get_sample_data()
    return {
        "dates": data.index.strftime('%Y-%m-%d').tolist(),
        "open": data['open'].round(2).tolist(),
        "high": data['high'].round(2).tolist(),
        "low": data['low'].round(2).tolist(),
        "close": data['close'].round(2).tolist(),
        "volume": data['volume'].tolist(),
    }


@app.get("/api/data/stats")
async def get_data_stats():
    """Get market data statistics"""
    data = get_sample_data()
    returns = data['close'].pct_change().dropna()
    
    ts_analysis = TimeSeriesAnalysis()
    stats = ts_analysis.analyze(data['close'])
    
    return {
        "period": {
            "start": data.index[0].strftime('%Y-%m-%d'),
            "end": data.index[-1].strftime('%Y-%m-%d'),
            "days": len(data),
        },
        "price": {
            "first": round(data['close'].iloc[0], 2),
            "last": round(data['close'].iloc[-1], 2),
            "min": round(data['close'].min(), 2),
            "max": round(data['close'].max(), 2),
        },
        "returns": {
            "total": round((data['close'].iloc[-1] / data['close'].iloc[0] - 1) * 100, 2),
            "annual": round(returns.mean() * 252 * 100, 2),
            "volatility": round(returns.std() * np.sqrt(252) * 100, 2),
            "sharpe": round(returns.mean() / returns.std() * np.sqrt(252), 2),
        },
        "timeseries": {
            "half_life": round(stats.half_life, 2) if stats.half_life > 0 else "N/A",
            "hurst": round(stats.hurst_exponent, 3),
            "adf_pvalue": round(stats.adf_pvalue, 4),
        }
    }


@app.post("/api/alpha/compute")
async def compute_alpha(request: AlphaRequest):
    """Compute alpha signals"""
    data = get_sample_data()
    
    # Select alpha model
    if request.alpha_type == "momentum":
        alpha = MomentumAlpha(lookback=request.lookback)
    elif request.alpha_type == "mean_reversion":
        alpha = MeanReversionAlpha(lookback=request.lookback)
    elif request.alpha_type == "stat_arb":
        alpha = StatArbAlpha(lookback=request.lookback)
    else:
        raise HTTPException(status_code=400, detail="Unknown alpha type")
    
    # Compute signal
    signal = alpha.compute(data)
    
    # Calculate forward returns for IC analysis
    forward_ret = data['close'].pct_change(5).shift(-5)
    
    # Information coefficient
    valid_idx = ~(signal.isna() | forward_ret.isna())
    if valid_idx.sum() > 0:
        ic = signal[valid_idx].corr(forward_ret[valid_idx], method='spearman')
    else:
        ic = 0
    
    return {
        "dates": signal.dropna().index.strftime('%Y-%m-%d').tolist(),
        "signal": signal.dropna().round(4).tolist(),
        "ic": round(ic, 4),
        "signal_stats": {
            "mean": round(signal.mean(), 4),
            "std": round(signal.std(), 4),
            "min": round(signal.min(), 4),
            "max": round(signal.max(), 4),
        }
    }


@app.post("/api/backtest/run")
async def run_backtest(request: BacktestRequest):
    """Run backtest simulation"""
    data = get_sample_data()
    
    # Select strategy
    if request.strategy == "momentum":
        strategy = MomentumStrategy(
            symbols=["ASSET"],
            lookback=request.lookback,
            threshold=0.01,
        )
    elif request.strategy == "mean_reversion":
        strategy = MeanReversionStrategy(
            symbols=["ASSET"],
            lookback=request.lookback,
            z_entry=2.0,
        )
    else:
        raise HTTPException(status_code=400, detail="Unknown strategy")
    
    # Run backtest
    engine = BacktestEngine(
        initial_capital=request.initial_capital,
        transaction_cost=request.transaction_cost,
    )
    
    result = engine.run(
        strategy=strategy,
        data=data,
        start_date=request.start_date,
        end_date=request.end_date,
    )
    
    # Store results
    backtest_id = f"bt_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    _backtest_results[backtest_id] = {
        "result": result,
        "timestamp": datetime.now().isoformat(),
    }
    
    # Prepare response
    return {
        "backtest_id": backtest_id,
        "equity_curve": {
            "dates": result.equity_curve.index.strftime('%Y-%m-%d').tolist(),
            "values": result.equity_curve.round(2).tolist(),
        },
        "returns": {
            "dates": result.returns.index.strftime('%Y-%m-%d').tolist(),
            "values": (result.returns * 100).round(4).tolist(),
        },
        "metrics": {
            k: round(v, 4) if isinstance(v, float) else v
            for k, v in result.metrics.items()
        },
        "trades_count": len(result.trades),
        "summary": result.summary(),
    }


@app.get("/api/backtest/{backtest_id}")
async def get_backtest(backtest_id: str):
    """Get backtest results by ID"""
    if backtest_id not in _backtest_results:
        raise HTTPException(status_code=404, detail="Backtest not found")
    
    cached = _backtest_results[backtest_id]
    result = cached["result"]
    
    return {
        "backtest_id": backtest_id,
        "timestamp": cached["timestamp"],
        "metrics": result.metrics,
        "config": {
            "initial_capital": result.config.initial_capital,
            "transaction_cost": result.config.transaction_cost,
        }
    }


@app.get("/api/simulation/monte-carlo")
async def monte_carlo_simulation(
    n_simulations: int = 100,
    n_periods: int = 252,
):
    """Run Monte Carlo simulation"""
    simulator = MarketSimulator()
    
    results = []
    for i in range(n_simulations):
        prices = simulator.generate_gbm(
            n_periods=n_periods,
            mu=0.08,
            sigma=0.20,
            seed=i,
        )
        
        final_return = (prices.iloc[-1] / prices.iloc[0] - 1) * 100
        results.append(final_return)
    
    results = np.array(results)
    
    return {
        "n_simulations": n_simulations,
        "results": {
            "mean": round(results.mean(), 2),
            "std": round(results.std(), 2),
            "median": round(np.median(results), 2),
            "percentile_5": round(np.percentile(results, 5), 2),
            "percentile_95": round(np.percentile(results, 95), 2),
        },
        "distribution": results.round(2).tolist(),
    }


@app.get("/api/risk/metrics")
async def get_risk_metrics():
    """Get current risk metrics"""
    data = get_sample_data()
    returns = data['close'].pct_change().dropna()
    
    analytics = PerformanceAnalytics(
        returns=returns,
        equity_curve=data['close'],
    )
    
    metrics = analytics.compute_all_metrics()
    
    return {
        "metrics": {
            k: round(v, 4) if isinstance(v, float) else v
            for k, v in metrics.items()
        },
        "rolling_volatility": {
            "dates": returns.index[-252:].strftime('%Y-%m-%d').tolist(),
            "values": (analytics.rolling_volatility(21).tail(252) * 100).round(2).tolist(),
        },
        "drawdown": {
            "dates": data.index.strftime('%Y-%m-%d').tolist(),
            "values": (analytics.drawdown_series() * 100).round(2).tolist(),
        }
    }


@app.get("/api/features")
async def get_features():
    """Get engineered features"""
    data = get_sample_data()
    
    fe = FeatureEngineering()
    featured_data = fe.add_all_features(data)
    
    # Return last row of features
    last_features = featured_data.iloc[-1].dropna()
    
    return {
        "feature_count": len(fe.feature_names),
        "features": {
            name: round(last_features.get(name, 0), 4)
            for name in fe.feature_names[:20]  # First 20 features
        }
    }


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)

