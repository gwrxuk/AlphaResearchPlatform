# 🔬 Alpha Research Platform

A comprehensive quantitative research and systematic trading platform for developing alpha models, statistical arbitrage signals, and systematic trading strategies.

## 🎯 Features

### Research & Innovation
- **Alpha Models**: Momentum, mean-reversion, factor-based, and ML-driven alpha signals
- **Statistical Arbitrage**: Pairs trading, cointegration analysis, spread modeling
- **Time-Series Analysis**: ARIMA, GARCH, Kalman filtering, regime detection
- **Machine Learning**: XGBoost, LightGBM, ensemble methods for signal generation

### Backtesting & Simulation
- **Event-Driven Backtester**: Realistic simulation with transaction costs and slippage
- **Performance Analytics**: Sharpe, Sortino, Calmar ratios, drawdown analysis
- **Walk-Forward Optimization**: Rolling window parameter optimization
- **Monte Carlo Simulation**: Strategy robustness testing

### Risk Management
- **Position Sizing**: Kelly criterion, risk parity, volatility targeting
- **VaR/CVaR**: Value at Risk and Expected Shortfall calculations
- **Correlation Analysis**: Portfolio correlation and diversification metrics
- **Drawdown Controls**: Maximum drawdown limits and circuit breakers

### Data Pipeline
- **Market Data Handling**: OHLCV processing, corporate actions, splits
- **Feature Engineering**: Technical indicators, cross-sectional features
- **Data Quality**: Missing data imputation, outlier detection

## 🚀 Quick Start

### Option 1: Docker (Recommended)

```bash
# Build and run with Docker
make build
make run

# Or use docker-compose directly
docker-compose up -d alpha-platform
```

Then open your browser to `http://localhost:8000`

### Option 2: Local Installation

```bash
# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Start the web dashboard
python -m uvicorn app.main:app --reload --port 8000
```

Then open your browser to `http://localhost:8000`

## 🐳 Docker Commands

| Command | Description |
|---------|-------------|
| `make build` | Build Docker image |
| `make run` | Start the platform |
| `make stop` | Stop all containers |
| `make dev` | Development mode with hot reload |
| `make jupyter` | Start Jupyter notebook server |
| `make test` | Run unit tests |
| `make logs` | View container logs |
| `make shell` | Open shell in container |
| `make prod` | Production stack with Redis |
| `make clean` | Remove containers and images |

### Running Backtests

```python
from alpha.engine import BacktestEngine
from alpha.strategies import MomentumStrategy

# Initialize engine
engine = BacktestEngine(initial_capital=1_000_000)

# Run backtest
strategy = MomentumStrategy(lookback=20, threshold=0.02)
results = engine.run(strategy, start_date='2020-01-01', end_date='2024-01-01')

# Analyze results
results.summary()
results.plot_equity_curve()
```

## 📁 Project Structure

```
alpha/
├── app/                    # Web application
│   ├── main.py            # FastAPI application
│   ├── static/            # CSS, JS assets
│   └── templates/         # Jinja2 templates
├── alpha/                  # Core library
│   ├── models/            # Alpha models
│   ├── signals/           # Signal generators
│   ├── strategies/        # Trading strategies
│   ├── risk/              # Risk management
│   ├── data/              # Data handling
│   └── engine/            # Backtesting engine
├── tests/                  # Unit tests
├── notebooks/             # Research notebooks
└── data/                  # Sample data
```

## 📊 Alpha Models

### Momentum Alpha
Captures trending behavior using price momentum signals with adaptive lookback periods.

### Mean Reversion Alpha
Identifies overbought/oversold conditions using statistical Z-scores and Bollinger Bands.

### Statistical Arbitrage
Pairs trading based on cointegration, spread modeling, and half-life estimation.

### Factor Alpha
Multi-factor models combining value, momentum, quality, and volatility factors.

### ML Alpha
Ensemble machine learning models for return prediction and signal generation.

## 🛡️ Risk Management

- **Position Limits**: Maximum position sizes per asset and portfolio
- **Volatility Targeting**: Dynamic position sizing based on realized volatility
- **Correlation Constraints**: Diversification requirements
- **Drawdown Limits**: Automatic deleveraging during drawdowns

## 📈 Performance Metrics

| Metric | Description |
|--------|-------------|
| Sharpe Ratio | Risk-adjusted return (excess return / volatility) |
| Sortino Ratio | Downside risk-adjusted return |
| Calmar Ratio | Return / Maximum Drawdown |
| Max Drawdown | Largest peak-to-trough decline |
| Win Rate | Percentage of profitable trades |
| Profit Factor | Gross profit / Gross loss |

## 🔧 Configuration

Configure the platform via `config.yaml` or environment variables:

```yaml
backtest:
  initial_capital: 1000000
  transaction_cost: 0.001
  slippage: 0.0005
  
risk:
  max_position_size: 0.1
  max_drawdown: 0.2
  target_volatility: 0.15
```

## 📝 License

MIT License - see LICENSE file for details.

## 🤝 Contributing

Contributions welcome! Please read our contributing guidelines before submitting PRs.

