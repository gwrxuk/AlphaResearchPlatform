"""
Alpha Research Platform
========================

A comprehensive quantitative research and systematic trading platform.
"""

__version__ = "1.0.0"
__author__ = "Alpha Research Team"

from alpha.models import (
    MomentumAlpha,
    MeanReversionAlpha,
    FactorAlpha,
    MLAlpha,
)
from alpha.strategies import (
    MomentumStrategy,
    MeanReversionStrategy,
    StatArbStrategy,
    MultiFactorStrategy,
)
from alpha.engine import BacktestEngine
from alpha.risk import RiskManager

__all__ = [
    "MomentumAlpha",
    "MeanReversionAlpha", 
    "FactorAlpha",
    "MLAlpha",
    "MomentumStrategy",
    "MeanReversionStrategy",
    "StatArbStrategy",
    "MultiFactorStrategy",
    "BacktestEngine",
    "RiskManager",
]

