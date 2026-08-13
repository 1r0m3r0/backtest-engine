import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from engine import BacktestEngine, BacktestResult, load_sample_data  # noqa: E402
from strategies import sma_crossover  # noqa: E402


def test_validate_data_raises_on_missing_columns():
    bad = pd.DataFrame({"close": [1, 2, 3]})
    with pytest.raises(ValueError):
        BacktestEngine(bad, sma_crossover)


def test_run_returns_result_with_consistent_counts():
    df = load_sample_data()
    engine = BacktestEngine(df, sma_crossover, position_size_pct=1.0)
    result = engine.run(fast=10, slow=30)
    assert isinstance(result, BacktestResult)
    assert result.total_trades == result.winning_trades + result.losing_trades
    assert len(result.equity_curve) == len(df)


def test_costs_make_flat_roundtrip_lose_money():
    # Precio constante: una compra + venta sólo pierde por comisión y slippage.
    idx = pd.date_range("2024-01-01", periods=5, freq="D")
    df = pd.DataFrame(
        {"open": 100.0, "high": 100.0, "low": 100.0, "close": 100.0, "volume": 1000},
        index=idx,
    )
    signals = pd.Series([1, 0, 0, -1, 0], index=idx)
    engine = BacktestEngine(df, sma_crossover, commission=0.001, slippage=0.0005,
                            position_size_pct=1.0)
    result = engine.run(signals=signals)
    assert result.total_trades == 1
    assert result.total_return < 0
    assert result.losing_trades == 1


def test_equity_curve_starts_near_initial_capital():
    df = load_sample_data()
    engine = BacktestEngine(df, sma_crossover, initial_capital=10_000, position_size_pct=1.0)
    result = engine.run(fast=10, slow=30)
    assert abs(result.equity_curve.iloc[0] - 10_000) < 10_000
