import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from engine import load_sample_data  # noqa: E402
from strategies import (  # noqa: E402
    bollinger_bands_reversal,
    macd_crossover,
    rsi_mean_reversion,
    sma_crossover,
)

DF = load_sample_data()


def _assert_valid_signals(sig):
    assert len(sig) == len(DF)
    assert set(sig.unique()).issubset({-1, 0, 1})


def test_sma_crossover_signals_valid():
    _assert_valid_signals(sma_crossover(DF, fast=10, slow=30))


def test_rsi_mean_reversion_signals_valid():
    _assert_valid_signals(rsi_mean_reversion(DF, period=14))


def test_macd_crossover_signals_valid():
    _assert_valid_signals(macd_crossover(DF))


def test_bollinger_signals_valid():
    _assert_valid_signals(bollinger_bands_reversal(DF))


def test_sma_generates_some_trades():
    sig = sma_crossover(DF, fast=10, slow=30)
    assert (sig == 1).sum() > 0
    assert (sig == -1).sum() > 0


def test_sample_data_has_ohlcv_columns():
    assert {"open", "high", "low", "close", "volume"}.issubset(DF.columns)
