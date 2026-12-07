"""Scale-free error measures suited to intermittent demand.

MASE and RMSSE divide by the in-sample error of the one-step naive forecast, so items of
very different volume can be averaged (Hyndman & Koehler 2006; M5 competition). Plain MAPE
is undefined on zero-demand months and is deliberately not used.
"""

from __future__ import annotations

import numpy as np


def naive_scale(history: np.ndarray, squared: bool = False) -> float:
    d = np.diff(history)
    if len(d) == 0:
        return 1.0
    s = float(np.mean(d**2)) if squared else float(np.mean(np.abs(d)))
    return s if s > 0 else 1.0


def mase(actual: np.ndarray, forecast: np.ndarray, history: np.ndarray) -> float:
    return float(np.mean(np.abs(actual - forecast)) / naive_scale(history))


def rmsse(actual: np.ndarray, forecast: np.ndarray, history: np.ndarray) -> float:
    return float(np.sqrt(np.mean((actual - forecast) ** 2) / naive_scale(history, squared=True)))


def bias_pct(actual_total: float, forecast_total: float) -> float:
    """Total forecast minus total actual, as % of actual (negative = under-forecast)."""
    return float(100 * (forecast_total - actual_total) / actual_total) if actual_total else float("nan")


def wape(actual: np.ndarray, forecast: np.ndarray) -> float:
    total = float(np.sum(np.abs(actual)))
    return float(100 * np.sum(np.abs(actual - forecast)) / total) if total else float("nan")
