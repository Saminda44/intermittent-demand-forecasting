"""Local (per-item) forecasting methods, implemented directly in numpy.

Each method maps ``(history, horizon) -> forecast`` and is fitted on one item at a time.

* naive / seasonal naive / moving average / SES / damped Holt: standard references
* Croston (1972): smooth non-zero sizes and inter-demand intervals separately
* SBA (Syntetos & Boylan 2005): Croston times (1 - alpha/2) to remove its positive bias
* TSB (Teunter, Syntetos & Babai 2011): smooth the *probability* of demand each period,
  so the forecast decays when an item stops selling (Croston never does)
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

Forecaster = Callable[[np.ndarray, int], np.ndarray]


def naive(y: np.ndarray, h: int) -> np.ndarray:
    return np.full(h, y[-1])


def seasonal_naive(y: np.ndarray, h: int, season: int = 12) -> np.ndarray:
    if len(y) < season:
        return naive(y, h)
    return np.array([y[-season + (k % season)] for k in range(h)])


def moving_average(window: int = 6) -> Forecaster:
    def f(y: np.ndarray, h: int) -> np.ndarray:
        return np.full(h, y[-window:].mean())

    return f


def ses(alpha: float = 0.2) -> Forecaster:
    def f(y: np.ndarray, h: int) -> np.ndarray:
        level = y[0]
        for v in y[1:]:
            level = alpha * v + (1 - alpha) * level
        return np.full(h, level)

    return f


def damped_holt(alpha: float = 0.2, beta: float = 0.1, phi: float = 0.9) -> Forecaster:
    def f(y: np.ndarray, h: int) -> np.ndarray:
        level, trend = y[0], 0.0
        for v in y[1:]:
            prev = level
            level = alpha * v + (1 - alpha) * (level + phi * trend)
            trend = beta * (level - prev) + (1 - beta) * phi * trend
        damp = np.cumsum(phi ** np.arange(1, h + 1))
        return np.maximum(level + damp * trend, 0.0)

    return f


def _croston_rate(y: np.ndarray, alpha: float) -> float:
    nz = np.flatnonzero(y > 0)
    if len(nz) == 0:
        return 0.0
    size, interval = y[nz[0]], float(nz[0] + 1)
    last = nz[0]
    for t in nz[1:]:
        size = alpha * y[t] + (1 - alpha) * size
        interval = alpha * (t - last) + (1 - alpha) * interval
        last = t
    return float(size / interval)


def croston(alpha: float = 0.1) -> Forecaster:
    return lambda y, h: np.full(h, _croston_rate(y, alpha))


def sba(alpha: float = 0.1) -> Forecaster:
    return lambda y, h: np.full(h, (1 - alpha / 2) * _croston_rate(y, alpha))


def tsb(alpha: float = 0.1, beta: float = 0.1) -> Forecaster:
    def f(y: np.ndarray, h: int) -> np.ndarray:
        nz = y[y > 0]
        if len(nz) == 0:
            return np.zeros(h)
        prob, size = float(np.mean(y > 0)), float(nz[0])
        for v in y:
            if v > 0:
                prob = prob + beta * (1 - prob)
                size = size + alpha * (v - size)
            else:
                prob = prob * (1 - beta)
        return np.full(h, prob * size)

    return f


LOCAL_MODELS: dict[str, Forecaster] = {
    "naive": naive,
    "seasonal_naive": seasonal_naive,
    "moving_average_6": moving_average(6),
    "ses": ses(0.2),
    "damped_holt": damped_holt(),
    "croston": croston(0.1),
    "sba": sba(0.1),
    "tsb": tsb(0.1, 0.1),
}
