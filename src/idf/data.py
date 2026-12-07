"""Synthetic spare-parts demand panel.

Each item gets its own demand *occurrence* probability (how often a month has any demand),
*size* distribution (how big a non-zero month is), seasonality and trend. Mixing these
produces the four Syntetos-Boylan patterns found in real spare-parts data: smooth, erratic,
intermittent and lumpy. A shared seasonal profile and a shared mid-sample level shift give
global models something to learn across items, as happens when a whole category moves.

Nothing here comes from a real business: the generator is seeded and fully reproducible.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class PanelConfig:
    n_items: int = 300
    n_months: int = 84
    start: str = "2020-01"
    seed: int = 42
    shared_season_amplitude: float = 0.25
    level_shift_month: int = 54  # a category-wide step change, e.g. a larger fleet
    level_shift: float = 0.20


def make_panel(cfg: PanelConfig | None = None) -> pd.DataFrame:
    """Long table: item_id, month (Period), demand (int), plus the true generating parameters."""
    cfg = cfg or PanelConfig()
    rng = np.random.default_rng(cfg.seed)
    months = pd.period_range(cfg.start, periods=cfg.n_months, freq="M")
    moy = months.month.to_numpy()
    shared = 1 + cfg.shared_season_amplitude * np.sin(2 * np.pi * (moy - 3) / 12)
    shift = np.where(np.arange(cfg.n_months) >= cfg.level_shift_month, 1 + cfg.level_shift, 1.0)

    rows = []
    for i in range(cfg.n_items):
        p_occ = float(rng.choice([rng.uniform(0.75, 1.0), rng.uniform(0.15, 0.7)], p=[0.4, 0.6]))
        size_mean = float(np.exp(rng.normal(1.6, 1.0)))  # median about 5 units
        size_cv = float(rng.choice([rng.uniform(0.2, 0.6), rng.uniform(0.8, 1.6)]))
        own_amp = float(rng.uniform(0.0, 0.4))
        own_phase = float(rng.uniform(0, 12))
        trend = float(rng.normal(0.0, 0.006))
        own = 1 + own_amp * np.sin(2 * np.pi * (moy - own_phase) / 12)
        level = size_mean * shared * own * shift * np.exp(trend * np.arange(cfg.n_months))

        occurs = rng.random(cfg.n_months) < p_occ
        k = 1 / size_cv**2  # gamma shape from the coefficient of variation
        sizes = rng.gamma(k, level / k)
        demand = np.where(occurs, np.maximum(1, np.round(sizes)), 0).astype(int)
        rows.append(
            pd.DataFrame(
                {
                    "item_id": f"P{i:04d}",
                    "month": months,
                    "demand": demand,
                    "true_p_occurrence": round(p_occ, 3),
                    "true_size_cv": round(size_cv, 3),
                }
            )
        )
    return pd.concat(rows, ignore_index=True)


def to_matrix(panel: pd.DataFrame) -> tuple[np.ndarray, list[str], pd.PeriodIndex]:
    """Items x months array (float), item ids and the month index."""
    wide = panel.pivot(index="item_id", columns="month", values="demand").sort_index()
    return wide.to_numpy(dtype=float), list(wide.index), pd.PeriodIndex(wide.columns)
