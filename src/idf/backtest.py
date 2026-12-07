"""Rolling-origin backtest, model selection per demand class, and a sealed holdout.

Timeline (84 months by default)::

    |---- training history ----|-- selection origins (every 3 months) --|-- sealed holdout --|
                               42                                      72                   84

* At every origin each model forecasts the next ``H`` months from data before the origin only.
* Model selection uses the selection origins only: for each demand class, the model with the
  lowest mean RMSSE wins, *but* it replaces the incumbent (6-month moving average) only if it
  is at least ``margin`` better. A small gain is not worth the churn of switching models.
* The last ``holdout_months`` are opened once, after selection, to score the chosen setup.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd

from idf import global_models
from idf.classify import classify
from idf.metrics import bias_pct, mase, rmsse, wape
from idf.stats_models import LOCAL_MODELS

INCUMBENT = "moving_average_6"
BENCHMARKS = ("naive", "seasonal_naive")  # reported, never selected


@dataclass(frozen=True)
class BacktestConfig:
    horizon: int = 3
    first_origin: int = 42
    holdout_months: int = 12
    step: int = 3
    margin: float = 0.05
    gru_epochs: int = 20
    use_global: bool = True


def origins(n_months: int, cfg: BacktestConfig) -> tuple[list[int], list[int]]:
    holdout_start = n_months - cfg.holdout_months
    selection = list(range(cfg.first_origin, holdout_start - cfg.horizon + 1, cfg.step))
    holdout = list(range(holdout_start, n_months - cfg.horizon + 1, cfg.horizon))
    return selection, holdout


def forecast_all(Y: np.ndarray, origin: int, moy: np.ndarray, cfg: BacktestConfig) -> dict[str, np.ndarray]:
    hist = Y[:, :origin]
    fc = {name: np.stack([f(row, cfg.horizon) for row in hist]) for name, f in LOCAL_MODELS.items()}
    if cfg.use_global:
        fc["lightgbm_global"] = global_models.lightgbm_fit_predict(hist, cfg.horizon, moy)
        fc["gru_global"] = global_models.gru_fit_predict(hist, cfg.horizon, moy, epochs=cfg.gru_epochs)
    return fc


def run_backtest(
    Y: np.ndarray, item_ids: Sequence[str], moy: np.ndarray, cfg: BacktestConfig, origin_list: Sequence[int]
) -> pd.DataFrame:
    """One row per (origin, item, model) with error measures and totals."""
    rows = []
    for o in origin_list:
        actual = Y[:, o : o + cfg.horizon]
        fcs = forecast_all(Y, o, moy, cfg)
        classes = [classify(Y[i, :o]) for i in range(len(item_ids))]
        for name, F in fcs.items():
            for i, item in enumerate(item_ids):
                hist = Y[i, :o]
                rows.append(
                    {
                        "origin": o,
                        "item_id": item,
                        "demand_class": classes[i],
                        "model": name,
                        "mase": mase(actual[i], F[i], hist),
                        "rmsse": rmsse(actual[i], F[i], hist),
                        "actual_total": float(actual[i].sum()),
                        "forecast_total": float(F[i].sum()),
                        "abs_error": float(np.abs(actual[i] - F[i]).sum()),
                    }
                )
    return pd.DataFrame(rows)


def select_per_class(scores: pd.DataFrame, margin: float) -> pd.DataFrame:
    """Best model per class by mean RMSSE, with the incumbent kept unless beaten by ``margin``."""
    pool = scores[~scores["model"].isin(BENCHMARKS)]
    table = pool.groupby(["demand_class", "model"])["rmsse"].mean().unstack()
    out = []
    for cls, row in table.iterrows():
        best = row.idxmin()
        inc = row[INCUMBENT]
        gain = 1 - row[best] / inc
        chosen = best if gain >= margin else INCUMBENT
        out.append(
            {
                "demand_class": cls,
                "best_model": best,
                "best_rmsse": round(row[best], 4),
                "incumbent_rmsse": round(inc, 4),
                "gain_vs_incumbent_pct": round(100 * gain, 2),
                "chosen": chosen,
            }
        )
    return pd.DataFrame(out)


def apply_selection(scores: pd.DataFrame, selection: pd.DataFrame) -> pd.DataFrame:
    """Rows of ``scores`` for the model chosen for each item's class, relabelled 'selected'."""
    chosen = dict(zip(selection["demand_class"], selection["chosen"], strict=True))
    mask = scores.apply(lambda r: chosen.get(r["demand_class"], INCUMBENT) == r["model"], axis=1)
    picked = scores[mask].copy()
    picked["model"] = "selected_per_class"
    return picked


def summarise(scores: pd.DataFrame) -> pd.DataFrame:
    """Per model: mean MASE/RMSSE over items, item-level WAPE, bias and total-level WAPE."""
    g = scores.groupby("model")
    out = pd.DataFrame(
        {
            "mean_mase": g["mase"].mean(),
            "mean_rmsse": g["rmsse"].mean(),
            "wape_pct": 100 * g["abs_error"].sum() / g["actual_total"].sum(),
            "bias_pct": g.apply(lambda d: bias_pct(d["actual_total"].sum(), d["forecast_total"].sum())),
        }
    )
    totals = scores.groupby(["model", "origin"])[["actual_total", "forecast_total"]].sum()
    out["total_level_wape_pct"] = totals.groupby("model").apply(
        lambda d: wape(d["actual_total"].to_numpy(), d["forecast_total"].to_numpy())
    )
    return out.sort_values("mean_rmsse").round(3)
