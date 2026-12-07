"""README figures: demand classes, holdout accuracy by model, accuracy by class."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from idf.backtest import BacktestConfig
from idf.classify import ADI_CUTOFF, CV2_CUTOFF, adi_cv2, classify

CLASS_COLOURS = {"smooth": "#2a6fdb", "erratic": "#e07b39", "intermittent": "#3a9d5d", "lumpy": "#b03a7a"}


def _classes(Y: np.ndarray, cutoff: int, out: Path) -> None:
    pts = [adi_cv2(Y[i, :cutoff]) for i in range(Y.shape[0])]
    cls = [classify(Y[i, :cutoff]) for i in range(Y.shape[0])]
    fig, ax = plt.subplots(figsize=(6, 4.2))
    for name, colour in CLASS_COLOURS.items():
        xs = [p[0] for p, c in zip(pts, cls, strict=True) if c == name]
        ys = [p[1] for p, c in zip(pts, cls, strict=True) if c == name]
        ax.scatter(xs, ys, s=12, color=colour, alpha=0.75, label=f"{name} ({len(xs)})")
    ax.axvline(ADI_CUTOFF, color="#777", lw=1, ls="--")
    ax.axhline(CV2_CUTOFF, color="#777", lw=1, ls="--")
    ax.set_xscale("log")
    ax.set_xlabel("ADI: average months between demands (log scale)")
    ax.set_ylabel("CV² of non-zero demand sizes")
    ax.legend(frameon=False, fontsize=8)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(out / "demand_classes.png", dpi=150)
    plt.close(fig)


def _holdout_bars(holdout: pd.DataFrame, out: Path) -> None:
    df = holdout.sort_values("mean_rmsse")
    colours = [
        "#2a6fdb" if m == "selected_per_class" else "#999999" if m == "moving_average_6" else "#c9d3e3"
        for m in df.index
    ]
    fig, ax = plt.subplots(figsize=(6.5, 0.36 * len(df) + 1))
    ax.barh(df.index, df["mean_rmsse"], color=colours)
    ax.invert_yaxis()
    ax.set_xlabel("mean RMSSE on the sealed 12-month holdout (lower is better)")
    ax.set_xlim(left=df["mean_rmsse"].min() * 0.85)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(out / "holdout_rmsse.png", dpi=150)
    plt.close(fig)


def _by_class(by_class: pd.DataFrame, out: Path) -> None:
    df = by_class.loc[by_class.mean(axis=1).sort_values().index]
    rel = df / df.min(axis=0)
    fig, ax = plt.subplots(figsize=(6.5, 0.36 * len(df) + 1.4))
    im = ax.imshow(rel.to_numpy(), cmap="Blues_r", aspect="auto", vmin=1, vmax=1.6)
    ax.set_xticks(range(len(df.columns)), df.columns, rotation=0)
    ax.set_yticks(range(len(df.index)), df.index)
    for (r, c), v in np.ndenumerate(df.to_numpy()):
        ax.text(
            c,
            r,
            f"{v:.2f}",
            ha="center",
            va="center",
            fontsize=7.5,
            color="white" if rel.iloc[r, c] < 1.15 else "#222",
        )
    fig.colorbar(im, ax=ax, label="RMSSE relative to the best model in the class")
    ax.set_title("Holdout RMSSE by demand class", fontsize=10)
    fig.tight_layout()
    fig.savefig(out / "holdout_rmsse_by_class.png", dpi=150)
    plt.close(fig)


def make_plots(
    Y: np.ndarray,
    items: list[str],
    months: pd.PeriodIndex,
    moy: np.ndarray,
    selection_summary: pd.DataFrame,
    holdout: pd.DataFrame,
    by_class: pd.DataFrame,
    out: Path,
    cfg: BacktestConfig,
) -> None:
    _classes(Y, Y.shape[1] - cfg.holdout_months, out)
    _holdout_bars(holdout, out)
    _by_class(by_class, out)
