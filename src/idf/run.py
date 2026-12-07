"""End-to-end experiment: generate data, backtest, select per class, score the sealed holdout.

python -m idf.run                      # demo data, full run (a few minutes on a laptop CPU)
python -m idf.run --fast               # local models only, for a quick check
python -m idf.run --data D:/gold       # real gold tables exported from Databricks

Demo mode writes the synthetic panel as gold-format order lines and reads them back through
the same loader as real mode, so both runs share one code path. Real-mode output goes to
real_results/, which is git-ignored.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from idf.backtest import (
    INCUMBENT,
    BacktestConfig,
    apply_selection,
    origins,
    run_backtest,
    select_per_class,
    summarise,
)
from idf.classify import classify
from idf.data import PanelConfig, make_panel, to_matrix
from idf.gold import demo_gold_tables, demo_prices, load_panel, write_tables
from idf.segmentation import matrix, segment


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--fast", action="store_true", help="skip the global models")
    parser.add_argument("--items", type=int, default=300)
    parser.add_argument("--data", type=Path, help="folder of real gold tables (Parquet or CSV)")
    args = parser.parse_args()

    bt_cfg = BacktestConfig(use_global=not args.fast)
    if args.data:
        OUT = Path("real_results")
        panel, prices, load_report = load_panel(args.data)
    else:
        OUT = Path("results")
        synthetic = make_panel(PanelConfig(n_items=args.items))
        items0 = sorted(synthetic["item_id"].unique())
        demo_dir = Path("data/demo_gold")
        write_tables(demo_gold_tables(synthetic, demo_prices(items0)), demo_dir)
        panel, prices, load_report = load_panel(demo_dir)
    print("Loaded:", load_report)
    Y, items, months = to_matrix(panel)
    if args.data:
        # Real histories are often shorter than the demo's 84 months: keep a sealed holdout
        # and at least a few selection origins (e.g. 44 months -> holdout 6, origins 23-35).
        n = Y.shape[1]
        holdout = 12 if n >= 72 else 6
        bt_cfg = BacktestConfig(use_global=bt_cfg.use_global, holdout_months=holdout,
                                first_origin=max(18, n - holdout - 15))
    moy = np.asarray(list(months.month) + [((months[-1].month + k - 1) % 12) + 1 for k in range(1, 13)])
    sel_origins, hold_origins = origins(Y.shape[1], bt_cfg)
    OUT.mkdir(exist_ok=True)

    print(
        f"{len(items)} items x {Y.shape[1]} months; selection origins {sel_origins}; holdout {hold_origins}"
    )
    selection_scores = run_backtest(Y, items, moy, bt_cfg, sel_origins)
    selection = select_per_class(selection_scores, bt_cfg.margin)
    print(selection.to_string(index=False))

    # The holdout is opened exactly once, after the per-class choice is fixed.
    holdout_scores = run_backtest(Y, items, moy, bt_cfg, hold_origins)
    holdout_all = pd.concat([holdout_scores, apply_selection(holdout_scores, selection)])
    holdout_summary = summarise(holdout_all)
    selection_summary = summarise(selection_scores)
    by_class = holdout_all.groupby(["demand_class", "model"])["rmsse"].mean().unstack(0).round(3)
    class_counts = pd.Series([classify(Y[i, : hold_origins[0]]) for i in range(len(items))]).value_counts()

    # ABC-XYZ-FSN on the 12 months before the holdout, then accuracy by segment.
    seg = segment(Y, items, prices, hold_origins[0])
    seg.to_csv(OUT / "segmentation.csv", index=False)
    seg_matrix = matrix(seg)
    seg_matrix.to_csv(OUT / "abc_xyz_matrix.csv")
    scored = holdout_all.merge(seg[["item_id", "abc", "xyz", "fsn"]], on="item_id")
    by_abc = (
        scored[scored["model"].isin(["selected_per_class", INCUMBENT, "naive"])]
        .groupby(["abc", "model"])
        .apply(
            lambda d: 100 * d["abs_error"].sum() / max(d["actual_total"].sum(), 1e-9), include_groups=False
        )
        .unstack()
        .round(1)
    )
    by_abc.to_csv(OUT / "holdout_wape_by_abc.csv")
    print("\nABC x XYZ (moving parts):\n" + seg_matrix.to_string())
    print("\nFSN:", seg["fsn"].value_counts().to_dict())
    print("\nHoldout item-level WAPE % by ABC class:\n" + by_abc.to_string())

    if not args.data:
        panel.to_csv(OUT / "synthetic_panel.csv", index=False)
    selection.to_csv(OUT / "selection_per_class.csv", index=False)
    selection_summary.to_csv(OUT / "selection_origins_summary.csv")
    holdout_summary.to_csv(OUT / "holdout_summary.csv")
    by_class.to_csv(OUT / "holdout_rmsse_by_class.csv")

    inc = holdout_summary.loc["moving_average_6"]
    sel = holdout_summary.loc["selected_per_class"]
    summary = {
        "mode": "real" if args.data else "demo",
        "load_report": load_report,
        "segments": {
            "abc": seg["abc"].value_counts().to_dict(),
            "xyz": seg["xyz"].value_counts().to_dict(),
            "fsn": seg["fsn"].value_counts().to_dict(),
        },
        "holdout_wape_pct_by_abc": by_abc.to_dict(orient="index"),
        "items": len(items),
        "months": int(Y.shape[1]),
        "class_counts_at_holdout": class_counts.to_dict(),
        "selection_per_class": selection.to_dict(orient="records"),
        "holdout": holdout_summary.reset_index().to_dict(orient="records"),
        "headline": {
            "selected_rmsse": float(sel["mean_rmsse"]),
            "incumbent_rmsse": float(inc["mean_rmsse"]),
            "rmsse_gain_pct": round(float(100 * (1 - sel["mean_rmsse"] / inc["mean_rmsse"])), 2),
            "selected_bias_pct": float(sel["bias_pct"]),
            "incumbent_bias_pct": float(inc["bias_pct"]),
            "selected_total_wape_pct": float(sel["total_level_wape_pct"]),
            "incumbent_total_wape_pct": float(inc["total_level_wape_pct"]),
        },
    }
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2, default=float))
    print("\nHoldout (sealed until now):")
    print(holdout_summary.to_string())

    write_features(Y, items, months, moy, selection, bt_cfg, OUT, prices)
    from idf.plots import make_plots

    make_plots(Y, items, months, moy, selection_summary, holdout_summary, by_class, OUT, bt_cfg)


def write_features(Y, items, months, moy, selection, cfg, out: Path, prices: pd.Series) -> None:
    """Hand-off tables for downstream projects (portfolio contract):

    * ``feat_forecast.csv``: the next ``cfg.horizon`` months per part, from the model chosen
      for the part's demand class, refitted on all history (the holdout is no longer sealed
      once the evaluation is done),
    * ``feat_abc_xyz_fsn.csv``: segmentation on the latest 12 months.
    """
    from idf.backtest import forecast_all

    fcs = forecast_all(Y, Y.shape[1], moy, cfg)
    chosen = dict(zip(selection["demand_class"], selection["chosen"], strict=True))
    classes = [classify(Y[i]) for i in range(len(items))]
    future = pd.period_range(months[-1] + 1, periods=cfg.horizon, freq="M")
    rows = []
    for i, item in enumerate(items):
        model = chosen.get(classes[i], INCUMBENT)
        for k, month in enumerate(future):
            rows.append({"part": item, "month": str(month), "forecast": round(float(fcs[model][i, k]), 3),
                         "model": model, "demand_class": classes[i]})
    pd.DataFrame(rows).to_csv(out / "feat_forecast.csv", index=False)
    latest = segment(Y, items, prices, Y.shape[1])
    latest.rename(columns={"item_id": "part"})[["part", "abc", "xyz", "fsn", "segment", "plan"]].to_csv(
        out / "feat_abc_xyz_fsn.csv", index=False
    )


if __name__ == "__main__":
    main()
