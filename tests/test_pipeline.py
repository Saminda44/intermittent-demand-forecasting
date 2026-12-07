import numpy as np
import pandas as pd

from idf import global_models
from idf.backtest import INCUMBENT, BacktestConfig, apply_selection, origins, run_backtest, select_per_class
from idf.data import PanelConfig, make_panel, to_matrix


def small_panel():
    Y, items, months = to_matrix(make_panel(PanelConfig(n_items=12, n_months=60, level_shift_month=40)))
    moy = np.asarray(list(months.month) + [((months[-1].month + k - 1) % 12) + 1 for k in range(1, 13)])
    return Y, items, moy


def test_panel_is_reproducible_and_non_negative():
    a = make_panel(PanelConfig(n_items=5, n_months=24))
    b = make_panel(PanelConfig(n_items=5, n_months=24))
    pd.testing.assert_frame_equal(a, b)
    assert (a["demand"] >= 0).all()


def test_origins_keep_holdout_sealed():
    sel, hold = origins(84, BacktestConfig())
    assert max(sel) + BacktestConfig().horizon <= 72  # no selection forecast reaches the holdout
    assert hold == [72, 75, 78, 81]


def test_global_models_do_not_use_the_future():
    Y, _, moy = small_panel()
    base = global_models.lightgbm_fit_predict(Y[:, :40], 3, moy)
    changed = Y.copy()
    changed[:, 40:] = 999  # months after the origin must not affect the forecast
    again = global_models.lightgbm_fit_predict(changed[:, :40], 3, moy)
    np.testing.assert_allclose(base, again)
    gru = global_models.gru_fit_predict(Y[:, :40], 3, moy, epochs=2)
    assert gru.shape == (12, 3) and (gru >= 0).all()


def test_selection_keeps_incumbent_unless_margin_is_met():
    scores = pd.DataFrame(
        {
            "demand_class": ["smooth"] * 2 + ["lumpy"] * 2,
            "model": [INCUMBENT, "ses", INCUMBENT, "tsb"],
            "rmsse": [1.00, 0.97, 1.00, 0.80],
        }
    )
    chosen = select_per_class(scores, margin=0.05).set_index("demand_class")["chosen"]
    assert chosen["smooth"] == INCUMBENT  # 3% better is not enough
    assert chosen["lumpy"] == "tsb"


def test_backtest_and_apply_selection_end_to_end():
    Y, items, moy = small_panel()
    cfg = BacktestConfig(first_origin=36, holdout_months=6, use_global=False)
    sel, hold = origins(Y.shape[1], cfg)
    scores = run_backtest(Y, items, moy, cfg, sel[:2])
    assert set(scores.columns) >= {"mase", "rmsse", "demand_class", "model"}
    selection = select_per_class(scores, cfg.margin)
    picked = apply_selection(scores, selection)
    assert len(picked) == len(items) * 2
