# Intermittent demand forecasting

[![CI](https://github.com/Saminda44/intermittent-demand-forecasting/actions/workflows/ci.yml/badge.svg)](https://github.com/Saminda44/intermittent-demand-forecasting/actions/workflows/ci.yml) ![Python 3.12](https://img.shields.io/badge/python-3.12-blue) [![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE) [![Part of Spare Parts AI](https://img.shields.io/badge/portfolio-Spare%20Parts%20AI-17314f)](https://github.com/Saminda44/spare-parts-ai)

Forecasting spare-parts demand, where most items sell in only some months and the size of each sale varies widely. The project compares **classical intermittent-demand methods** (Croston, SBA, TSB), **smoothing baselines** and two **global models** (LightGBM and a GRU in PyTorch). All of them are scored in a **rolling-origin backtest**. Each demand class then gets its own model, chosen on the backtest and confirmed once on a **sealed 12-month holdout**.

Part of the [Spare Parts AI portfolio](https://github.com/Saminda44/spare-parts-ai): it reads the gold tables of [spare-parts-ml-data-pipeline](https://github.com/Saminda44/spare-parts-ml-data-pipeline), and its forecasts feed the inventory projects.

**Two modes, one code path.**
- **Demo (default):** a seeded script (`src/idf/data.py`) generates the demand panel and writes it as gold-format order lines (`gld_mc_spareparts_orders`), complete with dealers and returned lines. The run then reads those lines back through the same loader real data uses, so every number below can be reproduced with one command.
- **Real:** `--data <folder>` reads gold tables exported from Databricks. The input is checked against the contract first; returned lines are dropped (they are not demand), and an old part number's history is added to its latest number using `gld_stock_position`.

## Results (sealed holdout, 300 items, 4 origins × 3-month horizon)

| Model | Mean MASE | Mean RMSSE | Item WAPE % | Bias % | Total-level WAPE % |
|---|---:|---:|---:|---:|---:|
| **Selected per class** | **0.996** | **0.721** | **90.9** | **−2.4** | **17.2** |
| SBA | 1.001 | 0.724 | 91.3 | −5.3 | 20.8 |
| Croston | 1.014 | 0.729 | 92.7 | −0.3 | 20.8 |
| TSB | 1.017 | 0.731 | 93.0 | −0.8 | 20.8 |
| SES | 1.065 | 0.761 | 98.9 | +5.1 | 23.0 |
| Damped Holt | 1.090 | 0.781 | 101.8 | +6.9 | 25.2 |
| 6-month moving average (incumbent) | 1.100 | 0.794 | 101.8 | +5.3 | 27.3 |
| GRU, global (PyTorch) | 1.172 | 0.801 | 108.7 | +30.9 | 30.9 |
| LightGBM, global | 1.231 | 0.860 | 106.8 | +24.0 | 24.0 |
| Naive | 1.270 | 0.943 | 119.6 | +5.7 | 19.7 |
| Seasonal naive | 1.198 | 0.964 | 115.0 | +7.5 | 8.2 |

**Headline:** per-class selection cut RMSSE by **9.2%** against the incumbent moving average. It also cut total-level error from **27.3% to 17.2%** and moved bias from +5.3% to −2.4%.

![Holdout RMSSE by demand class](results/holdout_rmsse_by_class.png)

What the backtest chose (`results/selection_per_class.csv`):

| Class (Syntetos–Boylan) | Items | Chosen | RMSSE gain vs incumbent (selection origins) |
|---|---:|---|---:|
| Smooth | 53 | LightGBM, global | 13.5% |
| Erratic | 59 | SBA | 7.9% |
| Intermittent | 101 | SBA | 6.2% |
| Lumpy | 87 | SBA | 9.7% |

### ABC–XYZ–FSN segmentation

Each part is segmented on the 12 months before the holdout:
- **ABC:** by demand value. A = the parts making up the first 80% of value, B = the next 15%, C = the last 5%.
- **XYZ:** by variability of monthly demand. X = coefficient of variation under 0.5, Y = 0.5–1.0, Z = over 1.0.
- **FSN:** by movement. Fast = demand in at least half the months, slow = in fewer, non-moving = none.

ABC × XYZ for the 299 moving parts:

| | X (steady) | Y (variable) | Z (erratic) |
|---|---|---|---|
| **A** | 9 parts, 16.2% of value | 15 parts, 12.7% | **29 parts, 51.4%** |
| **B** | 11 parts, 2.0% | 20 parts, 2.8% | 57 parts, 10.1% |
| **C** | 9 parts, 0.3% | 36 parts, 1.2% | 113 parts, 3.5% |

Half the value sits in **AZ**: expensive parts with erratic demand, the hardest cell to plan and the one that matters most. Every cell gets a planning rule in `segmentation.PLANNING_GUIDE`; the single non-moving part is flagged "stop stocking, order on demand".

Accuracy where the money is (holdout, item-level WAPE %):

| ABC class | Selected per class | 6-month average (incumbent) | Naive |
|---|---:|---:|---:|
| A | **84.9** | 93.9 | 121.0 |
| B | **94.5** | 109.5 | 111.1 |
| C | **101.0** | 111.5 | 127.0 |

Per-class selection improves every ABC class. The gain in A parts (9.6% less error) carries the most value.

### What the results say

- **SBA's bias correction pays off.** SBA beat plain Croston in every class, consistent with Syntetos & Boylan (2005).
- **Global models are not automatically better.** LightGBM won only on smooth items. On lumpy items it was the worst non-naive model (RMSSE 0.95). Both global models over-forecast the holdout by 24–31%. They learn from scaled windows, and a burst in a mostly-zero window inflates the scaled target. The selection rule caught this: it used LightGBM only where it had earned it.
- **The best item-level model is not the best total.** Seasonal naive has the worst item-level RMSSE but the best total-level WAPE (8.2%). At the aggregate, seasonality dominates. The natural next step is hierarchical reconciliation, forecasting at both levels and making them agree.
- **The promotion rule stops needless switching.** A challenger replaces the incumbent only if it is at least 5% better. A model that is only 2% better is noise, not a reason to change what planners see.

## Hand-off tables

Every run also writes two tables for the downstream projects:
- `results/feat_forecast.csv`: the next 3 months per part, from the model chosen for the
  part's demand class, refitted on all history once evaluation is done;
- `results/feat_abc_xyz_fsn.csv`: the segmentation on the latest 12 months.

[inventory-simulation-optimisation](https://github.com/Saminda44/inventory-simulation-optimisation)
plans with the forecast (`--forecast feat_forecast.csv`).

## Method

```
months 0 ─────────────── 42 ───── selection origins (every 3 months) ───── 72 ── sealed holdout ── 84
                          │  each model forecasts 3 months from data before the origin only  │
                          └── choose one model per demand class (RMSSE, 5% margin) ──────────┘
                                                                     holdout opened once ──►
```

1. **Data** (`data.py`). 300 items × 84 months. Each item has its own probability of demand in a month, a gamma-distributed size with its own variability, seasonality and trend. A shared seasonal profile and a category-wide level shift at month 54 give global models something to learn across items.
2. **Classification** (`classify.py`). ADI/CV² quadrants with the standard cut-offs (1.32, 0.49) split items into smooth, erratic, intermittent and lumpy.
3. **Local models** (`stats_models.py`). Written directly in numpy: naive, seasonal naive, moving average, SES, damped Holt, Croston, SBA and TSB. TSB smooths the *probability* of demand, so its forecast decays when an item stops selling. Croston's never does, and there is a test for this.
4. **Global models** (`global_models.py`).
   - *LightGBM:* direct multi-horizon, one model per horizon, using 12 lags, rolling means, share of non-zero months, months since last demand, ADI/CV² and calendar features.
   - *GRU (PyTorch):* reads the last 24 scaled months plus the calendar and outputs all three horizons.
   - Both are retrained at every origin on data before it. A test checks that changing future months leaves the forecast unchanged.
5. **Metrics** (`metrics.py`). MASE and RMSSE (scaled by in-sample naive error, as in the M5 competition), plus WAPE and bias at item and total level. MAPE is not used: it is undefined on zero months.
6. **Gold tables** (`gold.py`). Reads `gld_mc_spareparts_orders` (and the OBM table, if present) and checks the required columns and types. It:
   - parses SAP-style numbers such as "1,000";
   - drops returned lines;
   - rolls superseded part numbers up to their latest number;
   - builds the monthly panel.

   A test checks that demo order lines round-trip to exactly the panel that generated them.
7. **Segmentation** (`segmentation.py`). ABC, XYZ and FSN on the 12 months before the holdout, the ABC × XYZ matrix, a planning rule per cell, and holdout accuracy by ABC class.

## Run it

```bash
pip install -e ".[dev]"
python -m idf.run                   # demo data, full experiment, a few minutes on a laptop CPU, writes results/
python -m idf.run --fast            # local models only, a few seconds
python -m idf.run --data D:/gold    # real gold tables (Parquet or CSV), writes real_results/
pytest                              # 20 tests
```

## Layout

```
src/idf/   data.py  gold.py  classify.py  segmentation.py  stats_models.py  global_models.py
           metrics.py  backtest.py  run.py  plots.py
tests/     model correctness (Croston/SBA/TSB, metrics), leakage, selection rule, end-to-end backtest
results/   holdout and selection tables, summary.json, figures, the synthetic panel
```

## Limitations and next steps

- Synthetic data is cleaner than real demand. It has no supersessions, no stock-outs that censor demand, and no promotions.
- Point forecasts only. Stock decisions need quantiles, which would mean pinball loss and a quantile objective for LightGBM.
- No hierarchical reconciliation yet (see the total-level finding above).
- Model choice is made per class. Per-item choice with shrinkage towards the class choice is a possible extension.

## References

Croston (1972); Syntetos & Boylan (2005), *IJF* 21(2); Syntetos, Boylan & Croston (2005), *JORS* 56(5); Teunter, Syntetos & Babai (2011), *EJOR* 214(3); Hyndman & Koehler (2006), *IJF* 22(4); Makridakis et al. (2022), the M5 competition, *IJF* 38(4).
