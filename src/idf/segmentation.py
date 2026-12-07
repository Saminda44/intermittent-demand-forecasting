"""ABC-XYZ-FSN inventory segmentation.

Three independent views of each part, measured on the 12 months before a cut-off:

* ABC (value): parts ranked by demand value (units x unit price). A = the parts making up
  the first 80% of value, B = the next 15%, C = the last 5%.
* XYZ (variability): coefficient of variation of monthly demand, zeros included.
  X < 0.5 (steady), Y 0.5-1.0 (variable), Z > 1.0 (erratic or sporadic).
* FSN (movement): F = demand in at least half the months, S = demand in some months but
  fewer than half, N = no demand at all (non-moving: a candidate for stopping stock).

ABC says where the money is, XYZ how predictable it is, FSN whether it moves at all. The
combination decides how a part should be planned (see ``PLANNING_GUIDE``).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

ABC_CUTS = (0.80, 0.95)
XYZ_CUTS = (0.5, 1.0)
FSN_FAST_SHARE = 0.5
WINDOW = 12

#: How each ABC x XYZ cell is usually planned. Non-moving (N) parts override all of these.
PLANNING_GUIDE = {
    "AX": "High value, steady: tight forecast, low buffer, review often",
    "AY": "High value, variable: forecast plus safety stock, review often",
    "AZ": "High value, erratic: intermittent-demand model, consider order-on-demand",
    "BX": "Medium value, steady: standard forecast and buffer",
    "BY": "Medium value, variable: standard forecast, larger buffer",
    "BZ": "Medium value, erratic: intermittent-demand model, modest buffer",
    "CX": "Low value, steady: simple rule, generous buffer (cheap to hold)",
    "CY": "Low value, variable: simple rule, generous buffer",
    "CZ": "Low value, erratic: min/max rule or order on demand",
}


def abc(values: pd.Series) -> pd.Series:
    """ABC class from a value per part. Ties keep a stable order (by part id)."""
    order = values.sort_values(ascending=False, kind="mergesort")
    total = order.sum()
    if total <= 0:
        return pd.Series("C", index=values.index)
    # Share of value *before* each part: a part is A if it starts inside the first 80%.
    before = (order.cumsum() - order) / total
    cls = np.where(before < ABC_CUTS[0], "A", np.where(before < ABC_CUTS[1], "B", "C"))
    return pd.Series(cls, index=order.index).reindex(values.index)


def xyz(demand: np.ndarray) -> np.ndarray:
    """XYZ class per row of a parts x months array (zeros included)."""
    mean = demand.mean(axis=1)
    std = demand.std(axis=1, ddof=0)
    cv = np.divide(std, mean, out=np.full_like(mean, np.inf), where=mean > 0)
    return np.where(cv < XYZ_CUTS[0], "X", np.where(cv <= XYZ_CUTS[1], "Y", "Z"))


def fsn(demand: np.ndarray) -> np.ndarray:
    share = (demand > 0).mean(axis=1)
    return np.where(share >= FSN_FAST_SHARE, "F", np.where(share > 0, "S", "N"))


def segment(Y: np.ndarray, items: list[str], prices: pd.Series, cutoff: int) -> pd.DataFrame:
    """Segment every part on the ``WINDOW`` months before ``cutoff`` (a column index of Y)."""
    window = Y[:, max(0, cutoff - WINDOW) : cutoff]
    units = window.sum(axis=1)
    price = prices.reindex(items).fillna(0).to_numpy()
    value = pd.Series(units * price, index=items)
    out = pd.DataFrame(
        {
            "item_id": items,
            "units_12m": units,
            "unit_price": price,
            "value_12m": value.to_numpy(),
            "abc": abc(value).to_numpy(),
            "xyz": xyz(window),
            "fsn": fsn(window),
        }
    )
    out["segment"] = out["abc"] + out["xyz"]
    out["plan"] = np.where(
        out["fsn"] == "N",
        "Non-moving: stop stocking, order on demand",
        out["segment"].map(PLANNING_GUIDE),
    )
    return out


def matrix(seg: pd.DataFrame) -> pd.DataFrame:
    """Share of parts and of value in each ABC x XYZ cell."""
    moving = seg[seg["fsn"] != "N"]
    parts = pd.crosstab(moving["abc"], moving["xyz"]).reindex(index=list("ABC"), columns=list("XYZ"))
    value = moving.pivot_table(index="abc", columns="xyz", values="value_12m", aggfunc="sum")
    value = value.reindex(index=list("ABC"), columns=list("XYZ"))
    total = seg["value_12m"].sum()
    out = (
        parts.fillna(0).astype(int).astype(str)
        + " parts / "
        + (100 * value.fillna(0) / (total if total else 1)).round(1).astype(str)
        + "% value"
    )
    return out
