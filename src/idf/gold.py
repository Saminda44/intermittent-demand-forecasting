"""Read the gold tables of spare-parts-ml-data-pipeline, and make demo tables of the same shape.

Real mode reads one file per table from a folder (Parquet or CSV, exported from Databricks):

* ``gld_mc_spareparts_orders`` (and ``gld_obm_spareparts_orders`` if present): dealer order
  lines. Orders are the demand series, not billed sales, because billed sales stop when the
  warehouse is out of stock and so understate demand.
* ``gld_stock_position`` (optional): each part's supersession chain. History of an old part
  number is added to its latest number, so a part that was renumbered keeps its history.

Demo mode turns the synthetic panel into order lines with the same columns (several lines
per month, dealers, a few returned lines that are not demand). The same loader then reads
them, so demo and real runs exercise the same code.

Only the columns listed in ``REQUIRED`` are used; see contracts/gold_tables.yaml in
https://github.com/Saminda44/spare-parts-ai.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

REQUIRED = {
    "gld_mc_spareparts_orders": {
        "Sales_Document": "string",
        "Material": "string",
        "Order_Quantity_Item": "float",
        "Net_Price": "float",
        "Sales_Type": "string",
        "Sold-to_Party": "string",
        "Document_Date": "date",
    },
}
DEMAND_TYPES = {"Sale", "Credit", "Cash"}  # "Returned" lines are not demand


class ContractError(ValueError):
    """Raised when an input table does not match the gold-table contract."""


def _read(folder: Path, table: str) -> pd.DataFrame | None:
    for ext, reader in ((".parquet", pd.read_parquet), (".csv", pd.read_csv)):
        path = folder / f"{table}{ext}"
        if path.exists():
            return reader(path)
    return None


def check_contract(df: pd.DataFrame, table: str) -> pd.DataFrame:
    """Fail loudly on missing columns or unusable types; coerce types where safe."""
    spec = REQUIRED[table]
    missing = [c for c in spec if c not in df.columns]
    if missing:
        raise ContractError(f"{table}: missing columns {missing}")
    df = df.copy()
    for col, kind in spec.items():
        if kind == "float":
            df[col] = pd.to_numeric(df[col].astype(str).str.replace(",", "", regex=False), errors="coerce")
        elif kind == "date":
            df[col] = pd.to_datetime(df[col], errors="coerce")
        else:
            df[col] = df[col].astype("string").str.strip()
    bad_dates = df["Document_Date"].isna().mean()
    if bad_dates > 0.01:
        raise ContractError(f"{table}: {bad_dates:.1%} of Document_Date values are unreadable")
    if (df["Order_Quantity_Item"] < 0).any():
        raise ContractError(f"{table}: negative Order_Quantity_Item")
    return df


def latest_number_map(stock_position: pd.DataFrame | None) -> dict[str, str]:
    """Map every part number in a chain to its latest number (``Latest_SS``)."""
    if stock_position is None or "Latest_SS" not in stock_position:
        return {}
    chain_cols = [c for c in stock_position.columns if c.endswith("_Supersede")] + ["Material"]
    mapping: dict[str, str] = {}
    for _, row in stock_position.iterrows():
        latest = row.get("Latest_SS")
        if pd.isna(latest) or not str(latest).strip():
            continue
        for col in chain_cols:
            old = row.get(col)
            if pd.notna(old) and str(old).strip():
                mapping[str(old).strip()] = str(latest).strip()
    return mapping


def load_panel(folder: Path) -> tuple[pd.DataFrame, pd.Series, dict]:
    """Monthly demand panel (item_id, month, demand), unit prices and a load report."""
    frames = []
    for table in ("gld_mc_spareparts_orders", "gld_obm_spareparts_orders"):
        raw = _read(folder, table)
        if raw is not None:
            frames.append(check_contract(raw, "gld_mc_spareparts_orders"))
    if not frames:
        raise ContractError(f"no gld_mc_spareparts_orders file in {folder}")
    orders = pd.concat(frames, ignore_index=True)

    n_lines = len(orders)
    demand = orders[orders["Sales_Type"].isin(DEMAND_TYPES)].copy()
    remap = latest_number_map(_read(folder, "gld_stock_position"))
    demand["item_id"] = demand["Material"].map(lambda m: remap.get(m, m))
    demand["month"] = demand["Document_Date"].dt.to_period("M")

    months = pd.period_range(demand["month"].min(), demand["month"].max(), freq="M", name="month")
    panel = (
        demand.groupby(["item_id", "month"])["Order_Quantity_Item"]
        .sum()
        .unstack(fill_value=0.0)
        .reindex(columns=months, fill_value=0.0)
        .stack()
        .rename("demand")
        .reset_index()
    )
    panel["demand"] = panel["demand"].round().astype(int)
    prices = demand.groupby("item_id")["Net_Price"].median()
    report = {
        "order_lines": n_lines,
        "demand_lines": len(demand),
        "returned_lines_excluded": int(n_lines - len(demand)),
        "part_numbers_renumbered": int(demand["Material"].ne(demand["item_id"]).sum()),
        "parts": int(panel["item_id"].nunique()),
        "months": len(months),
        "first_month": str(months[0]),
        "last_month": str(months[-1]),
    }
    return panel, prices, report


def demo_prices(items: list[str], seed: int = 7) -> pd.Series:
    """Unit prices with the long tail of a real parts list (median about 1,500)."""
    rng = np.random.default_rng(seed)
    return pd.Series(np.round(np.exp(rng.normal(7.3, 1.1, len(items))), 2), index=items)


def demo_gold_tables(panel: pd.DataFrame, prices: pd.Series, seed: int = 11) -> dict[str, pd.DataFrame]:
    """Order lines in the gold format whose monthly demand adds up exactly to ``panel``."""
    rng = np.random.default_rng(seed)
    dealers = [f"D{n:04d}" for n in range(1, 61)]
    lines = []
    doc = 1_000_000
    for row in panel[panel["demand"] > 0].itertuples(index=False):
        qty = int(row.demand)
        n_lines = int(min(qty, rng.integers(1, 4)))
        cuts = np.sort(rng.choice(np.arange(1, qty), n_lines - 1, replace=False)) if n_lines > 1 else []
        parts = np.diff(np.r_[0, cuts, qty])
        start = row.month.start_time
        for q in parts:
            doc += 1
            lines.append(
                {
                    "Sales_Document": str(doc),
                    "Material": row.item_id,
                    "Material_Description": "PART",
                    "Material_Type": "MC Spareparts",
                    "Order_Quantity_Item": float(q),
                    "Net_Price": float(prices[row.item_id]),
                    "Sales_Type": str(rng.choice(["Sale", "Credit", "Cash"], p=[0.6, 0.3, 0.1])),
                    "Sold-to_Party": str(rng.choice(dealers)),
                    "Type": "MC",
                    "Document_Date": start + pd.Timedelta(days=int(rng.integers(0, 28))),
                }
            )
            if rng.random() < 0.02:  # a returned line: must not count as demand
                doc += 1
                lines.append({**lines[-1], "Sales_Document": str(doc), "Sales_Type": "Returned"})
    orders = pd.DataFrame(lines)
    stock_position = pd.DataFrame(
        {"Material": prices.index, "Latest_SS": prices.index, "Material_description": "PART"}
    )
    return {"gld_mc_spareparts_orders": orders, "gld_stock_position": stock_position}


def write_tables(tables: dict[str, pd.DataFrame], folder: Path) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    for name, df in tables.items():
        df.to_parquet(folder / f"{name}.parquet", index=False)
