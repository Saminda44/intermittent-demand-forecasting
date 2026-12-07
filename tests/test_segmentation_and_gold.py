import numpy as np
import pandas as pd
import pytest

from idf.data import PanelConfig, make_panel
from idf.gold import ContractError, demo_gold_tables, demo_prices, load_panel, write_tables
from idf.segmentation import abc, fsn, segment, xyz


def test_abc_splits_by_cumulative_value():
    values = pd.Series([700, 100, 80, 50, 40, 20, 10], index=list("abcdefg"))
    cls = abc(values)
    assert cls["a"] == "A"  # value before it: 0%
    assert cls["b"] == "A"  # value before it: 70%, still under 80%
    assert cls["c"] == "B"  # value before it: 80%
    assert cls["g"] == "C"  # value before it: 99%


def test_abc_boundary_rule():
    # A part is A if the value *before* it is under 80%.
    values = pd.Series([50, 30, 15, 5], index=list("wxyz"))
    assert abc(values).tolist() == ["A", "A", "B", "C"]


def test_xyz_and_fsn():
    demand = np.array(
        [
            [10, 10, 10, 10, 10, 10],  # steady
            [0, 20, 0, 20, 0, 20],  # cv = 1
            [0, 0, 0, 0, 0, 60],  # sporadic
            [0, 0, 0, 0, 0, 0],  # non-moving
        ],
        dtype=float,
    )
    assert xyz(demand).tolist() == ["X", "Y", "Z", "Z"]
    assert fsn(demand).tolist() == ["F", "F", "S", "N"]


def test_segment_uses_only_months_before_cutoff():
    Y = np.zeros((2, 24))
    Y[0, :12] = 5  # sells only in the first year
    Y[1, 12:] = 5  # sells only in the second year
    prices = pd.Series({"p0": 10.0, "p1": 10.0})
    seg = segment(Y, ["p0", "p1"], prices, cutoff=12).set_index("item_id")
    assert seg.loc["p0", "fsn"] == "F"
    assert seg.loc["p1", "fsn"] == "N"
    assert seg.loc["p1", "plan"].startswith("Non-moving")


def _demo_folder(tmp_path, n_items=20):
    panel = make_panel(PanelConfig(n_items=n_items, n_months=36))
    items = sorted(panel["item_id"].unique())
    tables = demo_gold_tables(panel, demo_prices(items))
    write_tables(tables, tmp_path)
    return panel, tables


def test_demo_gold_round_trip_is_exact_and_excludes_returns(tmp_path):
    panel, tables = _demo_folder(tmp_path)
    loaded, prices, report = load_panel(tmp_path)
    a = panel.set_index(["item_id", "month"])["demand"]
    b = loaded.set_index(["item_id", "month"])["demand"].reindex(a.index, fill_value=0)
    assert (a == b).all()
    returned = (tables["gld_mc_spareparts_orders"]["Sales_Type"] == "Returned").sum()
    assert report["returned_lines_excluded"] == returned > 0
    assert prices.notna().all()


def test_superseded_history_rolls_up_to_latest_number(tmp_path):
    orders = pd.DataFrame(
        {
            "Sales_Document": ["1", "2", "3"],
            "Material": ["OLD-1", "OLD-2", "NEW-9"],
            "Order_Quantity_Item": ["2", "1,000", "3"],  # SAP-style thousands separator
            "Net_Price": [10, 10, 10],
            "Sales_Type": ["Sale", "Credit", "Sale"],
            "Sold-to_Party": ["D1", "D1", "D2"],
            "Document_Date": ["2026-01-05", "2026-02-03", "2026-03-09"],
        }
    )
    stock = pd.DataFrame(
        {
            "Material": ["NEW-9"],
            "Latest_SS": ["NEW-9"],
            "1st_Supersede": ["OLD-1"],
            "2nd_Supersede": ["OLD-2"],
        }
    )
    orders.to_csv(tmp_path / "gld_mc_spareparts_orders.csv", index=False)
    stock.to_csv(tmp_path / "gld_stock_position.csv", index=False)
    panel, _, report = load_panel(tmp_path)
    assert panel["item_id"].unique().tolist() == ["NEW-9"]
    assert panel["demand"].tolist() == [2, 1000, 3]
    assert report["part_numbers_renumbered"] == 2


def test_contract_violations_fail_loudly(tmp_path):
    pd.DataFrame({"Material": ["A"]}).to_csv(tmp_path / "gld_mc_spareparts_orders.csv", index=False)
    with pytest.raises(ContractError, match="missing columns"):
        load_panel(tmp_path)
    with pytest.raises(ContractError, match="no gld_mc_spareparts_orders"):
        load_panel(tmp_path / "empty")
