import numpy as np
import pandas as pd

def abc_xyz_classification(data):
    working = data.copy()
    entity_col = "store_name"

    # Core store totals for display columns.
    totals = (
        working.groupby(entity_col, as_index=False)
        .agg(
            sale_quantity=("sale_quantity", "sum"),
            sale_value=("sale_value", "sum"),
        )
    )
    if "available_quantity" in working.columns:
        latest_available = (
            working.sort_values("date")
            .groupby(entity_col, as_index=False)["available_quantity"]
            .last()
        )
    else:
        latest_available = totals[[entity_col]].copy()
        latest_available["available_quantity"] = 0
    totals = totals.merge(latest_available, on=entity_col, how="left")
    totals["available_quantity"] = totals["available_quantity"].fillna(0)

    # ABC by revenue contribution
    abc = totals[[entity_col, "sale_value"]].sort_values("sale_value", ascending=False)
    revenue_total = abc["sale_value"].sum()
    abc["cum_pct"] = abc["sale_value"].cumsum() / (revenue_total if revenue_total else 1)

    abc["ABC"] = np.where(
        abc["cum_pct"] <= 0.20,
        "A",
        np.where(abc["cum_pct"] <= 0.50, "B", "C"),
    )

    # XYZ by quantity contribution
    xyz = totals[[entity_col, "sale_quantity"]].sort_values("sale_quantity", ascending=False)
    qty_total = xyz["sale_quantity"].sum()
    xyz["cum_pct_qty"] = xyz["sale_quantity"].cumsum() / (qty_total if qty_total else 1)
    xyz["XYZ"] = np.where(
        xyz["cum_pct_qty"] <= 0.20,
        "X",
        np.where(xyz["cum_pct_qty"] <= 0.50, "Y", "Z"),
    )

    result = abc.merge(xyz[[entity_col, "XYZ"]], on=entity_col)
    result = result.merge(
        totals[[entity_col, "sale_quantity", "available_quantity"]],
        on=entity_col,
        how="left",
    )
    result["Category"] = result["ABC"] + result["XYZ"]
    # Keep UI compatibility with existing components.
    result = result.rename(columns={entity_col: "product_name"})

    return result
