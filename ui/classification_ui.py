import streamlit as st
import matplotlib.pyplot as plt
import pandas as pd


def _show_scrollable_table(df: pd.DataFrame, hide_index: bool = False, max_rows: int = 10) -> None:
    visible_rows = min(max_rows, len(df))
    table_height = 38 + (visible_rows * 35)
    st.dataframe(df, use_container_width=True, hide_index=hide_index, height=table_height)


def _format_indian_number(value: object) -> str:
    n = int(round(float(value)))
    sign = "-" if n < 0 else ""
    s = str(abs(n))
    if len(s) <= 3:
        return f"{sign}{s}"
    last3 = s[-3:]
    rest = s[:-3]
    parts = []
    while len(rest) > 2:
        parts.insert(0, rest[-2:])
        rest = rest[:-2]
    if rest:
        parts.insert(0, rest)
    return f"{sign}{','.join(parts)},{last3}"


def _format_lakh(value: object) -> str:
    v = float(value)
    if abs(v) >= 100000:
        s = f"{v / 100000:.1f}".rstrip("0").rstrip(".")
        return f"{s}L"
    return _format_indian_number(v)


def _wrap_product_name(value: object, max_len: int = 24) -> str:
    text = "" if value is None else str(value).strip()
    if not text or len(text) <= max_len or " " not in text:
        return text

    words = text.split()
    best_split = 1
    best_diff = float("inf")
    for i in range(1, len(words)):
        left = " ".join(words[:i])
        right = " ".join(words[i:])
        diff = abs(len(left) - len(right))
        if diff < best_diff:
            best_diff = diff
            best_split = i

    return f"{' '.join(words[:best_split])}\n{' '.join(words[best_split:])}"


def _add_classification_insights(classification: pd.DataFrame, store: str) -> None:
    work = classification.copy()
    work["sale_value"] = pd.to_numeric(work["sale_value"], errors="coerce").fillna(0.0)
    work["sale_quantity"] = pd.to_numeric(work["sale_quantity"], errors="coerce").fillna(0.0)
    if "available_quantity" in work.columns:
        work["available_quantity"] = pd.to_numeric(work["available_quantity"], errors="coerce").fillna(0.0)
    else:
        work["available_quantity"] = 0.0

    selected = work[work["product_name"] == store]
    if selected.empty:
        st.markdown("### Overall Insights")
        st.markdown("- Selected store not found in the classified dataset for deeper analytics.")
        return

    s = selected.iloc[0]
    total_products = max(int(work["product_name"].nunique()), 1)
    total_value = float(work["sale_value"].sum())
    total_qty = float(work["sale_quantity"].sum())
    rev_share = float(s["sale_value"] / total_value * 100) if total_value > 0 else 0.0
    qty_share = float(s["sale_quantity"] / total_qty * 100) if total_qty > 0 else 0.0

    work_sorted_rev = work.sort_values("sale_value", ascending=False).reset_index(drop=True)
    work_sorted_qty = work.sort_values("sale_quantity", ascending=False).reset_index(drop=True)
    rev_rank = int(work_sorted_rev.index[work_sorted_rev["product_name"] == store][0]) + 1
    qty_rank = int(work_sorted_qty.index[work_sorted_qty["product_name"] == store][0]) + 1
    rev_pctile = float((1 - (rev_rank - 1) / total_products) * 100)
    qty_pctile = float((1 - (qty_rank - 1) / total_products) * 100)

    cat = str(s["Category"])
    cat_group = work[work["Category"] == cat]
    cat_n = int(cat_group["product_name"].nunique())
    cat_value_share = float(cat_group["sale_value"].sum() / total_value * 100) if total_value > 0 else 0.0
    cat_qty_share = float(cat_group["sale_quantity"].sum() / total_qty * 100) if total_qty > 0 else 0.0

    stock_cover_days = float(s["available_quantity"] / s["sale_quantity"] * 90) if float(s["sale_quantity"]) > 0 else 0.0
    unit_value = float(s["sale_value"] / s["sale_quantity"]) if float(s["sale_quantity"]) > 0 else 0.0
    portfolio_hhi = float(((work["sale_value"] / total_value).pow(2)).sum()) if total_value > 0 else 0.0
    imbalance = abs(rev_share - qty_share)
    top_a_share = float(work[work["ABC"] == "A"]["sale_value"].sum() / total_value * 100) if total_value > 0 else 0.0
    top_x_share = float(work[work["XYZ"] == "X"]["sale_quantity"].sum() / total_qty * 100) if total_qty > 0 else 0.0

    category_interpretation = {
        "AX": "high-value, high-frequency store needing strict service continuity",
        "AY": "high-value store with moderate buying rhythm requiring guided replenishment",
        "AZ": "high-value but intermittent store where smart buffers prevent missed revenue",
        "BX": "steady volume store with moderate value, suitable for efficiency-focused planning",
        "BY": "balanced store where controlled replenishment and periodic review are effective",
        "BZ": "lower-frequency store best managed with cautious buying and tighter control",
        "CX": "volume-driven low-value store where cost-efficient service is key",
        "CY": "mid-frequency low-value store suited for controlled stock exposure",
        "CZ": "low-value, low-frequency store where lean inventory policy is preferred",
    }
    cat_summary = category_interpretation.get(cat, "store behavior suggests mixed value-demand planning.")

    insights = [
        f"`{cat}` profile: {cat_summary}.",
        "Use a category-specific replenishment policy, not a common rule.",
        "Set service level by business impact plus demand pattern.",
        "Protect critical stores; keep low-criticality stores lean.",
        "Review classification periodically as mix and demand shift.",
        "Combine this with forecast output for near-term buying decisions.",
    ]

    st.markdown("### Overall Insights")
    for item in insights:
        st.markdown(f"- {item}")


def display_classification(classification, store):
    if classification.empty:
        st.info("Classification is unavailable for the current dataset.")
        return

    revenue_class_map = {"A": "High Revenue", "B": "Medium Revenue", "C": "Low Revenue"}
    demand_class_map = {"X": "High Demand", "Y": "Medium Demand", "Z": "Low Demand"}
    category_desc_map = {
        "AX": "High Revenue High Demand",
        "AY": "High Revenue Medium Demand",
        "AZ": "High Revenue Low Demand",
        "BX": "Medium Revenue High Demand",
        "BY": "Medium Revenue Medium Demand",
        "BZ": "Medium Revenue Low Demand",
        "CX": "Low Revenue High Demand",
        "CY": "Low Revenue Medium Demand",
        "CZ": "Low Revenue Low Demand",
    }

    class_table = classification.copy()
    class_table["Revenue Class"] = class_table["ABC"].map(revenue_class_map)
    class_table["Demand Class"] = class_table["XYZ"].map(demand_class_map)
    class_table = class_table[
        ["product_name", "Revenue Class", "Demand Class", "Category"]
    ].rename(
        columns={
            "product_name": "Store Name",
            "Category": "Final Category",
        }
    )

    st.markdown("### Store Classification")
    selected_row = class_table[class_table["Store Name"] == store].copy()
    if selected_row.empty:
        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Retailer", store if store else "-")
        k2.metric("Revenue", "-")
        k3.metric("Demand", "-")
        k4.metric("Category", "-")
    else:
        details = selected_row.iloc[0]
        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Retailer", str(details["Store Name"]))
        k2.metric("Revenue", str(details["Revenue Class"]))
        k3.metric("Demand", str(details["Demand Class"]))
        k4.metric("Category", str(details["Final Category"]))

    st.subheader("ABC-XYZ Classification")
    st.caption(
        "Key insight: segments stores by revenue and demand behavior to define service and control priorities."
    )
    with st.expander("Store Classification Description"):
        st.markdown(
            """
            - ABC is based on cumulative Sale Value (Revenue) by store.
            - Calculation: cum revenue % = running sale value / total sale value
            - A: stores in top 0-20% cumulative revenue.
            - B: stores in 21-50% cumulative revenue.
            - C: stores in 51-100% cumulative revenue.
            - XYZ is based on cumulative Sale Quantity by store.
            - Calculation: cum quantity % = running sale quantity / total sale quantity
            - X: stores in top 0-20% cumulative quantity.
            - Y: stores in 21-50% cumulative quantity.
            - Z: stores in 51-100% cumulative quantity.
            """
        )
    show_cols = [
        "product_name",
        "sale_quantity",
        "sale_value",
        "ABC",
        "XYZ",
        "Category",
    ]
    table = classification[show_cols].rename(
        columns={
            "product_name": "Store Name",
            "sale_quantity": "Sale Quantity",
            "sale_value": "Sale Value",
        }
    )
    table = table[table["Store Name"] == store].copy()
    table["Sale Quantity"] = pd.to_numeric(table["Sale Quantity"], errors="coerce").fillna(0).round(0).astype(int)
    table["Sale Value"] = pd.to_numeric(table["Sale Value"], errors="coerce").fillna(0).round(0).astype(int)
    table["Store Name"] = table["Store Name"].apply(_wrap_product_name)
    table.index = range(1, len(table) + 1)
    table_display = table.copy()
    table_display["Sale Value"] = table_display["Sale Value"].apply(_format_lakh)
    table_display["Sale Quantity"] = table_display["Sale Quantity"].apply(_format_indian_number)
    _show_scrollable_table(table_display)

    _add_classification_insights(classification, store)
