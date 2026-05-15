import pandas as pd
import streamlit as st

@st.cache_data
def load_data():
    # Prefer CSV; fallback to Excel if user provides .xlsx.
    csv_path = "retailer_wise_product_sale.csv"
    xlsx_path = "retailer_wise_product_sale.xlsx"
    try:
        df = pd.read_csv(csv_path)
    except FileNotFoundError:
        df = pd.read_excel(xlsx_path)

    required_columns = [
        "date",
        "store_name",
        "user_id",
        "sale_quantity",
        "sale_value",
        "pts",
        "final_ptr",
        "product_is_active",
        "store_is_active",
    ]
    missing = [col for col in required_columns if col not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df = df.dropna(subset=["date", "store_name"]).copy()

    numeric_columns = ["sale_quantity", "sale_value", "pts", "final_ptr"]
    for col in numeric_columns:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df[numeric_columns] = df[numeric_columns].fillna(0)
    df["store_name"] = df["store_name"].astype(str).str.strip()
    df["user_id"] = df["user_id"].astype(str).str.strip()
    df = df[(df["store_name"] != "") & (df["user_id"] != "")]

    # Keep all stores (both active and inactive) as requested.
    df = df.copy()

    # Provide product_name fallback for downstream views that show product-level tables.
    if "product_name" not in df.columns:
        df["product_name"] = "STORE_TOTAL"
    else:
        df["product_name"] = df["product_name"].astype(str).str.strip().replace("", "STORE_TOTAL")

    # Remove impossible negatives and keep the most recent duplicate rows.
    df["sale_quantity"] = df["sale_quantity"].clip(lower=0)
    df["sale_value"] = df["sale_value"].clip(lower=0)
    df = df.sort_values("date").drop_duplicates(
        subset=["date", "store_name", "product_name"], keep="last"
    )

    df["unit_price"] = (df["sale_value"] / df["sale_quantity"].replace(0, pd.NA)).fillna(0)
    df["month"] = df["date"].dt.month
    df["weekday"] = df["date"].dt.dayofweek
    return df
