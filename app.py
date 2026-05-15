import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from business.abc_xyz import abc_xyz_classification
from business.trends import last_90_days
from data.loader import load_data
from features.feature_engineering import prepare_store_data
from models.benchmark import run_models
from ui.classification_ui import display_classification
from ui.forecast_ui import display_forecast, display_forecast_insights


def _show_scrollable_table(df: pd.DataFrame, hide_index: bool = False, max_rows: int = 10) -> None:
    visible_rows = min(max_rows, len(df))
    table_height = 38 + (visible_rows * 35)
    st.dataframe(df, use_container_width=True, hide_index=hide_index, height=table_height)


def _store_overview(data: pd.DataFrame, store: str) -> None:
    scoped = data[data["store_name"] == store].copy()
    if scoped.empty:
        st.info("No data found for selected store.")
        return

    # Portfolio-level context for benchmarking.
    portfolio = data.copy()
    portfolio["date"] = pd.to_datetime(portfolio["date"], errors="coerce")
    portfolio = portfolio.dropna(subset=["date"]).copy()
    portfolio["sale_quantity"] = pd.to_numeric(portfolio["sale_quantity"], errors="coerce").fillna(0.0)
    portfolio["sale_value"] = pd.to_numeric(portfolio["sale_value"], errors="coerce").fillna(0.0)

    scoped["date"] = pd.to_datetime(scoped["date"], errors="coerce")
    scoped = scoped.dropna(subset=["date"]).copy()
    scoped["sale_quantity"] = pd.to_numeric(scoped["sale_quantity"], errors="coerce").fillna(0.0)
    scoped["sale_value"] = pd.to_numeric(scoped["sale_value"], errors="coerce").fillna(0.0)

    start_date = pd.to_datetime(scoped["date"], errors="coerce").min()
    end_date = pd.to_datetime(scoped["date"], errors="coerce").max()
    total_units = float(scoped["sale_quantity"].sum())
    total_value = float(scoped["sale_value"].sum())
    active_products = int(scoped["product_name"].astype(str).nunique())
    active_days = int(scoped["date"].nunique())
    products_per_day = (
        scoped.groupby("date")["product_name"].nunique().mean() if active_days else 0.0
    )
    user_ids = sorted(scoped["user_id"].astype(str).dropna().unique().tolist())
    retailer_id_text = user_ids[0] if len(user_ids) == 1 else ", ".join(user_ids[:3]) + (" ..." if len(user_ids) > 3 else "")
    avg_daily_value = total_value / active_days if active_days else 0.0

    retailer_totals = (
        portfolio.groupby("store_name", as_index=False)[["sale_quantity", "sale_value"]]
        .sum()
        .sort_values("sale_value", ascending=False)
        .reset_index(drop=True)
    )
    rev_rank = int(retailer_totals.index[retailer_totals["store_name"] == store][0]) + 1
    total_retailers = max(int(retailer_totals["store_name"].nunique()), 1)
    rev_pctile = (1 - (rev_rank - 1) / total_retailers) * 100

    qty_rank_df = retailer_totals.sort_values("sale_quantity", ascending=False).reset_index(drop=True)
    qty_rank = int(qty_rank_df.index[qty_rank_df["store_name"] == store][0]) + 1
    qty_pctile = (1 - (qty_rank - 1) / total_retailers) * 100

    # Monthly series for 3-year trend dashboard.
    monthly = (
        scoped.assign(month_period=scoped["date"].dt.to_period("M"))
        .groupby("month_period", as_index=False)[["sale_quantity", "sale_value"]]
        .sum()
    )
    monthly["month"] = monthly["month_period"].dt.to_timestamp()
    monthly = monthly.sort_values("month")
    if len(monthly) > 36:
        monthly = monthly.tail(36)

    # Product concentration and volatility.
    prod = (
        scoped.groupby("product_name", as_index=False)[["sale_quantity", "sale_value"]]
        .sum()
        .sort_values("sale_value", ascending=False)
    )
    top5_value_share = (
        float(prod.head(5)["sale_value"].sum() / total_value * 100) if total_value > 0 else 0.0
    )
    top10_qty_share = (
        float(prod.head(10)["sale_quantity"].sum() / total_units * 100) if total_units > 0 else 0.0
    )

    prod_month = (
        scoped.assign(month_period=scoped["date"].dt.to_period("M"))
        .groupby(["product_name", "month_period"], as_index=False)["sale_quantity"]
        .sum()
    )
    prod_stats = (
        prod_month.groupby("product_name", as_index=False)["sale_quantity"]
        .agg(["mean", "std"])
        .reset_index()
    )
    prod_stats["cv"] = (prod_stats["std"] / prod_stats["mean"].replace(0, np.nan)).fillna(999.0)
    stable_products = int((prod_stats["cv"] < 0.6).sum())
    volatile_products = int((prod_stats["cv"] >= 1.0).sum())

    # Buying behavior.
    weekday = (
        scoped.assign(weekday=scoped["date"].dt.day_name())
        .groupby("weekday", as_index=False)["sale_value"]
        .sum()
    )
    weekday_order = [
        "Monday",
        "Tuesday",
        "Wednesday",
        "Thursday",
        "Friday",
        "Saturday",
        "Sunday",
    ]
    weekday["weekday"] = pd.Categorical(weekday["weekday"], categories=weekday_order, ordered=True)
    weekday = weekday.sort_values("weekday")

    purchase_days = scoped.groupby("date", as_index=False)["sale_value"].sum().sort_values("date")
    if len(purchase_days) >= 2:
        gaps = purchase_days["date"].diff().dt.days.dropna()
        avg_gap = float(gaps.mean()) if len(gaps) else 0.0
    else:
        avg_gap = 0.0

    month_name = (
        scoped.assign(month_name=scoped["date"].dt.month_name())
        .groupby("month_name", as_index=False)["sale_quantity"]
        .sum()
    )
    month_order = [
        "January",
        "February",
        "March",
        "April",
        "May",
        "June",
        "July",
        "August",
        "September",
        "October",
        "November",
        "December",
    ]
    month_name["month_name"] = pd.Categorical(month_name["month_name"], categories=month_order, ordered=True)
    month_name = month_name.sort_values("month_name")
    peak_month = str(month_name.loc[month_name["sale_quantity"].idxmax(), "month_name"]) if not month_name.empty else "-"

    header_id = retailer_id_text if retailer_id_text else "-"
    st.subheader(f"{store} ({header_id})")
    if pd.notna(start_date) and pd.notna(end_date):
        st.markdown(
            f"<span style='color:#d35400; font-weight:700;'>Store data coverage: {start_date.strftime('%d-%m-%Y')} to {end_date.strftime('%d-%m-%Y')}.</span>",
            unsafe_allow_html=True,
        )
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Products", f"{active_products:,}")
    c2.metric("Total Units", f"{total_units:,.0f}")
    c3.metric("Total Value", f"{total_value:,.0f}")
    c4.metric("Avg Products/Day", f"{products_per_day:,.1f}")
    c5.metric("Avg Daily Value", f"{avg_daily_value:,.0f}")

    b1, b2, b3, b4, b5 = st.columns(5)
    b1.metric("Revenue Rank", f"{rev_rank:,}/{total_retailers:,}")
    b2.metric("Revenue Percentile", f"{rev_pctile:,.1f}%")
    b3.metric("Quantity Rank", f"{qty_rank:,}/{total_retailers:,}")
    b4.metric("Quantity Percentile", f"{qty_pctile:,.1f}%")
    b5.metric("Avg Purchase Gap", f"{avg_gap:,.1f} days")

    ch1, ch2 = st.columns(2)
    with ch1:
        fig_m, ax_m = plt.subplots(figsize=(10, 4))
        ax_m.plot(monthly["month"], monthly["sale_quantity"], color="#1D3557", linewidth=2.0, label="Units")
        ax_m.set_title("36-Month Units Trend")
        ax_m.grid(alpha=0.2, linestyle="--")
        ax_m.legend(frameon=False)
        fig_m.tight_layout()
        st.pyplot(fig_m, use_container_width=True)
    with ch2:
        fig_v, ax_v = plt.subplots(figsize=(10, 4))
        ax_v.plot(monthly["month"], monthly["sale_value"], color="#E76F51", linewidth=2.0, label="Value")
        ax_v.set_title("36-Month Value Trend")
        ax_v.grid(alpha=0.2, linestyle="--")
        ax_v.legend(frameon=False)
        fig_v.tight_layout()
        st.pyplot(fig_v, use_container_width=True)

    ch3, ch4 = st.columns(2)
    with ch3:
        fig_w, ax_w = plt.subplots(figsize=(10, 4))
        ax_w.bar(weekday["weekday"].astype(str), weekday["sale_value"], color="#2A9D8F")
        ax_w.set_title("Weekday Value Pattern")
        ax_w.tick_params(axis="x", rotation=30)
        ax_w.grid(axis="y", linestyle="--", alpha=0.25)
        fig_w.tight_layout()
        st.pyplot(fig_w, use_container_width=True)
    with ch4:
        fig_s, ax_s = plt.subplots(figsize=(10, 4))
        ax_s.bar(month_name["month_name"].astype(str), month_name["sale_quantity"], color="#264653")
        ax_s.set_title("Seasonality by Month (Units)")
        ax_s.tick_params(axis="x", rotation=30)
        ax_s.grid(axis="y", linestyle="--", alpha=0.25)
        fig_s.tight_layout()
        st.pyplot(fig_s, use_container_width=True)

    top_products = (
        scoped.groupby("product_name", as_index=False)[["sale_quantity", "sale_value"]]
        .sum()
        .sort_values("sale_value", ascending=False)
        .rename(
            columns={
                "product_name": "Product Name",
                "sale_quantity": "Sale Quantity",
                "sale_value": "Sale Value",
            }
        )
    )
    top_products["Sale Quantity"] = pd.to_numeric(top_products["Sale Quantity"], errors="coerce").fillna(0).round(0).astype(int)
    top_products["Sale Value"] = pd.to_numeric(top_products["Sale Value"], errors="coerce").fillna(0).round(0).astype(int)
    top_products.insert(0, "Rank", range(1, len(top_products) + 1))
    st.markdown("### Top Products in Store")
    _show_scrollable_table(top_products, hide_index=True)

    st.markdown("### Overall Insights")
    insights = [
        f"`{store}` behaves like a {'high-priority' if rev_pctile >= 70 else 'mid-priority'} retailer for service planning.",
        "Demand is concentrated in a limited set of products, so focused stocking will outperform broad equal allocation.",
        f"Demand behavior is mixed (`{stable_products}` stable vs `{volatile_products}` volatile), so segmented reorder rules are more effective than one policy.",
        "Core movers should run with tighter service targets, while long-tail products need controlled buying limits.",
        f"Observed reorder rhythm is around `{avg_gap:,.1f}` days, which can be used as a practical planning cycle.",
        f"Seasonal lift is strongest around `{peak_month}`, supporting pre-season buildup and post-season normalization.",
        "Portfolio concentration indicates dependency risk; continuity plans should prioritize high-impact products first.",
        "Trend evidence suggests proactive planning is feasible, reducing dependency on last-minute replenishment.",
        "Commercial value and unit movement should be optimized together to avoid profit-volume imbalance.",
        "Overall, this retailer supports data-driven replenishment with clear opportunities for service and working-capital improvement.",
    ]
    for item in insights:
        st.markdown(f"- {item}")


def _forecast_products_for_store(
    data: pd.DataFrame,
    store: str,
    horizon_days: int = 30,
    anchor_latest_date: pd.Timestamp | None = None,
    recency_window_days: int = 90,
) -> pd.DataFrame:
    scoped = data[data["store_name"] == store].copy()
    if scoped.empty or "product_name" not in scoped.columns:
        return pd.DataFrame(columns=["Product Name", "Forecast Qty", "Trend", "Confidence"])

    scoped["date"] = pd.to_datetime(scoped["date"], errors="coerce")
    scoped = scoped.dropna(subset=["date"]).copy()
    if scoped.empty:
        return pd.DataFrame(columns=["Product Name", "Forecast Qty", "Trend", "Confidence"])

    store_last_date = scoped["date"].max()
    global_last_date = pd.to_datetime(data["date"], errors="coerce").max()
    anchor = anchor_latest_date if anchor_latest_date is not None else global_last_date
    if pd.isna(anchor):
        return pd.DataFrame(columns=["Product Name", "Forecast Qty", "Trend", "Confidence"])
    anchor = pd.Timestamp(anchor).normalize()
    store_last_date = pd.Timestamp(store_last_date).normalize()

    # Do not forecast from stale history when store has no recent activity near dataset latest date.
    if (anchor - store_last_date).days > recency_window_days:
        return pd.DataFrame(columns=["Product Name", "Forecast Qty", "Trend", "Confidence"])

    lookback_start = anchor - pd.Timedelta(days=recency_window_days - 1)
    scoped = scoped[(scoped["date"] >= lookback_start) & (scoped["date"] <= anchor)].copy()
    if scoped.empty:
        return pd.DataFrame(columns=["Product Name", "Forecast Qty", "Trend", "Confidence"])

    daily = scoped.groupby(["date", "product_name"], as_index=False)["sale_quantity"].sum()
    candidates = (
        daily.groupby("product_name", as_index=False)["sale_quantity"]
        .sum()
        .sort_values("sale_quantity", ascending=False)
        .head(100)["product_name"]
        .tolist()
    )

    base_dates = pd.date_range(anchor - pd.Timedelta(days=29), anchor, freq="D")
    rows = []
    for prod in candidates:
        series = (
            daily[daily["product_name"] == prod]
            .set_index("date")["sale_quantity"]
            .reindex(base_dates, fill_value=0)
            .astype(float)
        )
        mean30 = float(series.mean())
        last7 = float(series.tail(7).mean())
        prev7 = float(series.iloc[-14:-7].mean()) if len(series) >= 14 else mean30
        trend_ratio = (last7 - prev7) / (abs(prev7) + 1e-6)
        trend_ratio = float(np.clip(trend_ratio, -0.3, 0.5))
        forecast_qty = max(0.0, mean30 * horizon_days * (1 + trend_ratio))
        cv = float(series.std() / (mean30 + 1e-6)) if mean30 > 0 else 10.0
        confidence = "High" if cv < 0.6 else ("Medium" if cv < 1.0 else "Low")
        trend_label = "Rising" if trend_ratio > 0.05 else ("Falling" if trend_ratio < -0.05 else "Stable")
        rows.append(
            {
                "Product Name": str(prod),
                "Forecast Qty": int(round(forecast_qty)),
                "Trend": trend_label,
                "Confidence": confidence,
            }
        )

    out = pd.DataFrame(rows)
    if out.empty:
        return out
    out = out.sort_values("Forecast Qty", ascending=False).head(10).reset_index(drop=True)
    out.index = range(1, len(out) + 1)
    return out


st.set_page_config(page_title="Retailer AI", page_icon=":department_store:", layout="wide")

st.markdown(
    """
    <style>
    .stApp {
        background: linear-gradient(180deg, #fff5e8 0%, #ffe8cc 100%);
    }
    /* Hide Streamlit top controls */
    #MainMenu {visibility: hidden;}
    [data-testid="stAppDeployButton"] {display: none !important;}
    [data-testid="stToolbar"] {display: none !important;}
    header {visibility: hidden;}

    /* Orange heading theme */
    h1, h2, h3, h4, h5, h6 {
        color: #d35400 !important;
    }
    /* Remove heading link/anchor symbols */
    [data-testid="stHeaderActionElements"] {
        display: none !important;
    }
    a[href^="#"] {
        display: none !important;
    }
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #0b253a 0%, #133b5c 100%);
    }
    [data-testid="stSidebar"] label,
    [data-testid="stSidebar"] .stCaption,
    [data-testid="stSidebar"] p,
    [data-testid="stSidebar"] h1,
    [data-testid="stSidebar"] h2,
    [data-testid="stSidebar"] h3,
    [data-testid="stSidebar"] h4,
    [data-testid="stSidebar"] h5,
    [data-testid="stSidebar"] h6 {
        color: #f4f8ff !important;
    }
    [data-testid="stSidebar"] div[data-baseweb="select"] > div {
        background-color: #f8fbff !important;
        border: 1px solid #b7c9da !important;
    }
    [data-testid="stSidebar"] div[data-baseweb="select"] *,
    [data-testid="stSidebar"] .stSelectbox div[data-baseweb="select"] * {
        color: #000000 !important;
        -webkit-text-fill-color: #000000 !important;
    }
    [data-testid="stSidebar"] div[data-baseweb="select"] input {
        color: #000000 !important;
        -webkit-text-fill-color: #000000 !important;
        caret-color: #000000 !important;
    }
    [data-testid="stSidebar"] div[data-baseweb="select"] input::placeholder {
        color: #5c6b7a !important;
        opacity: 1 !important;
    }
    [data-testid="stSidebar"] div[data-baseweb="select"] div[role="combobox"] {
        color: #000000 !important;
        -webkit-text-fill-color: #000000 !important;
    }
    [data-testid="stSidebar"] div[data-baseweb="select"] div[role="option"] {
        color: #000000 !important;
    }
    [data-testid="stSidebar"] div[data-baseweb="popover"] * {
        color: #000000 !important;
    }
    [data-testid="stSidebar"] div[data-baseweb="select"] svg {
        fill: #000000 !important;
    }
    div[data-baseweb="popover"] div[role="option"],
    div[data-baseweb="popover"] div[role="listbox"] *,
    div[data-baseweb="popover"] input {
        color: #000000 !important;
        -webkit-text-fill-color: #000000 !important;
    }
    .block-container {
        padding-top: 1.2rem;
    }
    /* Colorful KPI cards */
    [data-testid="stMetric"] {
        background: linear-gradient(135deg, #fff3e0 0%, #ffe0b2 100%);
        border: 1px solid #ffcc80;
        border-left: 6px solid #ef6c00;
        border-radius: 12px;
        padding: 10px 12px;
        box-shadow: 0 4px 10px rgba(239, 108, 0, 0.12);
    }
    [data-testid="stMetricLabel"] {
        color: #7f3600 !important;
        font-weight: 600 !important;
        font-size: clamp(0.64rem, 0.95vw, 0.82rem) !important;
        white-space: normal !important;
        overflow-wrap: anywhere !important;
        line-height: 1.2 !important;
    }
    [data-testid="stMetricValue"] {
        color: #bf360c !important;
        font-weight: 800 !important;
        font-size: clamp(0.82rem, 1.55vw, 1.2rem) !important;
        white-space: normal !important;
        overflow-wrap: anywhere !important;
        line-height: 1.15 !important;
    }
    [data-testid="stMetricDelta"] {
        font-size: clamp(0.62rem, 0.86vw, 0.75rem) !important;
        white-space: normal !important;
        overflow-wrap: anywhere !important;
    }
    @media (max-width: 1200px) {
        [data-testid="stMetric"] {
            padding: 8px 10px !important;
        }
    }
    @media (max-width: 768px) {
        [data-testid="stMetric"] {
            padding: 7px 8px !important;
            border-left-width: 4px !important;
        }
    }
    </style>
    """,
    unsafe_allow_html=True,
)

st.title("Retailer Intelligence Platform")
st.caption("Store-level forecasting and ABC-XYZ segmentation from active retailer data.")

with st.expander("Quick Guide For Users"):
    data = load_data()
    data_start = pd.to_datetime(data["date"], errors="coerce").min()
    data_end = pd.to_datetime(data["date"], errors="coerce").max()
    if pd.notna(data_start) and pd.notna(data_end):
        st.caption(
            f"Data coverage in uploaded file: {data_start.strftime('%d-%m-%Y')} to {data_end.strftime('%d-%m-%Y')}."
        )
    else:
        st.caption("Data coverage in uploaded file: unavailable (invalid date values).")
    st.markdown(
        """
        - Select a store from the left sidebar to view retailer-specific insights.
        - `Overview`: retailer KPIs, trend charts, top products, and overall insights.
        - `Forecast`: best model selection and likely products this retailer may buy in the next 30 days.
        - `Market Trend`: last 90 days performance with day-level trend and purchased product list.
        - `Classification`: ABC-XYZ class for the selected retailer based on value and demand behavior.
        - Use these outputs to plan purchases, improve product availability, and reduce dead stock.
        """
    )

stores = sorted(data["store_name"].unique())

store = st.sidebar.selectbox("Select Store", stores)
store_users = sorted(
    data.loc[data["store_name"] == store, "user_id"].dropna().astype(str).unique().tolist()
)
st.sidebar.caption(f"Stores loaded: {len(stores):,}")

section = st.radio(
    "Section",
    ["Overview", "Forecast", "Market Trend", "Classification"],
    horizontal=True,
)

if section == "Overview":
    _store_overview(data, store)

elif section == "Forecast":
    with st.spinner("Preparing forecast..."):
        df, train, test = prepare_store_data(data, store)
        model_table, best_model, best_pred = run_models(train, test)
    global_latest = pd.to_datetime(data["date"], errors="coerce").max()
    store_latest = pd.to_datetime(
        data.loc[data["store_name"] == store, "date"], errors="coerce"
    ).max()
    is_stale_store = (
        pd.notna(global_latest)
        and pd.notna(store_latest)
        and (pd.Timestamp(global_latest).normalize() - pd.Timestamp(store_latest).normalize()).days > 90
    )
    likely_products = _forecast_products_for_store(
        data,
        store,
        horizon_days=30,
        anchor_latest_date=global_latest,
        recency_window_days=90,
    )

    if is_stale_store:
        st.warning(
            "Forecast is hidden because this store has no transactions in the latest 90-day data window. "
            "Add recent store sales data to generate meaningful prediction."
        )
        if pd.notna(store_latest) and pd.notna(global_latest):
            st.caption(
                f"Store latest date: {pd.Timestamp(store_latest).strftime('%d-%m-%Y')} | "
                f"Dataset latest date: {pd.Timestamp(global_latest).strftime('%d-%m-%Y')}"
            )
    else:
        forecast_ctx = display_forecast(
            test,
            best_pred,
            model_table,
            best_model,
            product=store,
            likely_products=likely_products,
        )
        if likely_products.empty:
            st.info("No recent store data in the latest 90-day data window, so product-level forecast is not shown.")
        display_forecast_insights(**forecast_ctx)

elif section == "Market Trend":
    last_90_days(data, store)

else:
    with st.spinner("Preparing classification..."):
        classification = abc_xyz_classification(data)
    display_classification(classification, store)

