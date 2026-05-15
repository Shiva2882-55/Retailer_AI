import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import numpy as np
import pandas as pd
import streamlit as st
import textwrap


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


def _period_reason(service_level: str, variability: float, horizon: str) -> str:
    variability_label = (
        "high variability"
        if variability > 0.8
        else ("moderate variability" if variability > 0.4 else "stable demand")
    )
    return (
        f"{horizon} plan uses {service_level} service target with {variability_label}.\n"
        "Safety stock absorbs uncertainty and buffer protects continuity."
    )


def _wrap_cell_text(value: object, width: int = 30) -> str:
    text = "" if value is None else str(value)
    if not text:
        return text
    wrapped_lines = []
    for line in text.splitlines() or [text]:
        wrapped_lines.append(
            textwrap.fill(
                line,
                width=width,
                break_long_words=False,
                break_on_hyphens=False,
            )
        )
    return "\n".join(wrapped_lines)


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


def _buffer_safety_for_products(
    recent: pd.DataFrame, products: list[str] | None = None, top_n: int = 5
) -> pd.DataFrame:
    if products:
        subset = recent[recent["product_name"].isin(products)].copy()
    else:
        top_products = (
            recent.groupby("product_name", as_index=False)["sale_quantity"]
            .sum()
            .sort_values("sale_quantity", ascending=False)
            .head(top_n)
        )
        products = top_products["product_name"].tolist()
        subset = recent[recent["product_name"].isin(products)].copy()

    stats = subset.groupby("product_name")["sale_quantity"].agg(["mean", "std"]).reset_index()
    stats["std"] = stats["std"].fillna(0)
    stats["cv"] = (stats["std"] / stats["mean"].replace(0, np.nan)).fillna(1.0)

    z_daily, z_weekly, z_monthly = 1.28, 1.65, 2.05
    rows = []
    for _, r in stats.iterrows():
        mean_daily = float(r["mean"])
        std_daily = float(r["std"])
        cv = float(r["cv"])

        daily_fc = mean_daily
        weekly_fc = mean_daily * 7
        monthly_fc = mean_daily * 30

        ss_daily = z_daily * std_daily * np.sqrt(1)
        ss_weekly = z_weekly * std_daily * np.sqrt(7)
        ss_monthly = z_monthly * std_daily * np.sqrt(30)

        rows.extend(
            [
                {
                    "Product": r["product_name"],
                    "Period": "Daily",
                    "Forecast Demand": int(round(daily_fc)),
                    "Safety Stock": int(round(ss_daily)),
                    "Buffer Quantity": int(round(daily_fc + ss_daily)),
                    "Reason": _period_reason("90%", cv, "Daily"),
                },
                {
                    "Product": r["product_name"],
                    "Period": "Weekly",
                    "Forecast Demand": int(round(weekly_fc)),
                    "Safety Stock": int(round(ss_weekly)),
                    "Buffer Quantity": int(round(weekly_fc + ss_weekly)),
                    "Reason": _period_reason("95%", cv, "Weekly"),
                },
                {
                    "Product": r["product_name"],
                    "Period": "Monthly",
                    "Forecast Demand": int(round(monthly_fc)),
                    "Safety Stock": int(round(ss_monthly)),
                    "Buffer Quantity": int(round(monthly_fc + ss_monthly)),
                    "Reason": _period_reason("98%", cv, "Monthly"),
                },
            ]
        )

    return pd.DataFrame(rows)


def _add_trend_insights(
    product: str | None,
    daily: pd.DataFrame,
    recent: pd.DataFrame,
    seasonality: pd.DataFrame,
    common_table: pd.DataFrame,
    rec_df: pd.DataFrame,
) -> None:
    qty = daily["sale_quantity"].astype(float)
    val = daily["sale_value"].astype(float)
    x = np.arange(len(qty), dtype=float)
    slope = float(np.polyfit(x, qty.to_numpy(), 1)[0]) if len(qty) > 1 else 0.0
    cv = float(qty.std() / qty.mean()) if float(qty.mean()) > 0 else 0.0
    zero_days = int((qty <= 0).sum())
    peak_share = float(qty.max() / qty.sum() * 100) if float(qty.sum()) > 0 else 0.0
    top20_days = max(1, int(np.ceil(len(qty) * 0.2)))
    top20_share = float(qty.sort_values(ascending=False).head(top20_days).sum() / qty.sum() * 100) if float(qty.sum()) > 0 else 0.0
    value_per_unit = (val.sum() / qty.sum()) if float(qty.sum()) > 0 else 0.0
    weekday_profile = recent.copy()
    weekday_profile["weekday"] = weekday_profile["date"].dt.day_name()
    wd = weekday_profile.groupby("weekday", as_index=False)["sale_quantity"].sum()
    if not wd.empty:
        wd = wd.sort_values("sale_quantity", ascending=False)
        best_day = str(wd.iloc[0]["weekday"])
        worst_day = str(wd.iloc[-1]["weekday"])
    else:
        best_day = "-"
        worst_day = "-"
    season_conc = 0.0
    if not seasonality.empty and "Sale Quantity" in seasonality.columns:
        sq = pd.to_numeric(seasonality["Sale Quantity"], errors="coerce").fillna(0)
        season_conc = float(sq.max() / sq.sum() * 100) if float(sq.sum()) > 0 else 0.0
    overlap_count = int(len(common_table))
    daily_rec = rec_df[rec_df["Period"] == "Daily"]["Buffer Quantity"] if not rec_df.empty else pd.Series(dtype=float)
    weekly_rec = rec_df[rec_df["Period"] == "Weekly"]["Buffer Quantity"] if not rec_df.empty else pd.Series(dtype=float)
    monthly_rec = rec_df[rec_df["Period"] == "Monthly"]["Buffer Quantity"] if not rec_df.empty else pd.Series(dtype=float)
    d_mean = float(pd.to_numeric(daily_rec, errors="coerce").fillna(0).mean()) if len(daily_rec) else 0.0
    w_mean = float(pd.to_numeric(weekly_rec, errors="coerce").fillna(0).mean()) if len(weekly_rec) else 0.0
    m_mean = float(pd.to_numeric(monthly_rec, errors="coerce").fillna(0).mean()) if len(monthly_rec) else 0.0

    insights = [
        f"Recent demand trajectory for `{product}` is {'upward' if slope > 0 else ('downward' if slope < 0 else 'flat')} with slope `{slope:,.2f}` units/day.",
        f"Demand variability is `{cv:,.2f}` CV, indicating {'high' if cv > 0.8 else ('moderate' if cv > 0.4 else 'low')} uncertainty in short-cycle planning.",
        f"There are `{zero_days}` zero-demand days in the 90-day window, suggesting intermittent behavior that can distort naive replenishment rules.",
        f"Peak day concentration is `{peak_share:,.1f}%` of total 90-day volume, so a few spikes materially affect service-risk.",
        f"Top 20% of days contribute `{top20_share:,.1f}%` of volume, quantifying temporal concentration in demand.",
        f"Realized value per unit across the period is `{value_per_unit:,.2f}`, useful for weighing stockouts by commercial impact, not just volume.",
        f"Weekday pattern suggests strongest movement on `{best_day}` and weakest on `{worst_day}`, enabling smarter replenishment timing.",
        f"Seasonality concentration is `{season_conc:,.1f}%` in the strongest season bucket, indicating how much season-aware planning matters.",
        f"Overlap set size (`recent + selected seasonality`) is `{overlap_count}`, representing resilient candidates for priority stocking.",
        f"Average recommended buffers scale by horizon: Daily `{d_mean:,.1f}`, Weekly `{w_mean:,.1f}`, Monthly `{m_mean:,.1f}`, reflecting uncertainty accumulation.",
    ]

    st.markdown("### Overall Insights")
    for item in insights:
        st.markdown(f"- {item}")


def last_90_days(
    data: pd.DataFrame,
    store: str | None = None,
    show_qty_value_graph: bool = False,
) -> None:
    if data.empty or "date" not in data.columns:
        st.info("No trend data available.")
        return

    scoped = data.copy()
    if store:
        scoped = scoped[scoped["store_name"] == store]
        if scoped.empty:
            st.info("No data found for the selected store.")
            return

    data_latest = pd.to_datetime(data["date"], errors="coerce").max()
    if pd.isna(data_latest):
        st.info("No valid date found in uploaded data.")
        return
    data_latest = pd.Timestamp(data_latest).normalize()
    recent_start = data_latest - pd.Timedelta(days=89)
    recent = scoped[(scoped["date"] >= recent_start) & (scoped["date"] <= data_latest)].copy()
    if recent.empty:
        st.info("No sales in the last 90 days based on the latest date in uploaded data.")
        return

    daily = (
        recent.groupby("date", as_index=False)[["sale_quantity", "sale_value"]]
        .sum()
        .sort_values("date")
    )
    qty_total = float(daily["sale_quantity"].sum())
    value_total = float(daily["sale_value"].sum())
    avg_daily = float(daily["sale_quantity"].mean())
    peak_day = daily.loc[daily["sale_quantity"].idxmax(), "date"]

    title = f"Last 90 Days Trend - {store}" if store else "Last 90 Days Trend"
    st.subheader(title)
    st.caption(
        "Key insight: highlights recent demand behavior to support short-cycle planning and faster response to demand shifts."
    )
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Units", f"{qty_total:,.0f}")
    c2.metric("Total Value", f"{value_total:,.0f}")
    c3.metric("Avg Daily Units", f"{avg_daily:,.0f}")
    c4.metric("Peak Day", peak_day.strftime("%d-%m-%Y"))

    if show_qty_value_graph:
        fig, ax1 = plt.subplots(figsize=(11, 4))
        ax1.plot(daily["date"], daily["sale_quantity"], color="#0077B6", linewidth=2.2)
        ax1.set_ylabel("Sale Quantity", color="#0077B6")
        ax1.grid(alpha=0.2, linestyle="--")

        ax2 = ax1.twinx()
        ax2.plot(daily["date"], daily["sale_value"], color="#E85D04", linewidth=1.8, alpha=0.85)
        ax2.set_ylabel("Sale Value", color="#E85D04")

        ax1.set_title("Daily Demand and Value (Recent 90 Days)")
        ax1.xaxis.set_major_formatter(mdates.DateFormatter("%d-%m-%Y"))
        fig.autofmt_xdate()
        fig.tight_layout()
        st.pyplot(fig, use_container_width=True)

    st.markdown("### Products Bought in Last 90 Days")
    st.caption("Complete product list purchased by the selected store in the recent 90-day window.")
    products_90 = (
        recent.groupby("product_name", as_index=False)[["sale_quantity", "sale_value"]]
        .sum()
        .sort_values("sale_quantity", ascending=False)
        .rename(
            columns={
                "product_name": "Product Name",
                "sale_quantity": "Sale Quantity",
                "sale_value": "Sale Value",
            }
        )
    )
    if products_90.empty:
        st.info("No product purchases found in the last 90 days for this store.")
    else:
        products_90["Sale Quantity"] = pd.to_numeric(products_90["Sale Quantity"], errors="coerce").fillna(0).round(0).astype(int)
        products_90["Sale Value"] = pd.to_numeric(products_90["Sale Value"], errors="coerce").fillna(0).round(0).astype(int)
        products_90["Product Name"] = products_90["Product Name"].apply(_wrap_product_name)
        products_90.index = range(1, len(products_90) + 1)

        top10 = products_90.head(10).copy()
        fig_prod, ax_prod = plt.subplots(figsize=(11, 4))
        ax_prod.bar(top10["Product Name"], top10["Sale Quantity"], color="#2A9D8F")
        ax_prod.set_title("Top 10 Products by Sale Quantity (Last 90 Days)")
        ax_prod.set_xlabel("Product")
        ax_prod.set_ylabel("Sale Quantity")
        ax_prod.grid(axis="y", linestyle="--", alpha=0.25)
        ax_prod.tick_params(axis="x", rotation=45)
        fig_prod.tight_layout()
        st.pyplot(fig_prod, use_container_width=True)

        products_90_display = products_90.copy()
        products_90_display["Sale Quantity"] = products_90_display["Sale Quantity"].apply(_format_indian_number)
        products_90_display["Sale Value"] = products_90_display["Sale Value"].apply(_format_lakh)
        _show_scrollable_table(products_90_display)
    return
