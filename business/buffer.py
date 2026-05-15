import numpy as np
import pandas as pd
import streamlit as st


def _show_scrollable_table(df: pd.DataFrame, hide_index: bool = False, max_rows: int = 10) -> None:
    visible_rows = min(max_rows, len(df))
    table_height = 38 + (visible_rows * 35)
    st.dataframe(df, use_container_width=True, hide_index=hide_index, height=table_height)


def calculate_buffer(df, prediction):
    required_cols = {"pts", "final_ptr", "sale_quantity", "sale_value"}
    if not required_cols.issubset(df.columns):
        st.info("Buffer recommendation unavailable: missing pricing columns.")
        return

    total_qty = float(df["sale_quantity"].sum())
    total_value = float(df["sale_value"].sum())
    if total_qty <= 0:
        st.info("Buffer recommendation unavailable: no historical sales.")
        return

    avg_margin = float(df["final_ptr"].mean() - df["pts"].mean())
    unit_price = total_value / total_qty if total_qty else 0.0
    margin_percent = (avg_margin / unit_price) if unit_price else 0.0
    margin_percent = max(min(margin_percent, 0.5), -0.2)

    pred = np.asarray(prediction, dtype=float)
    pred = np.where(np.isfinite(pred), pred, 0.0)
    pred = np.maximum(pred, 0.0)
    if len(pred) == 0:
        pred = np.array([0.0])

    # Demand variability adjustment: higher volatility needs more safety stock.
    demand_mean = float(df["sale_quantity"].mean())
    demand_std = float(df["sale_quantity"].std())
    cv = (demand_std / demand_mean) if demand_mean > 0 else 0.0
    variability_factor = 1 + min(max(cv, 0.0), 1.0) * 0.2

    base_multiplier = (1 + margin_percent) * variability_factor

    def _buffer_units(value: float) -> int:
        value = float(value)
        if value <= 0:
            return 0
        if value < 1:
            return 1
        return int(round(value))

    def period_forecast(period_days: int) -> float:
        if len(pred) >= period_days:
            return float(pred[:period_days].sum())
        return float(pred.mean() * period_days)

    period_cfg = [
        ("Daily", 1, 1.02, "Short horizon: low uncertainty, minimal extra buffer."),
        ("Weekly", 7, 1.07, "Medium horizon: covers weekly demand swings and replenishment delay."),
        ("Monthly", 30, 1.15, "Long horizon: protects against cumulative forecast and supply uncertainty."),
    ]

    rows = []
    for label, days, horizon_factor, reason in period_cfg:
        demand = period_forecast(days)
        rec = max(demand * base_multiplier * horizon_factor, 0.0)
        rows.append(
            {
                "Period": label,
                "Forecast Demand": int(round(demand)),
                "Recommended Buffer": _buffer_units(rec),
                "Reason": reason,
            }
        )

    rec_df = pd.DataFrame(rows)

    st.subheader("Buffer Recommendation")
    st.caption(
        "Key insight: translates forecast uncertainty into practical buffer stock levels to avoid stockouts and lost sales."
    )
    c1, c2, c3 = st.columns(3)
    c1.metric("Daily Buffer", f"{rec_df.loc[rec_df['Period']=='Daily', 'Recommended Buffer'].iloc[0]:,.0f} units")
    c2.metric("Weekly Buffer", f"{rec_df.loc[rec_df['Period']=='Weekly', 'Recommended Buffer'].iloc[0]:,.0f} units")
    c3.metric("Monthly Buffer", f"{rec_df.loc[rec_df['Period']=='Monthly', 'Recommended Buffer'].iloc[0]:,.0f} units")

    d1, d2, d3 = st.columns(3)
    d1.metric("Avg Unit Price", f"{unit_price:,.0f}")
    d2.metric("Margin Factor", f"{1 + margin_percent:,.2f}x")
    d3.metric("Volatility Factor", f"{variability_factor:,.2f}x")

    _show_scrollable_table(rec_df, hide_index=True)
