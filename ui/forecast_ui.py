import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.metrics import mean_absolute_error, mean_squared_error


def _show_scrollable_table(df: pd.DataFrame, hide_index: bool = False, max_rows: int = 10) -> None:
    visible_rows = min(max_rows, len(df))
    table_height = 38 + (visible_rows * 35)
    st.dataframe(df, use_container_width=True, hide_index=hide_index, height=table_height)


def display_forecast_insights(
    comparison: pd.DataFrame,
    rmse: float,
    mae: float,
    bias: float,
    best_model_text: str,
    product: str | None,
    **_: object,
) -> None:
    actual = comparison["Actual"].astype(float)
    pred = comparison["Predicted"].astype(float)
    error = comparison["Error"].astype(float)

    mean_actual = float(actual.mean()) if len(actual) else 0.0
    cv_actual = float(actual.std() / mean_actual) if mean_actual > 0 else 0.0
    mape = float((error.abs() / actual.replace(0, np.nan)).dropna().mean() * 100) if len(actual) else 0.0
    over_rate = float((error > 0).mean() * 100) if len(error) else 0.0
    under_rate = float((error < 0).mean() * 100) if len(error) else 0.0
    within_1 = float((error.abs() <= 1).mean() * 100) if len(error) else 0.0
    within_2 = float((error.abs() <= 2).mean() * 100) if len(error) else 0.0
    actual_range = float(actual.max() - actual.min()) if len(actual) else 0.0
    signal_ratio = float(rmse / mean_actual) if mean_actual > 0 else 0.0
    trend_match = float(
        (
            np.sign(actual.diff().fillna(0))
            == np.sign(pred.diff().fillna(0))
        ).mean()
        * 100
    ) if len(actual) > 1 else 0.0

    demand_profile = (
        "highly volatile" if cv_actual > 0.8 else ("moderately variable" if cv_actual > 0.4 else "stable")
    )
    bias_profile = (
        "slight over-forecast tendency" if bias > 0 else ("slight under-forecast tendency" if bias < 0 else "balanced forecast center")
    )
    quality_profile = "high confidence" if within_2 >= 80 else ("medium confidence" if within_2 >= 60 else "needs caution")
    trend_profile = "good trend capture" if trend_match >= 60 else "weak trend capture"

    insights = [
        f"The selected model (`{best_model_text}`) is appropriate for `{product}` because it provides the most reliable pattern fit on validation data.",
        f"This retailer shows `{demand_profile}` demand behavior, so replenishment should be rule-based with periodic recalibration.",
        f"Forecast error pattern suggests `{bias_profile}`, which should guide whether to keep conservative or aggressive reorder settings.",
        f"Current forecast quality indicates `{quality_profile}` for short-cycle planning decisions.",
        f"The model shows `{trend_profile}`, so operational teams should combine forecast with business judgment during sudden shifts.",
        "Planning should use rolling weekly review instead of static monthly assumptions to reduce avoidable stock imbalances.",
        "Products with stable movement can run on tighter reorder bands, while uncertain items need wider protection bands.",
        "This forecast can be used as an early-warning input for purchase planning, not as a standalone final decision.",
        "Decision priority should be service continuity for top-moving items and controlled exposure for intermittent movers.",
        "Use this output to align procurement cadence with expected demand shape rather than only past totals.",
    ]

    st.markdown("### Overall Insights")
    for item in insights:
        st.markdown(f"- {item}")


def display_forecast(
    test,
    prediction,
    model_table,
    best_model,
    product=None,
    future_dates=None,
    future_prediction=None,
    likely_products=None,
    show_error_kpis: bool = False,
):
    with st.expander("What This Means (Simple Notes)"):
        st.markdown(
            """
            - Each row is one forecasting method (ARIMA, Random Forest, Prophet, ensembles, etc.).
            - `Best Model` is the model with the lowest RMSE for this product.
            - `RMSE`: average size of error (lower is better).
            - `MAE`: average absolute error in units (lower is better).
            - `Forecast Bias`: positive means over-forecasting, negative means under-forecasting.
            """
        )

    best_model_text = best_model or "-"
    rmse_text = "-"
    mae_text = "-"
    if model_table is not None and not model_table.empty and "Model" in model_table.columns:
        metric_row = model_table[model_table["Model"] == best_model].copy()
        if metric_row.empty:
            metric_row = model_table.sort_values("RMSE", ascending=True).head(1).copy()
            if not metric_row.empty:
                best_model_text = str(metric_row.iloc[0]["Model"])
        if not metric_row.empty:
            if "RMSE" in metric_row.columns:
                rmse_text = f"{float(metric_row.iloc[0]['RMSE']):,.2f}"
            if "MAE" in metric_row.columns:
                mae_text = f"{float(metric_row.iloc[0]['MAE']):,.2f}"

    rmse_val = float(str(rmse_text).replace(",", "")) if rmse_text not in {"-", ""} else np.nan
    if np.isfinite(rmse_val) and rmse_val <= 0.0:
        why_best_text = "Best fit on validation period"
    elif np.isfinite(rmse_val):
        why_best_text = "Most accurate on validation period"
    else:
        why_best_text = "Best overall validation performance"

    k1, k2, k3 = st.columns(3)
    k1.metric("Selected Store", product if product else "All Stores")
    k2.metric("Best Model", best_model_text)
    k3.metric("Why Best", why_best_text)
    # Caption hidden in UI per product request.

    comparison = pd.DataFrame(
        {"Actual": test["sale_quantity"], "Predicted": prediction},
        index=test.index,
    )
    comparison["Error"] = comparison["Predicted"] - comparison["Actual"]
    # Validation date-range caption hidden in UI per product request.

    rmse = mean_squared_error(comparison["Actual"], comparison["Predicted"]) ** 0.5
    mae = mean_absolute_error(comparison["Actual"], comparison["Predicted"])
    bias = comparison["Error"].mean()
    error_kpis = {"rmse": float(rmse), "mae": float(mae), "bias": float(bias)}

    if show_error_kpis:
        k4, k5, k6 = st.columns(3)
        k4.metric("RMSE", f"{rmse:,.2f}")
        k5.metric("MAE", f"{mae:,.2f}")
        k6.metric("Forecast Bias", f"{bias:,.2f}")

    st.subheader("Best Model")
    st.caption("We compare multiple forecasting methods and show only the one that performed best for this store.")
    if rmse <= 0 and mae <= 0:
        reason_line = "Best match on the validation period with stable error behavior."
    else:
        reason_line = f"Most accurate on validation period, with MAE `{mae:,.2f}` and bias `{bias:,.2f}`."
    st.markdown(
        f"""
        **Selected Model:** `{best_model_text}`  
        **Why selected:** {reason_line}
        """
    )
    with st.expander("How this model was selected (simple process)"):
        st.markdown(
            """
            1. We used this retailer's past purchase history as input data.
            2. We kept the latest period aside and treated it as a check period.
            3. We tested multiple forecasting methods on that check period.
            4. We compared error scores and selected the method with the lowest RMSE.
            5. We also verified MAE and bias to confirm practical reliability.
            """
        )

    if likely_products is not None and not likely_products.empty:
        st.caption(
            "Likely products this retailer may buy in the next 30 days, based on recent buying behavior."
        )
        st.metric("Predicted Product Count", f"{len(likely_products):,}")
        show_cols = ["Product Name", "Forecast Qty", "Trend", "Confidence"]
        table = likely_products[show_cols].copy()
        table.index = range(1, len(table) + 1)
        _show_scrollable_table(table)

    fig, ax = plt.subplots(figsize=(11, 4))
    if future_dates is not None and future_prediction is not None and len(future_dates) > 0:
        fd = pd.to_datetime(future_dates, errors="coerce")
        fp = np.asarray(future_prediction, dtype=float)
        if len(fp) != len(fd):
            fp = np.resize(fp if len(fp) else np.array([0.0]), len(fd))
        ax.plot(comparison.index, comparison["Actual"], label="Actual (Recent)", color="#006D77", linewidth=2.2)
        ax.plot(fd, fp, label="Predicted (Future)", color="#EE9B00", linewidth=2.0)
    else:
        ax.plot(
            comparison.index,
            comparison["Actual"],
            label="Actual",
            color="#006D77",
            linewidth=2.2,
        )
        ax.plot(
            comparison.index,
            comparison["Predicted"],
            label="Predicted",
            color="#EE9B00",
            linewidth=2.0,
        )
        ax.fill_between(
            comparison.index,
            comparison["Actual"],
            comparison["Predicted"],
            color="#EE9B00",
            alpha=0.12,
        )
    ax.set_title("Actual vs Predicted Sales")
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%d-%m-%Y"))
    fig.autofmt_xdate()
    ax.grid(alpha=0.2, linestyle="--")
    ax.legend(frameon=False, loc="upper left")
    fig.tight_layout()
    st.pyplot(fig, use_container_width=True)
    return {
        "comparison": comparison,
        "rmse": rmse,
        "mae": mae,
        "bias": bias,
        "error_kpis": error_kpis,
        "best_model_text": best_model_text,
        "product": product,
    }
