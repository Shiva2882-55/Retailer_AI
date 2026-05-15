import numpy as np
import pandas as pd

def prepare_store_data(data, store_name):

    df = data[data["store_name"] == store_name].copy()

    # Use full dataset date span so each product model sees the complete business timeline.
    full_start = pd.to_datetime(data["date"], errors="coerce").min()
    full_end = pd.to_datetime(data["date"], errors="coerce").max()
    full_index = pd.date_range(full_start, full_end, freq="D")

    df = df.groupby("date").sum(numeric_only=True)
    df = df.sort_index().reindex(full_index).fillna(0)
    df.index.name = "date"

    # Time features
    df["time_idx"] = np.arange(len(df))
    df["weekday"] = df.index.weekday
    df["month"] = df.index.month
    df["weekofyear"] = df.index.isocalendar().week.astype(int)
    df["is_weekend"] = (df.index.weekday >= 5).astype(int)

    # Demand memory features
    df["lag_1"] = df["sale_quantity"].shift(1)
    df["lag_7"] = df["sale_quantity"].shift(7)
    df["rolling_mean_7"] = df["sale_quantity"].rolling(7).mean().shift(1)
    df["rolling_std_7"] = df["sale_quantity"].rolling(7).std().shift(1)
    df["rolling_mean_30"] = df["sale_quantity"].rolling(30).mean().shift(1)
    df = df.fillna(0)

    last_date = df.index.max()
    # Fixed one-month validation window for direct comparison with recent actuals.
    # Example: 27-01-2026 to 27-02-2026 when latest date is 27-02-2026.
    test_days = min(32, len(df))
    test_start = last_date - pd.Timedelta(days=test_days - 1)

    train = df[df.index < test_start]
    test = df[df.index >= test_start]

    # Safety fallback for very short histories.
    if train.empty:
        split_point = max(1, len(df) - 7)
        train = df.iloc[:split_point]
        test = df.iloc[split_point:]

    return df, train, test
