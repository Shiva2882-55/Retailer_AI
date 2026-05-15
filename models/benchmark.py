import warnings

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import (
    AdaBoostRegressor,
    BaggingRegressor,
    ExtraTreesRegressor,
    GradientBoostingRegressor,
    HistGradientBoostingRegressor,
    RandomForestRegressor,
    StackingRegressor,
)
from sklearn.linear_model import (
    BayesianRidge,
    ElasticNet,
    HuberRegressor,
    Lasso,
    LinearRegression,
    PassiveAggressiveRegressor,
    Ridge,
)
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.neighbors import KNeighborsRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR
from sklearn.tree import DecisionTreeRegressor


FEATURES = [
    "time_idx",
    "weekday",
    "month",
    "weekofyear",
    "is_weekend",
    "lag_1",
    "lag_7",
    "rolling_mean_7",
    "rolling_std_7",
    "rolling_mean_30",
]


def _safe_clip(pred):
    pred = np.asarray(pred, dtype=float)
    pred = np.where(np.isfinite(pred), pred, 0.0)
    return np.maximum(pred, 0.0)


def _evaluate(y_true, pred):
    rmse = np.sqrt(mean_squared_error(y_true, pred))
    mae = mean_absolute_error(y_true, pred)
    r2 = r2_score(y_true, pred) if len(y_true) > 1 else 0.0
    return rmse, mae, r2


def _add_result(results, predictions, name, y_true, pred):
    pred = _safe_clip(pred)
    rmse, mae, r2 = _evaluate(y_true, pred)
    results.append([name, rmse, mae, r2])
    predictions[name] = pred


def _run_sklearn_models(X_train, y_train, X_test, y_test, models, results, predictions):
    for name, model in models.items():
        try:
            fitted = clone(model)
            fitted.fit(X_train, y_train)
            pred = fitted.predict(X_test)
            _add_result(results, predictions, name, y_test, pred)
        except Exception:
            continue


def _run_classical_baselines(y_train, y_test, results, predictions):
    horizon = len(y_test)
    if horizon == 0:
        return

    last_value = float(y_train.iloc[-1]) if len(y_train) else 0.0
    _add_result(
        results,
        predictions,
        "Naive Last",
        y_test,
        np.full(horizon, last_value),
    )

    seasonal_period = 7
    if len(y_train) >= seasonal_period:
        season = y_train.iloc[-seasonal_period:].to_numpy(dtype=float)
        seasonal_pred = np.resize(season, horizon)
    else:
        seasonal_pred = np.full(horizon, last_value)
    _add_result(results, predictions, "Seasonal Naive (7)", y_test, seasonal_pred)

    moving_avg = float(y_train.tail(min(7, len(y_train))).mean()) if len(y_train) else 0.0
    _add_result(
        results,
        predictions,
        "Moving Average (7)",
        y_test,
        np.full(horizon, moving_avg),
    )

    if len(y_train) >= 2:
        drift = (float(y_train.iloc[-1]) - float(y_train.iloc[0])) / max(len(y_train) - 1, 1)
        drift_pred = np.array([float(y_train.iloc[-1]) + drift * (i + 1) for i in range(horizon)])
    else:
        drift_pred = np.full(horizon, last_value)
    _add_result(results, predictions, "Drift Trend", y_test, drift_pred)


def _run_statsmodels(y_train, y_test, results, predictions):
    horizon = len(y_test)
    if horizon == 0:
        return

    try:
        from statsmodels.tsa.api import ExponentialSmoothing, Holt
        from statsmodels.tsa.arima.model import ARIMA
        from statsmodels.tsa.statespace.sarimax import SARIMAX
    except Exception:
        return

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            arima = ARIMA(y_train, order=(1, 1, 1)).fit()
            arima_pred = arima.forecast(steps=horizon)
            _add_result(results, predictions, "ARIMA(1,1,1)", y_test, arima_pred)
        except Exception:
            pass

        try:
            sarima = SARIMAX(
                y_train,
                order=(1, 1, 1),
                seasonal_order=(1, 0, 1, 7),
                enforce_stationarity=False,
                enforce_invertibility=False,
            ).fit(disp=False)
            sarima_pred = sarima.forecast(steps=horizon)
            _add_result(results, predictions, "SARIMA(1,1,1)x(1,0,1,7)", y_test, sarima_pred)
        except Exception:
            pass

        try:
            holt = Holt(y_train).fit(optimized=True)
            holt_pred = holt.forecast(horizon)
            _add_result(results, predictions, "Holt Linear", y_test, holt_pred)
        except Exception:
            pass

        try:
            seasonal_periods = 7 if len(y_train) >= 14 else max(2, min(4, len(y_train) // 2))
            hw = ExponentialSmoothing(
                y_train,
                trend="add",
                seasonal="add",
                seasonal_periods=seasonal_periods,
            ).fit(optimized=True)
            hw_pred = hw.forecast(horizon)
            _add_result(results, predictions, "Holt-Winters", y_test, hw_pred)
        except Exception:
            pass


def _run_prophet(train_index, y_train, test_index, y_test, results, predictions):
    try:
        from prophet import Prophet
    except Exception:
        return

    try:
        df_train = pd.DataFrame({"ds": pd.to_datetime(train_index), "y": y_train.values})
        model = Prophet(daily_seasonality=False, weekly_seasonality=True, yearly_seasonality=True)
        model.fit(df_train)
        future = pd.DataFrame({"ds": pd.to_datetime(test_index)})
        forecast = model.predict(future)
        pred = forecast["yhat"].to_numpy()
        _add_result(results, predictions, "Prophet", y_test, pred)
    except Exception:
        return


def _run_ensembles(X_train, y_train, X_test, y_test, results, predictions):
    base_estimators = [
        ("rf", RandomForestRegressor(random_state=42, n_estimators=150)),
        ("gb", GradientBoostingRegressor(random_state=42)),
        ("ridge", make_pipeline(StandardScaler(), Ridge(alpha=1.0))),
    ]

    try:
        stack = StackingRegressor(
            estimators=base_estimators,
            final_estimator=Ridge(alpha=0.5),
            passthrough=True,
            cv=3,
        )
        stack.fit(X_train, y_train)
        stack_pred = stack.predict(X_test)
        _add_result(results, predictions, "Stacking Ensemble", y_test, stack_pred)
    except Exception:
        pass

    ranked = sorted(results, key=lambda x: x[1])[:3]
    top_names = [row[0] for row in ranked if row[0] in predictions]
    if len(top_names) >= 2:
        top_preds = np.vstack([predictions[name] for name in top_names])

        blend_mean = np.mean(top_preds, axis=0)
        _add_result(results, predictions, "Blend Mean (Top 3)", y_test, blend_mean)

        inv_rmse = np.array([1.0 / max(row[1], 1e-6) for row in ranked[: len(top_names)]], dtype=float)
        weights = inv_rmse / inv_rmse.sum()
        blend_weighted = np.average(top_preds, axis=0, weights=weights)
        _add_result(results, predictions, "Blend Weighted (Top 3)", y_test, blend_weighted)

        blend_median = np.median(top_preds, axis=0)
        _add_result(results, predictions, "Blend Median (Top 3)", y_test, blend_median)


def run_models(train, test):
    X_train = train[FEATURES]
    X_test = test[FEATURES]
    y_train = train["sale_quantity"]
    y_test = test["sale_quantity"]

    if len(test) == 0:
        empty = pd.DataFrame([["Naive Last", 0.0, 0.0, 1.0]], columns=["Model", "RMSE", "MAE", "R2"])
        return empty, "Naive Last", np.array([])

    knn_neighbors = max(1, min(7, len(train)))
    base_models = {
        "Linear": LinearRegression(),
        "Ridge": make_pipeline(StandardScaler(), Ridge(alpha=1.0)),
        "Lasso": make_pipeline(StandardScaler(), Lasso(alpha=0.01, max_iter=5000)),
        "ElasticNet": make_pipeline(StandardScaler(), ElasticNet(alpha=0.01, l1_ratio=0.5, max_iter=5000)),
        "Bayesian Ridge": make_pipeline(StandardScaler(), BayesianRidge()),
        "Huber": make_pipeline(StandardScaler(), HuberRegressor()),
        "Passive Aggressive": make_pipeline(StandardScaler(), PassiveAggressiveRegressor(random_state=42, max_iter=1000)),
        "KNN": make_pipeline(StandardScaler(), KNeighborsRegressor(n_neighbors=knn_neighbors)),
        "SVR (RBF)": make_pipeline(StandardScaler(), SVR(C=10.0, epsilon=0.1)),
        "Decision Tree": DecisionTreeRegressor(random_state=42),
        "Random Forest": RandomForestRegressor(random_state=42, n_estimators=300),
        "Extra Trees": ExtraTreesRegressor(random_state=42, n_estimators=300),
        "Gradient Boosting": GradientBoostingRegressor(random_state=42),
        "AdaBoost": AdaBoostRegressor(random_state=42, n_estimators=300),
        "Bagging": BaggingRegressor(random_state=42, n_estimators=200),
        "HistGradientBoosting": HistGradientBoostingRegressor(random_state=42),
        "MLP Regressor": make_pipeline(
            StandardScaler(),
            MLPRegressor(hidden_layer_sizes=(64, 32), random_state=42, max_iter=2000),
        ),
    }

    # Optional XGBoost model.
    try:
        from xgboost import XGBRegressor

        base_models["XGBoost"] = XGBRegressor(
            n_estimators=500,
            learning_rate=0.03,
            max_depth=6,
            subsample=0.9,
            colsample_bytree=0.9,
            objective="reg:squarederror",
            random_state=42,
            n_jobs=1,
        )
    except Exception:
        pass

    results = []
    predictions = {}

    _run_sklearn_models(X_train, y_train, X_test, y_test, base_models, results, predictions)
    _run_classical_baselines(y_train, y_test, results, predictions)
    _run_statsmodels(y_train, y_test, results, predictions)
    _run_prophet(train.index, y_train, test.index, y_test, results, predictions)
    _run_ensembles(X_train, y_train, X_test, y_test, results, predictions)

    if len(results) == 0:
        naive_pred = np.full(len(y_test), float(y_train.mean()) if len(y_train) else 0.0)
        rmse, mae, r2 = _evaluate(y_test, naive_pred)
        result_df = pd.DataFrame([["Naive Mean", rmse, mae, r2]], columns=["Model", "RMSE", "MAE", "R2"])
        return result_df, "Naive Mean", naive_pred

    result_df = pd.DataFrame(results, columns=["Model", "RMSE", "MAE", "R2"])
    result_df = result_df.sort_values("RMSE").drop_duplicates(subset=["Model"]).reset_index(drop=True)

    best_model = result_df.iloc[0]["Model"]
    best_pred = predictions[best_model]
    return result_df, best_model, best_pred
