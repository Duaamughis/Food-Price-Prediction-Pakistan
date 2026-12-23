"""
models.py -- Stage 6-8: feature engineering, time-based split, training,
cross-validation, evaluation, baselines and forecasting.

Problem framing
  One POOLED model per algorithm predicts the price (PKR per standard unit) of a
  commodity in a city for week t, using only information known BEFORE week t.
  Pooling = all 5 cities x 29 commodities in one table, with city and commodity
  as categorical inputs. (35 weeks per series is too short for 145 separate models.)

Two target formulations are supported (see `target_mode`)
  "level"  : model predicts the price itself.
  "change" : model predicts price_t / price_(t-1) and the price is rebuilt as
             last_price * ratio. Tree and distance models cannot output values
             outside the range seen in training, so predicting the *ratio* lets
             them cope with prices that drift to new levels.

Leakage safeguards
  * every feature is built from shift(1) or older values;
  * the split is by DATE (last 20 % of weeks = test), never random;
  * hyper-parameters are chosen by expanding-window CV inside the training weeks only.
"""
from __future__ import annotations

import warnings
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

import config

NUM_FEATURES = ["lag_1", "lag_2", "lag_3", "roll_mean_3", "roll_std_3",
                "pct_change_1", "pct_change_2", "dev_from_mean", "month", "week_of_year"]
CAT_FEATURES = ["city", "item"]
MODEL_NAMES = ["Linear Regression", "Random Forest", "KNN Regressor"]
BASELINES = ["Naive (last week)", "3-week moving average"]


# ============================================================ feature build ==
def make_feature_row(history: list[float], date: pd.Timestamp, city: str, item: str) -> dict:
    """
    Features for ONE prediction from the last three prices (history[-1] = latest).
    Shared by training-table construction checks, forecasting and the manual
    what-if form, so all three use identical logic.
    """
    p1, p2, p3 = history[-1], history[-2], history[-3]
    roll = float(np.mean([p1, p2, p3]))
    return {"lag_1": p1, "lag_2": p2, "lag_3": p3, "roll_mean_3": roll,
            "roll_std_3": float(np.std([p1, p2, p3], ddof=1)),
            "pct_change_1": p1 / p2 - 1, "pct_change_2": p2 / p3 - 1,
            "dev_from_mean": p1 / roll - 1,
            "month": date.month, "week_of_year": int(date.isocalendar().week),
            "city": city, "item": item}


def build_model_frame(food: pd.DataFrame, cities: list[str] | None = None) -> pd.DataFrame:
    """Turn the cleaned long table into the supervised-learning table."""
    d = food.dropna(subset=["price_std"]).copy()
    if cities:
        d = d[d["city"].isin(cities)]
    d = d.sort_values(["city", "item", "date"])
    g = d.groupby(["city", "item"])["price_std"]
    d["target"] = d["price_std"]
    d["lag_1"], d["lag_2"], d["lag_3"] = g.shift(1), g.shift(2), g.shift(3)
    prev = pd.concat([d["lag_1"], d["lag_2"], d["lag_3"]], axis=1)
    d["roll_mean_3"] = prev.mean(axis=1)
    d["roll_std_3"] = prev.std(axis=1, ddof=1)
    d["pct_change_1"] = d["lag_1"] / d["lag_2"] - 1
    d["pct_change_2"] = d["lag_2"] / d["lag_3"] - 1
    d["dev_from_mean"] = d["lag_1"] / d["roll_mean_3"] - 1
    d["month"] = d["date"].dt.month
    d["week_of_year"] = d["date"].dt.isocalendar().week.astype(int)
    d = d.dropna(subset=["lag_1", "lag_2", "lag_3"])
    keep = ["date", "city", "item", "target"] + NUM_FEATURES
    return d[keep].reset_index(drop=True)


def time_split(frame: pd.DataFrame, test_fraction: float = config.TEST_FRACTION):
    """Chronological split on unique dates: earliest 80 % train, latest 20 % test."""
    dates = np.sort(frame["date"].unique())
    cut = int(round(len(dates) * (1 - test_fraction)))
    train_dates, test_dates = dates[:cut], dates[cut:]
    return (frame[frame["date"].isin(train_dates)].copy(),
            frame[frame["date"].isin(test_dates)].copy())


def cv_splits(train: pd.DataFrame, n_splits: int = config.CV_SPLITS):
    """
    Expanding-window time-series CV over unique training dates.
    fold k: train on the first k blocks of weeks, validate on block k+1.
    """
    dates = np.sort(train["date"].unique())
    block = len(dates) // (n_splits + 1)
    for k in range(1, n_splits + 1):
        tr = dates[: k * block]
        va = dates[k * block: (k + 1) * block] if k < n_splits else dates[k * block:]
        yield (train["date"].isin(tr).values, train["date"].isin(va).values)


# ================================================================== models ===
def make_pipeline(name: str, params: dict) -> Pipeline:
    pre = ColumnTransformer([
        ("num", StandardScaler(), NUM_FEATURES),
        ("cat", OneHotEncoder(handle_unknown="ignore"), CAT_FEATURES)])
    if name == "Linear Regression":
        est = LinearRegression(**params)
    elif name == "Random Forest":
        est = RandomForestRegressor(random_state=config.RANDOM_STATE, n_jobs=-1, **params)
    elif name == "KNN Regressor":
        est = KNeighborsRegressor(**params)
    else:
        raise ValueError(name)
    return Pipeline([("prep", pre), ("model", est)])


PARAM_GRIDS = {
    "Linear Regression": [{}],
    "Random Forest": [{"n_estimators": 100, "max_depth": d, "min_samples_leaf": l}
                      for d in (6, 12) for l in (1, 5)],
    "KNN Regressor": [{"n_neighbors": k, "weights": w}
                      for k in (5, 20, 40) for w in ("uniform", "distance")],
}


def _y(df: pd.DataFrame, mode: str) -> np.ndarray:
    return (df["target"] / df["lag_1"]).values if mode == "change" else df["target"].values


def _to_price(pred: np.ndarray, df: pd.DataFrame, mode: str) -> np.ndarray:
    return pred * df["lag_1"].values if mode == "change" else pred


# =============================================================== metrics =====
def regression_metrics(y_true, y_pred, lag1=None) -> dict:
    """MAE, RMSE, R2 (required) + MAPE and change-R2 (supplementary)."""
    y_true, y_pred = np.asarray(y_true, float), np.asarray(y_pred, float)
    out = {"MAE": mean_absolute_error(y_true, y_pred),
           "RMSE": float(np.sqrt(mean_squared_error(y_true, y_pred))),
           "R2": r2_score(y_true, y_pred),
           "MAPE_%": float(np.mean(np.abs((y_true - y_pred) / y_true)) * 100)}
    if lag1 is not None:
        # R2 of the week-on-week CHANGE: 0 = no better than "price stays the same"
        out["R2_change"] = r2_score(y_true - lag1, y_pred - lag1)
    return out


def baseline_predictions(df: pd.DataFrame) -> dict:
    return {"Naive (last week)": df["lag_1"].values, "3-week moving average": df["roll_mean_3"].values}


# ============================================================== experiment ===
@dataclass
class ExperimentResult:
    target_mode: str
    train: pd.DataFrame
    test: pd.DataFrame
    metrics: pd.DataFrame          # test-set metrics for models + baselines
    train_metrics: pd.DataFrame    # train-set metrics (overfitting check)
    cv_table: pd.DataFrame         # every hyper-parameter candidate and its CV score
    best_params: dict
    predictions: pd.DataFrame      # test rows with each model's prediction
    per_item: pd.DataFrame         # MAE / MAPE per commodity per model
    importance: pd.DataFrame       # permutation importance of the best RF
    fitted: dict = field(default_factory=dict)       # models trained on train only
    error_quantiles: dict = field(default_factory=dict)


def run_experiment(frame: pd.DataFrame, target_mode: str = "change",
                   n_splits: int = config.CV_SPLITS) -> ExperimentResult:
    warnings.filterwarnings("ignore")
    train, test = time_split(frame)
    train = train.sort_values("date").reset_index(drop=True)
    Xtr, Xte = train[NUM_FEATURES + CAT_FEATURES], test[NUM_FEATURES + CAT_FEATURES]
    ytr = _y(train, target_mode)
    folds = list(cv_splits(train, n_splits))

    # ---- hyper-parameter search with expanding-window CV (training weeks only)
    cv_rows, best, fitted = [], {}, {}
    for name in MODEL_NAMES:
        scores = []
        for params in PARAM_GRIDS[name]:
            fold_rmse = []
            for tr_idx, va_idx in folds:
                m = make_pipeline(name, params).fit(Xtr[tr_idx], ytr[tr_idx])
                pr = _to_price(m.predict(Xtr[va_idx]), train[va_idx], target_mode)
                fold_rmse.append(np.sqrt(mean_squared_error(train.loc[va_idx, "target"], pr)))
            scores.append((float(np.mean(fold_rmse)), params))
            cv_rows.append({"model": name, "params": str(params), "cv_rmse": np.mean(fold_rmse),
                            "cv_rmse_std": np.std(fold_rmse)})
        best[name] = min(scores, key=lambda t: t[0])[1]
        fitted[name] = make_pipeline(name, best[name]).fit(Xtr, ytr)

    # ---- evaluation on the untouched test weeks
    preds = test[["date", "city", "item", "target", "lag_1"]].copy()
    for name in MODEL_NAMES:
        preds[name] = _to_price(fitted[name].predict(Xte), test, target_mode)
    for name, p in baseline_predictions(test).items():
        preds[name] = p

    def table(df_rows, cols):
        rows = []
        for n in cols:
            m = regression_metrics(df_rows["target"], df_rows[n], df_rows["lag_1"])
            rows.append({"model": n, "type": "baseline" if n in BASELINES else "ML model", **m})
        return pd.DataFrame(rows)

    metrics = table(preds, MODEL_NAMES + BASELINES)
    trp = train[["date", "city", "item", "target", "lag_1"]].copy()
    for name in MODEL_NAMES:
        trp[name] = _to_price(fitted[name].predict(Xtr), train, target_mode)
    train_metrics = table(trp, MODEL_NAMES)

    per_item = []
    for n in MODEL_NAMES + BASELINES:
        t = preds.assign(ae=(preds["target"] - preds[n]).abs(),
                         ape=((preds["target"] - preds[n]).abs() / preds["target"] * 100))
        per_item.append(t.groupby("item")[["ae", "ape"]].mean().rename(
            columns={"ae": "MAE", "ape": "MAPE_%"}).assign(model=n).reset_index())
    per_item = pd.concat(per_item)

    rf = fitted["Random Forest"]
    pi = permutation_importance(rf, Xte, _y(test, target_mode), n_repeats=5,
                                random_state=config.RANDOM_STATE, n_jobs=-1)
    importance = (pd.DataFrame({"feature": NUM_FEATURES + CAT_FEATURES,
                                "importance": pi.importances_mean, "std": pi.importances_std})
                  .sort_values("importance", ascending=False).reset_index(drop=True))

    # relative-error quantiles on the test set -> approximate forecast bands
    eq = {}
    for n in MODEL_NAMES:
        rel = (preds["target"] - preds[n]) / preds[n]
        eq[n] = (float(rel.quantile(0.10)), float(rel.quantile(0.90)))

    return ExperimentResult(target_mode, train, test, metrics.round(4), train_metrics.round(4),
                            pd.DataFrame(cv_rows).round(4), best, preds, per_item.round(3),
                            importance.round(5), fitted, eq)


def pca_diagnostics(frame: pd.DataFrame) -> pd.DataFrame:
    """Explained variance of the numeric features (proposal: 'PCA if needed')."""
    from sklearn.decomposition import PCA
    X = StandardScaler().fit_transform(frame[NUM_FEATURES])
    p = PCA().fit(X)
    return pd.DataFrame({"component": [f"PC{i+1}" for i in range(len(NUM_FEATURES))],
                         "explained_variance_%": p.explained_variance_ratio_ * 100,
                         "cumulative_%": np.cumsum(p.explained_variance_ratio_) * 100}).round(2)


# ============================================================= forecasting ===
def refit_on_all(frame: pd.DataFrame, res: ExperimentResult) -> dict:
    """Refit each model (best params) on ALL available weeks for real forecasting."""
    X, y = frame[NUM_FEATURES + CAT_FEATURES], _y(frame, res.target_mode)
    return {n: make_pipeline(n, res.best_params[n]).fit(X, y) for n in MODEL_NAMES}


def _predict_row(model, row: dict, mode: str) -> float:
    X = pd.DataFrame([row])[NUM_FEATURES + CAT_FEATURES]
    p = float(model.predict(X)[0])
    return p * row["lag_1"] if mode == "change" else p


def forecast_series(food: pd.DataFrame, models: dict, res: ExperimentResult, city: str,
                    item: str, horizon: int = 4, model_name: str = "Random Forest",
                    step_days: int = 7) -> pd.DataFrame:
    """Recursive multi-week forecast from the latest observed prices."""
    s = (food[(food["city"] == city) & (food["item"] == item)]
         .dropna(subset=["price_std"]).sort_values("date"))
    if len(s) < config.MIN_HISTORY:
        raise ValueError("Not enough history for this city/commodity.")
    hist = s["price_std"].tolist()
    date = s["date"].iloc[-1]
    lo, hi = res.error_quantiles[model_name]
    rows = []
    for h in range(1, horizon + 1):
        date = date + pd.Timedelta(days=step_days)
        p = _predict_row(models[model_name], make_feature_row(hist, date, city, item), res.target_mode)
        rows.append({"date": date, "horizon_weeks": h, "forecast": p,
                     "low_80": p * (1 + lo), "high_80": p * (1 + hi)})
        hist.append(p)
    return pd.DataFrame(rows)


def predict_manual(models: dict, res: ExperimentResult, model_name: str, city: str, item: str,
                   p_last: float, p_prev: float, p_prev2: float, date: pd.Timestamp) -> dict:
    """What-if prediction from three user-typed weekly prices (oldest -> newest)."""
    for v in (p_last, p_prev, p_prev2):
        if not (v > 0):
            raise ValueError("Prices must be positive numbers.")
    row = make_feature_row([p_prev2, p_prev, p_last], date, city, item)
    p = _predict_row(models[model_name], row, res.target_mode)
    lo, hi = res.error_quantiles[model_name]
    return {"prediction": p, "low_80": p * (1 + lo), "high_80": p * (1 + hi), "features": row}
