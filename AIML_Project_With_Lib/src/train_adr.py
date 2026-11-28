"""
Training and evaluation for Room Rate (ADR) Regression models.
Models:
1. Median Baseline
2. Simple Linear Regression (lead_time only)
3. Multiple Linear Regression (all features)
4. Polynomial Regression (degrees 2 and 3 on continuous numeric features)
"""
import time
import joblib
import json
import numpy as np
import pandas as pd
from typing import Dict, Any, List
from sklearn.linear_model import LinearRegression
from sklearn.dummy import DummyRegressor
from sklearn.metrics import mean_absolute_error, root_mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler

from src.config import (
    MODELS_DIR,
    SPLITS_PATH,
    TARGET_REGRESSION,
    ENGINEERED_NUMERIC_FEATURES,
    CSV_PATH,
)
from src.features import BookingFeatureTransformer, engineer_features
from src.pipeline import (
    build_feature_preprocessor,
    build_polynomial_preprocessor,
    create_full_pipeline,
)

def evaluate_predictions(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    return {
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "rmse": float(root_mean_squared_error(y_true, y_pred)),
        "r2": float(r2_score(y_true, y_pred)),
    }

def measure_sample_latency_ms(pipeline: Any, sample_record: pd.DataFrame, n_runs: int = 50) -> float:
    # Warm-up
    pipeline.predict(sample_record)
    times = []
    for _ in range(n_runs):
        t0 = time.perf_counter()
        pipeline.predict(sample_record)
        times.append((time.perf_counter() - t0) * 1000.0)
    return float(np.mean(times))

def train_and_eval_adr(df: pd.DataFrame, splits: Dict[str, Any]) -> Dict[str, Any]:
    """
    Executes cross-validation and holdout evaluation for ADR regression models.
    """
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    reg_task = splits["regression_task"]
    train_ids = set(reg_task["train_row_ids"])
    test_ids = set(reg_task["test_row_ids"])

    train_df = df[df["stable_row_id"].isin(train_ids)].copy()
    test_df = df[df["stable_row_id"].isin(test_ids)].copy()

    y_train = train_df[TARGET_REGRESSION].values
    y_test = test_df[TARGET_REGRESSION].values

    sample_booking = test_df.head(1).copy()
    results = {}
    actual_vs_pred_chart = {}

    # Sample test subset for chart visualization (e.g. 300 points)
    chart_sample_idx = np.random.RandomState(42).choice(len(test_df), size=min(300, len(test_df)), replace=False)
    y_test_chart = y_test[chart_sample_idx].tolist()

    # ==========================================
    # 0. Median Baseline
    # ==========================================
    t0 = time.perf_counter()
    baseline_model = create_full_pipeline(
        build_feature_preprocessor(scale_numeric=False),
        DummyRegressor(strategy="median")
    )
    baseline_model.fit(train_df, y_train)
    fit_time = time.perf_counter() - t0
    y_pred_baseline = baseline_model.predict(test_df)
    baseline_metrics = evaluate_predictions(y_test, y_pred_baseline)
    baseline_latency = measure_sample_latency_ms(baseline_model, sample_booking)

    # 5-fold CV for baseline
    cv_maes = []
    for fold in reg_task["folds"]:
        f_tr_ids = set(fold["train_row_ids"])
        f_val_ids = set(fold["val_row_ids"])
        f_tr = train_df[train_df["stable_row_id"].isin(f_tr_ids)]
        f_val = train_df[train_df["stable_row_id"].isin(f_val_ids)]
        dummy = DummyRegressor(strategy="median").fit(f_tr, f_tr[TARGET_REGRESSION].values)
        val_pred = dummy.predict(f_val)
        cv_maes.append(mean_absolute_error(f_val[TARGET_REGRESSION].values, val_pred))

    joblib.dump(baseline_model, MODELS_DIR / "adr_median_baseline.joblib")
    results["adr_median_baseline"] = {
        "model_name": "Median Baseline",
        "task": "regression",
        "training_row_count": len(train_df),
        "chosen_parameters": {"strategy": "median"},
        "cv_mae_mean": float(np.mean(cv_maes)),
        "cv_mae_std": float(np.std(cv_maes)),
        "holdout_metrics": baseline_metrics,
        "training_time_sec": round(fit_time, 4),
        "prediction_latency_ms": round(baseline_latency, 3),
        "description": "Predicts training-set median ADR ($94.00) for all bookings.",
        "strengths": "Trivial computational cost; immune to outliers.",
        "limitations": "Zero explanatory or predictive discrimination (R² = ~0).",
    }

    # ==========================================
    # 1. Simple Linear Regression (lead_time only)
    # ==========================================
    # Lead-time only preprocessor
    simple_preprocessor = ColumnTransformer(
        transformers=[
            ("lead_num", Pipeline([
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler())
            ]), ["lead_time"])
        ],
        remainder="drop"
    )
    simple_pipeline = Pipeline([
        ("engineer", BookingFeatureTransformer()),
        ("preprocess", simple_preprocessor),
        ("regressor", LinearRegression())
    ])

    # 5-Fold CV
    cv_maes = []
    for fold in reg_task["folds"]:
        f_tr_ids = set(fold["train_row_ids"])
        f_val_ids = set(fold["val_row_ids"])
        f_tr = train_df[train_df["stable_row_id"].isin(f_tr_ids)]
        f_val = train_df[train_df["stable_row_id"].isin(f_val_ids)]
        p_fold = Pipeline([
            ("engineer", BookingFeatureTransformer()),
            ("preprocess", ColumnTransformer(
                transformers=[("lead_num", Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())]), ["lead_time"])],
                remainder="drop"
            )),
            ("regressor", LinearRegression())
        ])
        p_fold.fit(f_tr, f_tr[TARGET_REGRESSION].values)
        cv_maes.append(mean_absolute_error(f_val[TARGET_REGRESSION].values, p_fold.predict(f_val)))

    t0 = time.perf_counter()
    simple_pipeline.fit(train_df, y_train)
    fit_time = time.perf_counter() - t0
    y_pred_simple = simple_pipeline.predict(test_df)
    simple_metrics = evaluate_predictions(y_test, y_pred_simple)
    simple_latency = measure_sample_latency_ms(simple_pipeline, sample_booking)

    joblib.dump(simple_pipeline, MODELS_DIR / "simple_linear_regression.joblib")
    actual_vs_pred_chart["Simple Linear Regression"] = y_pred_simple[chart_sample_idx].tolist()

    results["simple_linear_regression"] = {
        "model_name": "Simple Linear Regression (lead_time only)",
        "task": "regression",
        "features_used": ["lead_time"],
        "training_row_count": len(train_df),
        "chosen_parameters": {"fit_intercept": True, "tuning_grid": "None (Closed-form OLS analytical solution)"},
        "no_tuning_grid_explanation": (
            "Ordinary Least Squares (OLS) has an exact, closed-form analytical solution: beta = (X^T X)^(-1) X^T y. "
            "Because there is no regularization penalty (lambda/C), there are no continuous hyperparameters to tune."
        ),
        "cv_mae_mean": float(np.mean(cv_maes)),
        "cv_mae_std": float(np.std(cv_maes)),
        "holdout_metrics": simple_metrics,
        "training_time_sec": round(fit_time, 4),
        "prediction_latency_ms": round(simple_latency, 3),
        "strengths": "Highly interpretable; single-coefficient slope relating lead time to rate.",
        "limitations": "Underfits heavily because ADR depends strongly on room type, seasonality, and party size.",
    }

    # ==========================================
    # 2. Multiple Linear Regression (all features)
    # ==========================================
    multiple_preprocessor = build_feature_preprocessor(scale_numeric=True)
    multiple_pipeline = create_full_pipeline(multiple_preprocessor, LinearRegression())

    cv_maes = []
    for fold in reg_task["folds"]:
        f_tr_ids = set(fold["train_row_ids"])
        f_val_ids = set(fold["val_row_ids"])
        f_tr = train_df[train_df["stable_row_id"].isin(f_tr_ids)]
        f_val = train_df[train_df["stable_row_id"].isin(f_val_ids)]
        p_fold = create_full_pipeline(build_feature_preprocessor(scale_numeric=True), LinearRegression())
        p_fold.fit(f_tr, f_tr[TARGET_REGRESSION].values)
        cv_maes.append(mean_absolute_error(f_val[TARGET_REGRESSION].values, p_fold.predict(f_val)))

    t0 = time.perf_counter()
    multiple_pipeline.fit(train_df, y_train)
    fit_time = time.perf_counter() - t0
    y_pred_multiple = multiple_pipeline.predict(test_df)
    multiple_metrics = evaluate_predictions(y_test, y_pred_multiple)
    multiple_latency = measure_sample_latency_ms(multiple_pipeline, sample_booking)

    joblib.dump(multiple_pipeline, MODELS_DIR / "multiple_linear_regression.joblib")
    actual_vs_pred_chart["Multiple Linear Regression"] = y_pred_multiple[chart_sample_idx].tolist()

    results["multiple_linear_regression"] = {
        "model_name": "Multiple Linear Regression",
        "task": "regression",
        "features_used": "All allowlisted features (numeric + one-hot categoricals + binary flag)",
        "training_row_count": len(train_df),
        "chosen_parameters": {"fit_intercept": True, "tuning_grid": "None (Closed-form OLS analytical solution)"},
        "no_tuning_grid_explanation": (
            "Standard Multiple Linear Regression minimizes the unregularized residual sum of squares via the normal equations "
            "or singular value decomposition (SVD). Since there is no hyperparameter controlling model complexity, "
            "it does not require a tuning search grid."
        ),
        "cv_mae_mean": float(np.mean(cv_maes)),
        "cv_mae_std": float(np.std(cv_maes)),
        "holdout_metrics": multiple_metrics,
        "training_time_sec": round(fit_time, 4),
        "prediction_latency_ms": round(multiple_latency, 3),
        "strengths": "Fast training; accounts for additive contributions of season, room type, and party size.",
        "limitations": "Cannot capture non-linear interactions or quadratic seasonal surges without explicit basis expansions.",
    }

    # ==========================================
    # 3. Polynomial Regression (Degrees 2 and 3)
    # ==========================================
    # Degree selection on continuous numeric features via mean CV MAE
    deg_cv_results = {}
    for deg in [2, 3]:
        deg_maes = []
        for fold in reg_task["folds"]:
            f_tr_ids = set(fold["train_row_ids"])
            f_val_ids = set(fold["val_row_ids"])
            f_tr = train_df[train_df["stable_row_id"].isin(f_tr_ids)]
            f_val = train_df[train_df["stable_row_id"].isin(f_val_ids)]
            p_fold = create_full_pipeline(build_polynomial_preprocessor(degree=deg), LinearRegression())
            p_fold.fit(f_tr, f_tr[TARGET_REGRESSION].values)
            deg_maes.append(mean_absolute_error(f_val[TARGET_REGRESSION].values, p_fold.predict(f_val)))
        deg_cv_results[deg] = {
            "mean_mae": float(np.mean(deg_maes)),
            "std_mae": float(np.std(deg_maes)),
        }

    best_deg = min(deg_cv_results.keys(), key=lambda d: deg_cv_results[d]["mean_mae"])
    poly_preprocessor = build_polynomial_preprocessor(degree=best_deg)
    poly_pipeline = create_full_pipeline(poly_preprocessor, LinearRegression())

    t0 = time.perf_counter()
    poly_pipeline.fit(train_df, y_train)
    fit_time = time.perf_counter() - t0
    y_pred_poly = poly_pipeline.predict(test_df)
    poly_metrics = evaluate_predictions(y_test, y_pred_poly)
    poly_latency = measure_sample_latency_ms(poly_pipeline, sample_booking)

    joblib.dump(poly_pipeline, MODELS_DIR / "polynomial_regression.joblib")
    actual_vs_pred_chart["Polynomial Regression"] = y_pred_poly[chart_sample_idx].tolist()

    results["polynomial_regression"] = {
        "model_name": f"Polynomial Regression (Degree {best_deg})",
        "task": "regression",
        "features_used": "Polynomial terms (deg 2 & 3) on continuous numeric features, kept one-hot & binary separate",
        "training_row_count": len(train_df),
        "degree_comparison": deg_cv_results,
        "chosen_parameters": {"degree": best_deg, "include_bias": False, "selection_metric": "mean_cv_mae"},
        "cv_mae_mean": deg_cv_results[best_deg]["mean_mae"],
        "cv_mae_std": deg_cv_results[best_deg]["std_mae"],
        "holdout_metrics": poly_metrics,
        "training_time_sec": round(fit_time, 4),
        "prediction_latency_ms": round(poly_latency, 3),
        "strengths": "Captures non-linear curves in lead time and seasonal trigonometric interactions without blowing up dimensionality.",
        "limitations": "High degree polynomials can oscillate at distribution boundaries (Runge phenomenon); degree 2 is preferred for stability.",
    }

    chart_payload = {
        "actual_adr": y_test_chart,
        "predictions": actual_vs_pred_chart
    }

    return results, chart_payload
