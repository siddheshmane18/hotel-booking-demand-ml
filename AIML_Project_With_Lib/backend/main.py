"""
FastAPI Application for Hotel Booking Demand ML System.
Loads trained models, pipelines, and evaluation metrics once at startup.
Exposes health, metrics, static charts, and live inference endpoints.
"""
import os
import sys
import json
import joblib
from pathlib import Path
from datetime import datetime
from contextlib import asynccontextmanager
from typing import Dict, Any

from fastapi import FastAPI, HTTPException, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
import pandas as pd
import numpy as np

# Ensure project root is on sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.config import (
    MODELS_DIR,
    METRICS_PATH,
    CHART_DATA_PATH,
    EDA_STATS_PATH,
    EDA_DIR,
    CSV_PATH,
)
from src.features import engineer_features
from backend.schemas import (
    BookingInput,
    ModelRatePrediction,
    ADRPredictionResponse,
    ModelCancellationPrediction,
    CancellationPredictionResponse,
    SegmentPredictionResponse,
    UnifiedPredictionResponse,
    HealthResponse,
)

# Global artifacts repository loaded during startup lifespan
MODELS: Dict[str, Any] = {}
METRICS_DATA: Dict[str, Any] = {}
CHART_DATA: Dict[str, Any] = {}
EDA_STATS: Dict[str, Any] = {}
APP_METADATA: Dict[str, Any] = {
    "model_version": "1.0.0",
    "dataset_fingerprint": None,
    "artifacts_loaded": False,
}

@asynccontextmanager
async def lifespan(app: FastAPI):
    # Startup phase
    print("[FastAPI Startup] Loading machine learning artifacts and pipelines...")
    try:
        if METRICS_PATH.exists():
            with open(METRICS_PATH, "r") as f:
                METRICS_DATA.update(json.load(f))
            APP_METADATA["dataset_fingerprint"] = METRICS_DATA.get("metadata", {}).get("dataset_fingerprint_sha256")
            APP_METADATA["model_version"] = METRICS_DATA.get("metadata", {}).get("model_version", "1.0.0")

        if CHART_DATA_PATH.exists():
            with open(CHART_DATA_PATH, "r") as f:
                CHART_DATA.update(json.load(f))

        if EDA_STATS_PATH.exists():
            with open(EDA_STATS_PATH, "r") as f:
                EDA_STATS.update(json.load(f))

        model_files = {
            "adr_baseline": "adr_median_baseline.joblib",
            "simple_linear": "simple_linear_regression.joblib",
            "multiple_linear": "multiple_linear_regression.joblib",
            "polynomial": "polynomial_regression.joblib",
            "clf_baseline": "cancellation_majority_baseline.joblib",
            "logistic_regression": "logistic_regression.joblib",
            "knn": "knn.joblib",
            "gaussian_nb": "gaussian_nb.joblib",
            "decision_tree": "decision_tree.joblib",
            "random_forest": "random_forest.joblib",
            "linear_svm": "linear_svm.joblib",
            "kmeans": "kmeans_clustering.joblib",
        }

        for key, fname in model_files.items():
            fpath = MODELS_DIR / fname
            if fpath.exists():
                MODELS[key] = joblib.load(fpath)
                print(f"  Loaded model pipeline: {key} ({fname})")
            else:
                print(f"  [Warning] Model file not yet found: {fpath}")

        APP_METADATA["artifacts_loaded"] = len(MODELS) >= 10
        print(f"[FastAPI Startup] Ready. Loaded {len(MODELS)} models. Artifacts loaded: {APP_METADATA['artifacts_loaded']}")
    except Exception as e:
        print(f"[FastAPI Startup Error] Error loading artifacts: {e}")
        APP_METADATA["artifacts_loaded"] = False

    yield
    # Shutdown phase
    MODELS.clear()
    print("[FastAPI Shutdown] Cleaned up model resources.")


app = FastAPI(
    title="Hotel Booking Demand ML System",
    description="Full AIML practical exam backend providing ADR regression, cancellation risk classification, and booking segmentation.",
    version="1.0.0",
    lifespan=lifespan
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

def check_artifacts_ready():
    if not APP_METADATA["artifacts_loaded"] or len(MODELS) == 0:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=(
                "ML model artifacts are currently unavailable or training is still running. "
                "Please run `python src/train_all.py` first to generate models and metrics."
            )
        )

@app.get("/api/health", response_model=HealthResponse)
def get_health():
    is_healthy = APP_METADATA["artifacts_loaded"] and len(MODELS) >= 10
    return HealthResponse(
        status="healthy" if is_healthy else "degraded",
        artifacts_loaded=APP_METADATA["artifacts_loaded"],
        model_version=APP_METADATA["model_version"],
        dataset_fingerprint=APP_METADATA["dataset_fingerprint"],
        loaded_models=list(MODELS.keys()),
        timestamp=datetime.now().isoformat()
    )

@app.get("/api/metrics")
def get_metrics():
    if not METRICS_DATA:
        if METRICS_PATH.exists():
            with open(METRICS_PATH, "r") as f:
                METRICS_DATA.update(json.load(f))
        else:
            raise HTTPException(status_code=404, detail="metrics.json not found. Run training first.")
    return METRICS_DATA

@app.get("/api/chart-data")
def get_chart_data():
    if not CHART_DATA:
        if CHART_DATA_PATH.exists():
            with open(CHART_DATA_PATH, "r") as f:
                CHART_DATA.update(json.load(f))
        else:
            raise HTTPException(status_code=404, detail="chart_data.json not found. Run training first.")
    return CHART_DATA

@app.get("/api/eda-stats")
def get_eda_stats():
    if not EDA_STATS:
        if EDA_STATS_PATH.exists():
            with open(EDA_STATS_PATH, "r") as f:
                EDA_STATS.update(json.load(f))
        else:
            raise HTTPException(status_code=404, detail="eda_stats.json not found. Run training first.")
    return EDA_STATS

@app.get("/api/eda-plots/{plot_name}")
def get_eda_plot(plot_name: str):
    valid_names = {
        "lead_time_histogram": "lead_time_histogram.png",
        "adr_box_by_hotel": "adr_box_by_hotel.png",
        "cancellation_rate_by_channel": "cancellation_rate_by_channel.png",
        "monthly_median_adr_by_hotel": "monthly_median_adr_by_hotel.png",
        "lead_time_vs_adr_scatter": "lead_time_vs_adr_scatter.png",
        "booking_segments_2d": "booking_segments_2d.png",
    }
    fname = valid_names.get(plot_name.replace(".png", ""))
    if not fname:
        raise HTTPException(status_code=404, detail=f"Plot '{plot_name}' not found. Available: {list(valid_names.keys())}")
    path = EDA_DIR / fname
    if not path.exists():
        raise HTTPException(status_code=404, detail=f"Plot file {fname} has not been generated yet.")
    return FileResponse(path, media_type="image/png")

@app.post("/api/predict/adr", response_model=ADRPredictionResponse)
def predict_adr(booking: BookingInput):
    check_artifacts_ready()
    df = pd.DataFrame([booking.model_dump()])

    preds = []
    # 1. Simple Linear
    pred_simple = float(MODELS["simple_linear"].predict(df)[0])
    preds.append(ModelRatePrediction(
        model_id="simple_linear_regression",
        model_name="Simple Linear Regression (lead_time)",
        predicted_adr=round(max(0.0, pred_simple), 2),
        description="Univariate baseline estimating rate purely from booking horizon."
    ))

    # 2. Multiple Linear
    pred_multi = float(MODELS["multiple_linear"].predict(df)[0])
    preds.append(ModelRatePrediction(
        model_id="multiple_linear_regression",
        model_name="Multiple Linear Regression",
        predicted_adr=round(max(0.0, pred_multi), 2),
        description="Linear additive rate model over all allowlisted booking features."
    ))

    # 3. Polynomial
    pred_poly = float(MODELS["polynomial"].predict(df)[0])
    preds.append(ModelRatePrediction(
        model_id="polynomial_regression",
        model_name="Polynomial Regression (Degree 2)",
        predicted_adr=round(max(0.0, pred_poly), 2),
        description="Captures non-linear lead time curvature and seasonal interactions."
    ))

    baseline_pred = float(MODELS["adr_baseline"].predict(df)[0]) if "adr_baseline" in MODELS else 94.0

    return ADRPredictionResponse(
        predictions=preds,
        baseline_median_adr=round(baseline_pred, 2)
    )

@app.post("/api/predict/cancellation", response_model=CancellationPredictionResponse)
def predict_cancellation(booking: BookingInput):
    check_artifacts_ready()
    df = pd.DataFrame([booking.model_dump()])

    model_configs = [
        ("logistic_regression", "Logistic Regression", False),
        ("knn", "K-Nearest Neighbors (KNN)", False),
        ("gaussian_nb", "Gaussian Naive Bayes", False),
        ("decision_tree", "Decision Tree Classifier", False),
        ("random_forest", "Random Forest Classifier", False),
        ("linear_svm", "Linear Support Vector Machine", True),
    ]

    preds = []
    for mid, mname, is_svm in model_configs:
        model = MODELS.get(mid)
        if model is None:
            continue

        raw_pred = int(model.predict(df)[0])
        label = "Canceled" if raw_pred == 1 else "Not Canceled"

        if is_svm:
            score = float(model.decision_function(df)[0])
            score_type = "decision_score"
            risk = "High" if score > 0.5 else ("Moderate" if score > -0.2 else "Low")
        else:
            prob = float(model.predict_proba(df)[0][1])
            score = round(prob, 4)
            score_type = "probability"
            risk = "High" if prob >= 0.60 else ("Moderate" if prob >= 0.35 else "Low")

        preds.append(ModelCancellationPrediction(
            model_id=mid,
            model_name=mname,
            predicted_class=raw_pred,
            predicted_label=label,
            score=round(score, 4),
            score_type=score_type,
            cancellation_risk=risk
        ))

    return CancellationPredictionResponse(predictions=preds)

@app.post("/api/predict/segment", response_model=SegmentPredictionResponse)
def predict_segment(booking: BookingInput):
    check_artifacts_ready()
    df = pd.DataFrame([booking.model_dump()])
    kmeans_pipe = MODELS["kmeans"]

    cluster_id = int(kmeans_pipe.predict(df)[0])
    eng = engineer_features(df).iloc[0]

    cluster_meta = METRICS_DATA.get("models", {}).get("kmeans_clustering", {})
    c_names = cluster_meta.get("cluster_names", {
        "0": "Weekend Leisure Getaways",
        "1": "Short-Lead Transient Corporate",
        "2": "Advance Long-Lead Planners",
        "3": "Family & Group Travelers",
    })
    c_sizes = cluster_meta.get("cluster_sizes", {})
    c_profiles = cluster_meta.get("cluster_profiles", {})

    share_pct = c_sizes.get(str(cluster_id), {}).get("percentage", 25.0)
    profile_meds = c_profiles.get(str(cluster_id), {
        "lead_time": 50.0,
        "total_nights": 3.0,
        "weekend_share": 0.33,
        "party_size": 2.0,
    })

    return SegmentPredictionResponse(
        cluster_id=cluster_id,
        cluster_name=c_names.get(str(cluster_id), f"Segment {cluster_id}"),
        cluster_share_pct=share_pct,
        cluster_profile_medians=profile_meds,
        booking_features={
            "lead_time": float(eng["lead_time"]),
            "total_nights": float(eng["total_nights"]),
            "weekend_share": round(float(eng["weekend_share"]), 3),
            "party_size": float(eng["party_size"]),
        }
    )

@app.post("/api/predict", response_model=UnifiedPredictionResponse)
def predict_all(booking: BookingInput):
    """Unified endpoint returning predictions across all 10 models simultaneously."""
    adr_res = predict_adr(booking)
    cancel_res = predict_cancellation(booking)
    segment_res = predict_segment(booking)

    return UnifiedPredictionResponse(
        input_booking=booking.model_dump(),
        adr_predictions=adr_res,
        cancellation_predictions=cancel_res,
        segment_prediction=segment_res,
        metadata={
            "model_version": APP_METADATA["model_version"],
            "dataset_fingerprint": APP_METADATA["dataset_fingerprint"],
            "prediction_timestamp": datetime.now().isoformat()
        }
    )

# Static file mount for built React frontend if dist exists
FRONTEND_DIST = PROJECT_ROOT / "frontend" / "dist"
if FRONTEND_DIST.exists():
    app.mount("/", StaticFiles(directory=str(FRONTEND_DIST), html=True), name="frontend")
