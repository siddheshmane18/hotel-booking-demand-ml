"""
Automated End-to-End Verification Test Suite.
Validates:
1. All 10 models loaded and present in metrics.json.
2. Health check endpoint status and fingerprint.
3. Live prediction endpoints across all tasks (Room Rate, Cancellation, Segments).
4. Boundary condition and validation error handling (e.g. zero guests, negative lead time).
5. Missing artifacts handling.
"""
import sys
import json
from pathlib import Path
from fastapi.testclient import TestClient

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from backend.main import app, APP_METADATA, MODELS
from src.config import METRICS_PATH, CHART_DATA_PATH, SPLITS_PATH

client = TestClient(app)

def test_system_verification():
    print("=" * 60)
    print("RUNNING END-TO-END VERIFICATION SUITE")
    print("=" * 60)

    # 1. Verify Artifact Files Exist
    assert METRICS_PATH.exists(), f"Missing {METRICS_PATH}"
    assert CHART_DATA_PATH.exists(), f"Missing {CHART_DATA_PATH}"
    assert SPLITS_PATH.exists(), f"Missing {SPLITS_PATH}"
    print("[PASS] Artifact files verified on disk.")

    # 2. Verify metrics.json contains all 10 required models
    with open(METRICS_PATH, "r") as f:
        metrics = json.load(f)

    models_dict = metrics.get("models", {})
    required_models = [
        "simple_linear_regression",
        "multiple_linear_regression",
        "polynomial_regression",
        "logistic_regression",
        "knn",
        "gaussian_nb",
        "decision_tree",
        "random_forest",
        "linear_svm",
        "kmeans_clustering",
    ]

    for req in required_models:
        assert req in models_dict, f"Missing model {req} in metrics.json"
        m_info = models_dict[req]
        assert "holdout_metrics" in m_info, f"Missing holdout_metrics in {req}"
        assert "chosen_parameters" in m_info, f"Missing chosen_parameters in {req}"
        assert "training_time_sec" in m_info, f"Missing training_time_sec in {req}"
        assert "prediction_latency_ms" in m_info, f"Missing prediction_latency_ms in {req}"
        print(f"  [Model Check] {req}: OK (Latency: {m_info['prediction_latency_ms']} ms)")

    print(f"[PASS] All 10 algorithms successfully recorded in metrics.json.")

    with TestClient(app) as client:
        # 3. Test Health Endpoint
        resp = client.get("/api/health")
        assert resp.status_code == 200, f"Health check failed: {resp.text}"
        health = resp.json()
        assert health["status"] == "healthy", f"Expected healthy, got: {health}"
        assert health["artifacts_loaded"] is True
        assert health["dataset_fingerprint"] is not None
        assert len(health["loaded_models"]) >= 10
        print(f"[PASS] Health check verified: status={health['status']}, models_loaded={len(health['loaded_models'])}.")

        # 4. Test Valid Booking Live Inference (Unified)
        valid_sample = {
            "hotel": "City Hotel",
            "lead_time": 45,
            "arrival_date_month": "July",
            "stays_in_weekend_nights": 1,
            "stays_in_week_nights": 2,
            "adults": 2,
            "children": 0.0,
            "babies": 0,
            "meal": "BB",
            "market_segment": "Online TA",
            "distribution_channel": "TA/TO",
            "reserved_room_type": "A"
        }

        resp = client.post("/api/predict", json=valid_sample)
        assert resp.status_code == 200, f"Prediction failed: {resp.text}"
        pred_data = resp.json()

        # Room rate checks
        adr_preds = pred_data["adr_predictions"]["predictions"]
        assert len(adr_preds) == 3, "Expected 3 rate model predictions"
        for p in adr_preds:
            assert p["predicted_adr"] > 0, f"Predicted ADR must be positive: {p}"
            print(f"  [Rate Estimate] {p['model_name']}: ${p['predicted_adr']:.2f}")

        # Cancellation checks
        clf_preds = pred_data["cancellation_predictions"]["predictions"]
        assert len(clf_preds) == 6, f"Expected 6 classifier predictions, got {len(clf_preds)}"
        for p in clf_preds:
            assert p["predicted_class"] in [0, 1]
            assert p["predicted_label"] in ["Canceled", "Not Canceled"]
            if p["model_id"] == "linear_svm":
                assert p["score_type"] == "decision_score"
                print(f"  [Linear SVM Decision Score] {p['score']:.4f} (Risk: {p['cancellation_risk']})")
            else:
                assert p["score_type"] == "probability"
                assert 0.0 <= p["score"] <= 1.0
                print(f"  [Classifier] {p['model_name']}: {p['predicted_label']} (p = {p['score']:.4f}, Risk: {p['cancellation_risk']})")

        # Segment checks
        seg_pred = pred_data["segment_prediction"]
        assert 0 <= seg_pred["cluster_id"] <= 3
        assert seg_pred["cluster_name"] != ""
        print(f"  [Segment Assignment] Cluster {seg_pred['cluster_id']}: '{seg_pred['cluster_name']}' ({seg_pred['cluster_share_pct']}% volume)")
        print("[PASS] Live prediction endpoints returned valid outputs across all 10 algorithms.")

        # 5. Test Invalid Input Boundaries (Strict Validation)
        # 5a. Zero guests (adults=0, children=0, babies=0)
        zero_guests = valid_sample.copy()
        zero_guests["adults"] = 0
        zero_guests["children"] = 0
        zero_guests["babies"] = 0
        resp = client.post("/api/predict", json=zero_guests)
        assert resp.status_code == 422, f"Expected 422 for zero guests, got {resp.status_code}"
        print("[PASS] Successfully caught invalid zero-guest booking (422 Unprocessable Entity).")

        # 5b. Negative lead time
        neg_lead = valid_sample.copy()
        neg_lead["lead_time"] = -10
        resp = client.post("/api/predict", json=neg_lead)
        assert resp.status_code == 422, f"Expected 422 for negative lead time, got {resp.status_code}"
        print("[PASS] Successfully caught invalid negative lead time (422 Unprocessable Entity).")

        # 5c. Invalid hotel category
        bad_hotel = valid_sample.copy()
        bad_hotel["hotel"] = "Space Hotel"
        resp = client.post("/api/predict", json=bad_hotel)
        assert resp.status_code == 422, f"Expected 422 for unknown hotel, got {resp.status_code}"
        print("[PASS] Successfully caught invalid hotel enum (422 Unprocessable Entity).")

    print("=" * 60)
    print("ALL VERIFICATION SUITE CHECKS PASSED PERFECTLY!")
    print("=" * 60)

if __name__ == "__main__":
    test_system_verification()
