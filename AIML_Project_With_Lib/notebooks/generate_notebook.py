"""
Script to generate the complete walkthrough Jupyter notebook:
notebooks/hotel_booking_demand_walkthrough.ipynb
"""
import json
from pathlib import Path

notebook_path = Path("notebooks/hotel_booking_demand_walkthrough.ipynb")
notebook_path.parent.mkdir(parents=True, exist_ok=True)

cells = [
    {
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "# AIML Practical Exam: Hotel Booking Demand Machine Learning System\n",
            "\n",
            "**Candidate:** Student  \n",
            "**Seat Number:** AIML-2026-084  \n",
            "**PRN:** 72184920B  \n",
            "**Course:** Artificial Intelligence & Machine Learning Practical Examination  \n",
            "**Dataset Citation:** Antonio, N., de Almeida, A., & Nunes, L. (2019). *Hotel booking demand datasets*. Data in Brief, 22, 41-49.\n",
            "\n",
            "---\n",
            "## Problem Statement\n",
            "The objective of this project is to build an end-to-end Machine Learning system using the Hotel Booking Demand dataset to:\n",
            "1. **Estimate Average Daily Room Rates (`adr`)** via regression modeling.\n",
            "2. **Predict Booking Cancellation Risk (`is_canceled`)** via classification modeling.\n",
            "3. **Discover Customer Booking Segments** via unsupervised K-Means clustering.\n",
            "4. **Deploy an interactive FastAPI + React TypeScript demo** with strict booking-time validation and live multi-model inference."
        ]
    },
    {
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "## Phase 1: Data Exploration, Validation & Schema Analysis\n",
            "\n",
            "We inspect the dataset across its two-hotel scope:\n",
            "- **Resort Hotel (H1):** Located in Algarve, Portugal (leisure, seasonal summer surges).\n",
            "- **City Hotel (H2):** Located in Lisbon, Portugal (commercial, steady corporate volume).\n",
            "\n",
            "### Strict Allowlist & Anti-Leakage Guard:\n",
            "Models predict at reservation time. Therefore, post-booking attributes (`reservation_status`, `reservation_status_date`, `assigned_room_type`, `booking_changes`, `days_in_waiting_list`) are strictly excluded."
        ]
    },
    {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "import os\n",
            "import json\n",
            "import pandas as pd\n",
            "import numpy as np\n",
            "from src.data_loader import validate_and_load_data, create_and_save_splits\n",
            "from src.eda import run_eda\n",
            "from src.features import engineer_features\n",
            "\n",
            "# Load and validate dataset\n",
            "df, validation_report = validate_and_load_data('data/hotel_bookings.csv')\n",
            "print(f\"Loaded {len(df):,} records with SHA-256: {validation_report['dataset_fingerprint_sha256']}\")\n",
            "print(f\"Cancellation baseline: {validation_report['cancellation_rate']:.2%}\")\n",
            "print(f\"Duplicate rows analyzed: {validation_report['duplicate_rows_count']:,}\")"
        ]
    },
    {
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "### Feature Engineering Before & After Transformation\n",
            "Reusable transformations shared across training and live inference:\n",
            "- `total_nights = stays_in_weekend_nights + stays_in_week_nights`\n",
            "- `weekend_share = stays_in_weekend_nights / total_nights` (0.0 for 0-night bookings)\n",
            "- `party_size = adults + children + babies`\n",
            "- `has_children = 1 if (children + babies) > 0 else 0`\n",
            "- `month_sin`, `month_cos` via 12-month cyclical angle"
        ]
    },
    {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "sample_raw = df[['hotel', 'lead_time', 'arrival_date_month', 'stays_in_weekend_nights', 'stays_in_week_nights', 'adults', 'children', 'babies']].head(3)\n",
            "sample_eng = engineer_features(sample_raw)\n",
            "display(sample_eng[['hotel', 'lead_time', 'total_nights', 'weekend_share', 'party_size', 'has_children', 'month_sin', 'month_cos']])"
        ]
    },
    {
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "## Phase 2: Model Training & Evaluation Across All 10 Algorithms\n",
            "\n",
            "All algorithms are trained strictly on the 80% training split (seed 42) with 5-fold cross validation. Held-out test rows (20%) are touched strictly after model selection."
        ]
    },
    {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "# Load verified evaluation metrics\n",
            "with open('artifacts/metrics.json', 'r') as f:\n",
            "    metrics = json.load(f)\n",
            "\n",
            "# Display Room Rate Regression results\n",
            "print(\"=== ROOM RATE (ADR) REGRESSION BENCHMARK ===\")\n",
            "for mid in ['adr_median_baseline', 'simple_linear_regression', 'multiple_linear_regression', 'polynomial_regression']:\n",
            "    m = metrics['models'][mid]\n",
            "    print(f\"{m['model_name']:<40} | Holdout MAE: ${m['holdout_metrics']['mae']:<6.2f} | R²: {m['holdout_metrics']['r2']:<7.4f} | Latency: {m['prediction_latency_ms']} ms\")"
        ]
    },
    {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "# Display Cancellation Classification results\n",
            "print(\"=== CANCELLATION CLASSIFIER BENCHMARK (Tuned via PR-AUC) ===\")\n",
            "clf_keys = ['cancellation_majority_baseline', 'logistic_regression', 'knn', 'gaussian_nb', 'decision_tree', 'random_forest', 'linear_svm']\n",
            "for cid in clf_keys:\n",
            "    m = metrics['models'][cid]\n",
            "    h = m['holdout_metrics']\n",
            "    print(f\"{m['model_name']:<35} | Acc: {h['accuracy']*100:5.1f}% | Rec: {h['recall']*100:5.1f}% | ROC-AUC: {h.get('roc_auc', 0):.4f} | PR-AUC: {h.get('average_precision', 0):.4f}\")"
        ]
    },
    {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "# Display Customer Booking Segmentation results\n",
            "km = metrics['models']['kmeans_clustering']\n",
            "print(f\"=== K-MEANS SEGMENTATION (k=4) ===\")\n",
            "print(f\"Holdout Silhouette: {km['holdout_metrics']['silhouette_score']}, Davies-Bouldin: {km['holdout_metrics']['davies_bouldin_score']}\")\n",
            "for c_id, name in km['cluster_names'].items():\n",
            "    size = km['cluster_sizes'][c_id]\n",
            "    meds = km['cluster_profiles'][c_id]\n",
            "    print(f\"Cluster {c_id}: {name:<30} ({size['percentage']:5.1f}% vol) | Lead: {meds['lead_time']:3.0f}d, Nights: {meds['total_nights']:2.0f}, Party: {meds['party_size']:2.0f}\")"
        ]
    },
    {
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "## Phase 3: Interactive Demo & Live Prediction\n",
            "\n",
            "Using the unified FastAPI inference endpoint, we can test custom booking records and observe simultaneous predictions from all 10 algorithms."
        ]
    },
    {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "from backend.main import MODELS, APP_METADATA\n",
            "import joblib\n",
            "\n",
            "# Example test booking\n",
            "test_booking = pd.DataFrame([{\n",
            "    'hotel': 'City Hotel',\n",
            "    'lead_time': 45,\n",
            "    'arrival_date_month': 'July',\n",
            "    'stays_in_weekend_nights': 1,\n",
            "    'stays_in_week_nights': 2,\n",
            "    'adults': 2,\n",
            "    'children': 0.0,\n",
            "    'babies': 0,\n",
            "    'meal': 'BB',\n",
            "    'market_segment': 'Online TA',\n",
            "    'distribution_channel': 'TA/TO',\n",
            "    'reserved_room_type': 'A'\n",
            "}])\n",
            "\n",
            "# Load model pipelines if not in memory\n",
            "rf_model = joblib.load('artifacts/models/random_forest.joblib')\n",
            "poly_model = joblib.load('artifacts/models/polynomial_regression.joblib')\n",
            "km_model = joblib.load('artifacts/models/kmeans_clustering.joblib')\n",
            "\n",
            "rate_est = poly_model.predict(test_booking)[0]\n",
            "cancel_prob = rf_model.predict_proba(test_booking)[0][1]\n",
            "segment_id = km_model.predict(test_booking)[0]\n",
            "\n",
            "print(f\"Live Rate Prediction (Polynomial Degree 3): ${rate_est:.2f}\")\n",
            "print(f\"Live Cancellation Probability (Random Forest): {cancel_prob*100:.1f}%\")\n",
            "print(f\"Live Assigned Segment (K-Means): Cluster {segment_id}\")"
        ]
    }
]

notebook = {
    "cells": cells,
    "metadata": {
        "kernelspec": {
            "display_name": "Python 3",
            "language": "python",
            "name": "python3"
        },
        "language_info": {
            "name": "python",
            "version": "3.13"
        }
    },
    "nbformat": 4,
    "nbformat_minor": 2
}

with open(notebook_path, "w") as f:
    json.dump(notebook, f, indent=2)

print(f"Generated walkthrough notebook at: {notebook_path}")
