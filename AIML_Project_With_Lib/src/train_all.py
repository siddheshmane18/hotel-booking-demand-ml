"""
Master Orchestration Script for Phase 1 & Phase 2.
Executes end-to-end data validation, split generation, EDA, model training & tuning,
and exports metrics.json and chart_data.json.
"""
import sys
import os
import json
import time
from datetime import datetime
from pathlib import Path

# Ensure root directory is in sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import (
    CSV_PATH,
    SPLITS_PATH,
    METRICS_PATH,
    CHART_DATA_PATH,
    ARTIFACTS_DIR,
    RANDOM_SEED,
)
from src.data_loader import validate_and_load_data, create_and_save_splits
from src.eda import run_eda
from src.train_adr import train_and_eval_adr
from src.train_cancellation import train_and_eval_cancellation
from src.train_clustering import train_and_eval_clustering

def run_all():
    print("=" * 70)
    print("HOTEL BOOKING DEMAND ML PIPELINE — PHASE 1 & 2 MASTER RUN")
    print("=" * 70)
    start_total = time.perf_counter()

    # 1. Load and Validate Data
    print("\n[Step 1/6] Validating Schema & Loading CSV from:", CSV_PATH)
    df, validation_report = validate_and_load_data(str(CSV_PATH))
    print(f"Loaded {len(df):,} rows and {df.shape[1]} columns.")
    print(f"Dataset SHA-256: {validation_report['dataset_fingerprint_sha256']}")
    print(f"Cancellation rate: {validation_report['cancellation_rate']:.2%}")
    print(f"Duplicate rows count: {validation_report['duplicate_rows_count']:,}")

    # 2. Generate and Persist Reproducible Splits
    print("\n[Step 2/6] Generating 80/20 holdouts and 5 CV folds (seed=42)...")
    splits = create_and_save_splits(df)
    print(f"Saved split definitions to: {SPLITS_PATH}")

    # 3. Exploratory Data Analysis & Visualizations on Training rows only
    print("\n[Step 3/6] Computing descriptive statistics & generating 5 EDA plots...")
    clf_train_ids = set(splits["classification_task"]["train_row_ids"])
    train_df = df[df["stable_row_id"].isin(clf_train_ids)].copy()
    eda_results = run_eda(train_df)
    print(f"Saved 5 plots and EDA summary to: {ARTIFACTS_DIR}")

    # 4. Train Room Rate (ADR) Regression Models
    print("\n[Step 4/6] Training & Tuning Room Rate (ADR) Regression Models...")
    t_adr = time.perf_counter()
    adr_results, adr_charts = train_and_eval_adr(df, splits)
    print(f"Completed ADR regression in {time.perf_counter() - t_adr:.2f}s.")
    for m_key, m_val in adr_results.items():
        print(f"  - {m_val['model_name']}: Holdout MAE = {m_val['holdout_metrics']['mae']:.2f}, R² = {m_val['holdout_metrics']['r2']:.4f}")

    # 5. Train Cancellation Classifiers
    print("\n[Step 5/6] Training & Tuning Cancellation Classifiers (6 algorithms + baseline)...")
    t_clf = time.perf_counter()
    clf_results, clf_curves = train_and_eval_cancellation(df, splits)
    print(f"Completed cancellation models in {time.perf_counter() - t_clf:.2f}s.")
    for m_key, m_val in clf_results.items():
        hm = m_val['holdout_metrics']
        print(f"  - {m_val['model_name']}: Holdout Acc = {hm['accuracy']:.4f}, ROC-AUC = {hm.get('roc_auc', 'N/A')}, AP = {hm.get('average_precision', 'N/A')}")

    # 6. Train Booking Segmentation (K-Means)
    print("\n[Step 6/6] Evaluating & Training K-Means Booking Segmentation...")
    t_cluster = time.perf_counter()
    cluster_results, cluster_charts = train_and_eval_clustering(df, splits)
    print(f"Completed clustering in {time.perf_counter() - t_cluster:.2f}s.")
    print(f"Holdout Silhouette: {cluster_results['holdout_metrics']['silhouette_score']}, Davies-Bouldin: {cluster_results['holdout_metrics']['davies_bouldin_score']}")

    # Assemble master metrics.json
    total_pipeline_time = round(time.perf_counter() - start_total, 2)
    master_metrics = {
        "metadata": {
            "project_name": "Hotel Booking Demand ML System",
            "model_version": "1.0.0",
            "trained_at": datetime.now().isoformat(),
            "random_seed": RANDOM_SEED,
            "dataset_fingerprint_sha256": validation_report["dataset_fingerprint_sha256"],
            "total_execution_time_sec": total_pipeline_time,
            "environment": {
                "python_version": sys.version.split()[0],
                "platform": sys.platform,
            }
        },
        "validation_report": validation_report,
        "eda_summary": eda_results["summary_statistics"],
        "cancellation_proportions": eda_results["cancellation_proportions"],
        "eda_observations": eda_results["observations"],
        "models": {
            **adr_results,
            **clf_results,
            "kmeans_clustering": cluster_results,
        }
    }

    with open(METRICS_PATH, "w") as f:
        json.dump(master_metrics, f, indent=2)
    print(f"\nSuccessfully wrote master metrics to: {METRICS_PATH}")

    # Assemble chart_data.json for frontend visualizations
    master_chart_data = {
        "metadata": {
            "model_version": "1.0.0",
            "dataset_fingerprint_sha256": validation_report["dataset_fingerprint_sha256"]
        },
        "adr_actual_vs_predicted": adr_charts,
        "classification_curves": clf_curves,
        "clustering": cluster_charts
    }

    with open(CHART_DATA_PATH, "w") as f:
        json.dump(master_chart_data, f, indent=2)
    print(f"Successfully wrote chart data to: {CHART_DATA_PATH}")
    print("=" * 70)
    print(f"ALL TEN ALGORITHMS TRAINED AND EVALUATED IN {total_pipeline_time:.2f}s!")
    print("=" * 70)

if __name__ == "__main__":
    run_all()
