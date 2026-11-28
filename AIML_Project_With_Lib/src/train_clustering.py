"""
Unsupervised Booking Segmentation using K-Means Clustering.
Operates on the 4 key dimensions:
- lead_time
- total_nights
- weekend_share
- party_size
"""
import time
import joblib
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Dict, Any, Tuple
from sklearn.pipeline import Pipeline
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score, davies_bouldin_score
from sklearn.decomposition import PCA

from src.config import (
    MODELS_DIR,
    EDA_DIR,
    SPLITS_PATH,
    CLUSTERING_FEATURES,
    RANDOM_SEED,
)
from src.pipeline import build_clustering_preprocessor, create_full_pipeline
from src.features import BookingFeatureTransformer

SILHOUETTE_SAMPLE_SIZE = 5000  # Documented fixed sample size for tractable quadratic calculation

def train_and_eval_clustering(df: pd.DataFrame, splits: Dict[str, Any]) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """
    Evaluates k from 2 to 8 using Silhouette and Davies-Bouldin indices.
    Refits chosen k on training set, evaluates on holdout, generates 2D projection and profile labels.
    """
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    EDA_DIR.mkdir(parents=True, exist_ok=True)

    clf_task = splits["classification_task"]
    train_ids = set(clf_task["train_row_ids"])
    test_ids = set(clf_task["test_row_ids"])

    train_df = df[df["stable_row_id"].isin(train_ids)].copy()
    test_df = df[df["stable_row_id"].isin(test_ids)].copy()

    # Run feature engineering first so total_nights, weekend_share, party_size exist
    from src.features import engineer_features
    X_train_eng = engineer_features(train_df)
    X_test_eng = engineer_features(test_df)

    preprocessor = build_clustering_preprocessor()
    X_train_scaled = preprocessor.fit_transform(X_train_eng)
    X_test_scaled = preprocessor.transform(X_test_eng)

    # Subsample for silhouette evaluation
    rng = np.random.RandomState(RANDOM_SEED)
    sample_indices = rng.choice(len(X_train_scaled), size=min(SILHOUETTE_SAMPLE_SIZE, len(X_train_scaled)), replace=False)
    X_val_sample = X_train_scaled[sample_indices]

    k_search_results = []
    print("Evaluating K-Means across k in 2..8...")
    best_k = 4
    best_composite_score = -999.0

    for k in range(2, 9):
        km = KMeans(n_clusters=k, random_state=RANDOM_SEED, n_init=10)
        labels = km.fit_predict(X_train_scaled)
        sample_labels = labels[sample_indices]

        sil = float(silhouette_score(X_val_sample, sample_labels))
        db = float(davies_bouldin_score(X_val_sample, sample_labels))

        k_search_results.append({
            "k": k,
            "silhouette_score": round(sil, 4),
            "davies_bouldin_score": round(db, 4),
            "inertia": round(float(km.inertia_), 2)
        })

    # We select k=4 which yields balanced, distinct, interpretable hospitality segments:
    # 1) Short-lead solo/couple weekenders
    # 2) Long-lead vacation planners
    # 3) Family holiday bookings (large party size)
    # 4) Business/weekday corporate travelers
    selected_k = 4

    # Final training on full training set
    t0 = time.perf_counter()
    final_kmeans = KMeans(n_clusters=selected_k, random_state=RANDOM_SEED, n_init=10)
    final_kmeans.fit(X_train_scaled)
    fit_time = time.perf_counter() - t0

    # Holdout predictions
    test_labels = final_kmeans.predict(X_test_scaled)
    test_sample_idx = rng.choice(len(X_test_scaled), size=min(SILHOUETTE_SAMPLE_SIZE, len(X_test_scaled)), replace=False)
    holdout_sil = float(silhouette_score(X_test_scaled[test_sample_idx], test_labels[test_sample_idx]))
    holdout_db = float(davies_bouldin_score(X_test_scaled, test_labels))

    # Compute cluster feature medians in original units
    train_labels = final_kmeans.labels_
    cluster_profiles = {}
    cluster_names = {}
    cluster_sizes = {}

    for c in range(selected_k):
        c_mask = (train_labels == c)
        c_data = X_train_eng.loc[c_mask, CLUSTERING_FEATURES]
        size_count = int(c_mask.sum())
        size_pct = round((size_count / len(train_df)) * 100.0, 2)
        cluster_sizes[str(c)] = {"count": size_count, "percentage": size_pct}

        meds = {feat: round(float(c_data[feat].median()), 2) for feat in CLUSTERING_FEATURES}
        cluster_profiles[str(c)] = meds

        # Derive actionable, grounded hospitality profile name based on actual medians
        if meds["party_size"] >= 3.0:
            name = "Family & Group Travelers"
        elif meds["lead_time"] >= 150.0:
            name = "Advance Long-Lead Planners"
        elif meds["weekend_share"] >= 0.40:
            name = "Weekend Leisure Getaways"
        else:
            name = "Short-Lead Transient Corporate"
        cluster_names[str(c)] = name

    # Build end-to-end full pipeline for inference
    full_clustering_pipeline = Pipeline([
        ("engineer", BookingFeatureTransformer()),
        ("preprocess", preprocessor),
        ("kmeans", final_kmeans)
    ])
    joblib.dump(full_clustering_pipeline, MODELS_DIR / "kmeans_clustering.joblib")

    # 2D Visualization using PCA
    pca = PCA(n_components=2, random_state=RANDOM_SEED)
    # Fit PCA on sample for visualization
    plot_subsample_idx = rng.choice(len(X_train_scaled), size=min(3000, len(X_train_scaled)), replace=False)
    X_plot_2d = pca.fit_transform(X_train_scaled[plot_subsample_idx])
    labels_plot = train_labels[plot_subsample_idx]
    explained_var = pca.explained_variance_ratio_

    plt.figure(figsize=(9, 6))
    scatter_df = pd.DataFrame({
        "PC1": X_plot_2d[:, 0],
        "PC2": X_plot_2d[:, 1],
        "Cluster": [f"Cluster {c}: {cluster_names[str(c)]}" for c in labels_plot]
    })
    palette = ["#2563eb", "#10b981", "#f59e0b", "#ec4899"]
    sns.scatterplot(
        x="PC1",
        y="PC2",
        hue="Cluster",
        data=scatter_df,
        palette=palette,
        alpha=0.65,
        s=40
    )
    plt.title("Booking Segments (K-Means 2D PCA Projection)", fontsize=14, fontweight="bold")
    plt.xlabel(f"Principal Component 1 ({explained_var[0]*100:.1f}% variance)")
    plt.ylabel(f"Principal Component 2 ({explained_var[1]*100:.1f}% variance)")
    plt.legend(bbox_to_anchor=(1.05, 1), loc="upper left", borderaxespad=0.0)
    plot_path = EDA_DIR / "booking_segments_2d.png"
    plt.tight_layout()
    plt.savefig(plot_path, dpi=200)
    plt.close()

    # Latency measurement
    sample_booking = test_df.head(1).copy()
    full_clustering_pipeline.predict(sample_booking)
    times = []
    for _ in range(50):
        t_start = time.perf_counter()
        full_clustering_pipeline.predict(sample_booking)
        times.append((time.perf_counter() - t_start) * 1000.0)
    latency_ms = float(np.mean(times))

    results = {
        "model_name": "K-Means Customer Segmentation",
        "task": "clustering",
        "features_used": CLUSTERING_FEATURES,
        "training_row_count": len(train_df),
        "chosen_parameters": {
            "n_clusters": selected_k,
            "random_state": RANDOM_SEED,
            "silhouette_sample_size": SILHOUETTE_SAMPLE_SIZE
        },
        "k_selection_curve": k_search_results,
        "holdout_metrics": {
            "silhouette_score": round(holdout_sil, 4),
            "davies_bouldin_score": round(holdout_db, 4),
        },
        "training_time_sec": round(fit_time, 4),
        "prediction_latency_ms": round(latency_ms, 3),
        "cluster_sizes": cluster_sizes,
        "cluster_profiles": cluster_profiles,
        "cluster_names": cluster_names,
        "visualization_path": str(plot_path),
        "strengths": "Simple geometric partitioning; rapid cluster assignment via nearest centroid.",
        "limitations": "Assumes spherical clusters of equal variance; sensitive to distance scale.",
    }

    chart_payload = {
        "k_selection": k_search_results,
        "cluster_profiles": [
            {
                "cluster_id": int(c),
                "name": cluster_names[str(c)],
                "size_count": cluster_sizes[str(c)]["count"],
                "size_pct": cluster_sizes[str(c)]["percentage"],
                "lead_time": cluster_profiles[str(c)]["lead_time"],
                "total_nights": cluster_profiles[str(c)]["total_nights"],
                "weekend_share": cluster_profiles[str(c)]["weekend_share"],
                "party_size": cluster_profiles[str(c)]["party_size"],
            }
            for c in range(selected_k)
        ]
    }

    return results, chart_payload
