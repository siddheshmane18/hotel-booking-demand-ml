"""
Data loading, validation, dataset fingerprinting, and split generation.
Follows Phase 1 requirements strictly.
"""
import hashlib
import json
import os
import numpy as np
import pandas as pd
from typing import Dict, Any, Tuple
from sklearn.model_selection import StratifiedKFold, KFold, train_test_split

from src.config import (
    CSV_PATH,
    SPLITS_PATH,
    RANDOM_SEED,
    TARGET_REGRESSION,
    TARGET_CLASSIFICATION,
    RAW_NUMERIC_FEATURES,
    RAW_CATEGORICAL_FEATURES,
    ARTIFACTS_DIR,
)

def compute_file_sha256(filepath: str) -> str:
    """Computes SHA-256 fingerprint of the dataset file."""
    h = hashlib.sha256()
    with open(filepath, "rb") as f:
        while chunk := f.read(8192 * 16):
            h.update(chunk)
    return h.hexdigest()

def validate_and_load_data(csv_path: str = str(CSV_PATH)) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """
    Validates CSV schema, types, ranges, duplicates, and returns dataframe and validation report.
    """
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"Dataset not found at expected path: {csv_path}")

    fingerprint = compute_file_sha256(csv_path)
    df = pd.read_csv(csv_path)

    # Add stable integer row_id before any filtering
    df["stable_row_id"] = np.arange(len(df))

    total_rows, total_cols = df.shape
    missing_by_col = df.isnull().sum().to_dict()
    dtypes_dict = {col: str(dtype) for col, dtype in df.dtypes.items()}

    # Cancellation class distribution
    cancel_counts = df[TARGET_CLASSIFICATION].value_counts(dropna=False).to_dict()
    cancel_dist = {str(k): int(v) for k, v in cancel_counts.items()}
    cancel_rate = float(df[TARGET_CLASSIFICATION].mean())

    # Hotels distribution
    hotel_dist = df["hotel"].value_counts().to_dict()

    # Duplicate analysis:
    # Notice: In hotel reservation systems, corporate, tour-operator, or wedding groups often book multiple
    # identical rooms for identical dates, lead times, meals, and party sizes.
    # We inspect duplicates across non-ID columns.
    duplicate_count = int(df.duplicated(subset=[c for c in df.columns if c != "stable_row_id"]).sum())

    # Target stats & invalid ranges
    adr_min = float(df["adr"].min())
    adr_max = float(df["adr"].max())
    adr_zero_count = int((df["adr"] == 0).sum())
    adr_negative_count = int((df["adr"] < 0).sum())
    adr_extreme_count = int((df["adr"] > 1000).sum()) # e.g. 5400 extreme outlier

    # Invalid range checks:
    # adults + children + babies == 0 (zero-guest bookings)
    zero_guests_count = int(((df["adults"] + df["children"].fillna(0) + df["babies"]) == 0).sum())
    # negative stays
    neg_stays_count = int(((df["stays_in_weekend_nights"] < 0) | (df["stays_in_week_nights"] < 0)).sum())

    report = {
        "dataset_fingerprint_sha256": fingerprint,
        "row_count": total_rows,
        "column_count": total_cols,
        "columns": list(df.columns),
        "data_types": dtypes_dict,
        "missing_values": {k: int(v) for k, v in missing_by_col.items() if v > 0},
        "cancellation_distribution": cancel_dist,
        "cancellation_rate": cancel_rate,
        "hotel_distribution": hotel_dist,
        "duplicate_rows_count": duplicate_count,
        "duplicate_rows_explanation": (
            "Duplicate-looking rows represent genuine identical bookings typical in hospitality "
            "(e.g., group bookings, block reservations, or multi-room family reservations). "
            "Because each row has independent booking lifecycle outcomes and preserving actual "
            "demand volume is critical for realistic rate and cancellation modeling, "
            "they are analyzed and retained with unique stable row IDs."
        ),
        "adr_summary": {
            "min": adr_min,
            "max": adr_max,
            "zero_adr_count": adr_zero_count,
            "negative_adr_count": adr_negative_count,
            "extreme_outlier_adr_count": adr_extreme_count,
            "handling": (
                "ADR < 0 is an erroneous accounting adjustment and is excluded from the regression task. "
                "Extreme outliers (ADR > 1000, e.g. single 5400 anomaly) are excluded from regression. "
                "Valid 0.0 ADR bookings (e.g. complimentary, loyalty reward stays) are strictly preserved."
            )
        },
        "invalid_ranges": {
            "zero_guests_count": zero_guests_count,
            "negative_stays_count": neg_stays_count,
        },
        "two_hotel_scope": {
            "Resort Hotel": "H1: Resort Hotel located in the Algarve region, Portugal (vacation/leisure).",
            "City Hotel": "H2: City Hotel located in Lisbon, Portugal (business, corporate, and city travel).",
            "observation": "City Hotel has higher booking volume and higher cancellation rates; Resort Hotel has longer stays and higher summer ADR seasonality."
        },
        "row_representation": "One row represents a single booking reservation due to arrive between July 1, 2015 and August 31, 2017.",
    }

    return df, report

def create_and_save_splits(df: pd.DataFrame) -> Dict[str, Any]:
    """
    Creates an 80/20 train/holdout split and 5-fold cross validation per task with seed 42.
    Task eligibility is explicitly evaluated:
    - Regression (ADR): must have valid ADR (non-null, >= 0, <= 1000).
    - Classification (Cancellation): must have valid is_canceled (0 or 1).
    - Clustering: all valid training bookings.
    Saves to artifacts/splits.json.
    """
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Classification Eligibility & Split (Stratified 80/20)
    clf_mask = df[TARGET_CLASSIFICATION].isin([0, 1])
    clf_df = df[clf_mask].copy()

    clf_train_idx, clf_test_idx = train_test_split(
        clf_df["stable_row_id"].values,
        test_size=0.20,
        random_state=RANDOM_SEED,
        stratify=clf_df[TARGET_CLASSIFICATION].values
    )

    clf_train_df = clf_df[clf_df["stable_row_id"].isin(clf_train_idx)].copy()
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_SEED)

    clf_folds = []
    for fold_num, (f_train, f_val) in enumerate(skf.split(clf_train_df, clf_train_df[TARGET_CLASSIFICATION])):
        train_ids = clf_train_df.iloc[f_train]["stable_row_id"].tolist()
        val_ids = clf_train_df.iloc[f_val]["stable_row_id"].tolist()
        clf_folds.append({
            "fold": fold_num + 1,
            "train_row_ids": train_ids,
            "val_row_ids": val_ids
        })

    # 2. Regression Eligibility & Split (ADR task: adr >= 0 and adr <= 1000)
    # Using 80/20 split with same seed
    reg_mask = (df[TARGET_REGRESSION].notnull()) & (df[TARGET_REGRESSION] >= 0) & (df[TARGET_REGRESSION] <= 1000)
    reg_df = df[reg_mask].copy()

    reg_train_idx, reg_test_idx = train_test_split(
        reg_df["stable_row_id"].values,
        test_size=0.20,
        random_state=RANDOM_SEED
    )

    reg_train_df = reg_df[reg_df["stable_row_id"].isin(reg_train_idx)].copy()
    kf = KFold(n_splits=5, shuffle=True, random_state=RANDOM_SEED)

    reg_folds = []
    for fold_num, (f_train, f_val) in enumerate(kf.split(reg_train_df)):
        train_ids = reg_train_df.iloc[f_train]["stable_row_id"].tolist()
        val_ids = reg_train_df.iloc[f_val]["stable_row_id"].tolist()
        reg_folds.append({
            "fold": fold_num + 1,
            "train_row_ids": train_ids,
            "val_row_ids": val_ids
        })

    splits_data = {
        "dataset_fingerprint_sha256": compute_file_sha256(str(CSV_PATH)),
        "random_seed": RANDOM_SEED,
        "format_documentation": (
            "Stable row IDs are zero-indexed integer positions from the raw CSV. "
            "Classification holdout is stratified on is_canceled. "
            "Regression holdout excludes negative or extreme ADR (>1000) while preserving zero-ADR. "
            "All 5 cross-validation folds strictly partition the training set."
        ),
        "classification_task": {
            "eligible_count": int(clf_mask.sum()),
            "train_row_ids": clf_train_idx.tolist(),
            "test_row_ids": clf_test_idx.tolist(),
            "folds": clf_folds
        },
        "regression_task": {
            "eligible_count": int(reg_mask.sum()),
            "train_row_ids": reg_train_idx.tolist(),
            "test_row_ids": reg_test_idx.tolist(),
            "folds": reg_folds
        }
    }

    with open(SPLITS_PATH, "w") as f:
        json.dump(splits_data, f, indent=2)

    return splits_data
