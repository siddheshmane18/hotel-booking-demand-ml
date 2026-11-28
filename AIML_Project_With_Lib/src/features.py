"""
Reusable feature engineering code shared by training, evaluation, and live inference.
"""
import numpy as np
import pandas as pd
from typing import Dict, Any, Union
from src.config import (
    MONTH_MAPPING,
    ENGINEERED_NUMERIC_FEATURES,
    ENGINEERED_BINARY_FEATURES,
    ENGINEERED_CATEGORICAL_FEATURES,
)

def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Applies deterministic, stateless feature transformations to raw booking records.
    Shared identically across batch training, cross-validation, and live inference.
    Preserves missing values until pipeline-level imputation.
    """
    out = df.copy()

    # 1. Total nights
    weekend = pd.to_numeric(out.get("stays_in_weekend_nights", 0), errors="coerce")
    week = pd.to_numeric(out.get("stays_in_week_nights", 0), errors="coerce")
    total_nights = weekend + week
    out["total_nights"] = total_nights

    # 2. Weekend share: weekend / total, or 0.0 for 0-night booking or missing
    # Handles division by zero safely
    weekend_share = np.where(total_nights > 0, weekend / total_nights, 0.0)
    # If total_nights was NaN, preserve NaN
    weekend_share = np.where(total_nights.isna(), np.nan, weekend_share)
    out["weekend_share"] = weekend_share

    # 3. Party size & has_children
    adults = pd.to_numeric(out.get("adults", 0), errors="coerce").fillna(0)
    children = pd.to_numeric(out.get("children", 0), errors="coerce").fillna(0)
    babies = pd.to_numeric(out.get("babies", 0), errors="coerce").fillna(0)

    out["party_size"] = adults + children + babies
    out["has_children"] = np.where((children + babies) > 0, 1, 0)

    # 4. Cyclical month encoding: 12-month cycle
    # Handle both string month names and numerical inputs
    def _month_to_num(val):
        if pd.isna(val):
            return np.nan
        if isinstance(val, (int, float)):
            return int(val)
        val_str = str(val).strip().capitalize()
        return MONTH_MAPPING.get(val_str, np.nan)

    month_nums = out["arrival_date_month"].apply(_month_to_num).astype(float)
    # 2 * pi * month / 12
    out["month_sin"] = np.sin(2.0 * np.pi * month_nums / 12.0)
    out["month_cos"] = np.cos(2.0 * np.pi * month_nums / 12.0)

    # 5. Lead time
    out["lead_time"] = pd.to_numeric(out["lead_time"], errors="coerce")

    # 6. Ensure categorical columns are strings (or NaN preserved as object/str)
    for col in ENGINEERED_CATEGORICAL_FEATURES:
        if col in out.columns:
            out[col] = out[col].astype("object")

    return out


class BookingFeatureTransformer:
    """
    Scikit-learn compatible transformer for booking feature engineering.
    Can be placed directly at the head of a scikit-learn Pipeline.
    """
    def __init__(self):
        pass

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        if isinstance(X, dict):
            X = pd.DataFrame([X])
        elif isinstance(X, pd.DataFrame):
            X = X.copy()
        else:
            X = pd.DataFrame(X)
        return engineer_features(X)

    def fit_transform(self, X, y=None):
        return self.fit(X, y).transform(X)
