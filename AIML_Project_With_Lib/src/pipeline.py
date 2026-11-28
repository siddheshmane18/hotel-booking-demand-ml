"""
Scikit-learn pipeline constructors and preprocessors.
Ensures strict prevention of data leakage:
- Imputers fit only on fold-local training data.
- OneHotEncoder fitted with handle_unknown='ignore' and sparse_output=False (for dense compatibility with GaussianNB).
- Continuous numeric scaling with StandardScaler.
"""
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder, PolynomialFeatures
from sklearn.base import BaseEstimator, TransformerMixin
import pandas as pd
import numpy as np

from src.config import (
    ENGINEERED_NUMERIC_FEATURES,
    ENGINEERED_BINARY_FEATURES,
    ENGINEERED_CATEGORICAL_FEATURES,
    CLUSTERING_FEATURES,
)
from src.features import BookingFeatureTransformer

def build_feature_preprocessor(scale_numeric: bool = True, dense: bool = True) -> ColumnTransformer:
    """
    Constructs a ColumnTransformer that operates on the engineered feature columns.
    Imputes numeric features with median, categorical with constant 'missing',
    and encodes categoricals using OneHotEncoder(handle_unknown='ignore').
    """
    numeric_steps = [("imputer", SimpleImputer(strategy="median"))]
    if scale_numeric:
        numeric_steps.append(("scaler", StandardScaler()))
    numeric_transformer = Pipeline(steps=numeric_steps)

    binary_transformer = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="most_frequent"))
    ])

    categorical_transformer = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="constant", fill_value="missing")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False if dense else True))
    ])

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, ENGINEERED_NUMERIC_FEATURES),
            ("bin", binary_transformer, ENGINEERED_BINARY_FEATURES),
            ("cat", categorical_transformer, ENGINEERED_CATEGORICAL_FEATURES),
        ],
        remainder="drop"
    )
    return preprocessor


def build_polynomial_preprocessor(degree: int = 2) -> ColumnTransformer:
    """
    Constructs a ColumnTransformer for Polynomial Regression:
    - Applies PolynomialFeatures(degree, include_bias=False) ONLY to continuous numeric features.
    - Keeps one-hot categories and the binary flag as separate, non-polynomial inputs.
    - Scales numeric and polynomial features.
    """
    poly_numeric_transformer = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("poly", PolynomialFeatures(degree=degree, include_bias=False)),
        ("scaler", StandardScaler())
    ])

    binary_transformer = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="most_frequent"))
    ])

    categorical_transformer = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="constant", fill_value="missing")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False))
    ])

    preprocessor = ColumnTransformer(
        transformers=[
            ("poly_num", poly_numeric_transformer, ENGINEERED_NUMERIC_FEATURES),
            ("bin", binary_transformer, ENGINEERED_BINARY_FEATURES),
            ("cat", categorical_transformer, ENGINEERED_CATEGORICAL_FEATURES),
        ],
        remainder="drop"
    )
    return preprocessor


def build_clustering_preprocessor() -> ColumnTransformer:
    """
    Prepares the 4 clustering features: lead_time, total_nights, weekend_share, party_size.
    Imputes missing values with median and scales with StandardScaler.
    """
    clustering_transformer = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])

    preprocessor = ColumnTransformer(
        transformers=[
            ("cluster_num", clustering_transformer, CLUSTERING_FEATURES)
        ],
        remainder="drop"
    )
    return preprocessor


def create_full_pipeline(preprocessor: ColumnTransformer, estimator: BaseEstimator) -> Pipeline:
    """
    Chains the raw feature transformer, column-level preprocessor, and final estimator.
    Takes raw booking DataFrame/dict directly as input for seamless inference.
    """
    return Pipeline(steps=[
        ("engineer", BookingFeatureTransformer()),
        ("preprocess", preprocessor),
        ("estimator", estimator)
    ])
