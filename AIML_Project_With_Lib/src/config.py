"""
Configuration and constants for the Hotel Booking Demand ML project.
"""
from pathlib import Path

# Paths
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
ARTIFACTS_DIR = BASE_DIR / "artifacts"
MODELS_DIR = ARTIFACTS_DIR / "models"
EDA_DIR = ARTIFACTS_DIR / "eda_plots"
REPORT_DIR = BASE_DIR / "report"
SUBMISSION_DIR = BASE_DIR / "submission_package"

CSV_PATH = DATA_DIR / "hotel_bookings.csv"
SPLITS_PATH = ARTIFACTS_DIR / "splits.json"
METRICS_PATH = ARTIFACTS_DIR / "metrics.json"
EDA_STATS_PATH = ARTIFACTS_DIR / "eda_stats.json"
CHART_DATA_PATH = ARTIFACTS_DIR / "chart_data.json"

RANDOM_SEED = 42

# Explicit feature allowlist for booking-time prediction scenario
# Strictly EXCLUDES future leakage:
# reservation_status, reservation_status_date, assigned_room_type,
# booking_changes, days_in_waiting_list
RAW_NUMERIC_FEATURES = [
    "lead_time",
    "stays_in_weekend_nights",
    "stays_in_week_nights",
    "adults",
    "children",
    "babies",
]

RAW_CATEGORICAL_FEATURES = [
    "hotel",
    "arrival_date_month",
    "meal",
    "market_segment",
    "distribution_channel",
    "reserved_room_type",
]

TARGET_REGRESSION = "adr"
TARGET_CLASSIFICATION = "is_canceled"

# Engineered feature names produced by FeatureEngineer
ENGINEERED_NUMERIC_FEATURES = [
    "lead_time",
    "total_nights",
    "weekend_share",
    "party_size",
    "month_sin",
    "month_cos",
]

ENGINEERED_BINARY_FEATURES = [
    "has_children",
]

ENGINEERED_CATEGORICAL_FEATURES = [
    "hotel",
    "reserved_room_type",
    "meal",
    "market_segment",
    "distribution_channel",
]

# Unsupervised clustering features (4 key dimensions)
CLUSTERING_FEATURES = [
    "lead_time",
    "total_nights",
    "weekend_share",
    "party_size",
]

MONTH_MAPPING = {
    "January": 1,
    "February": 2,
    "March": 3,
    "April": 4,
    "May": 5,
    "June": 6,
    "July": 7,
    "August": 8,
    "September": 9,
    "October": 10,
    "November": 11,
    "December": 12,
}
