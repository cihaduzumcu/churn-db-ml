"""Feature definitions and preprocessing shared by training, benchmark and the app."""

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

NUMERIC_FEATURES = ["tenure_months", "monthly_charges", "total_charges"]
BINARY_FEATURES = ["senior_citizen", "partner", "dependents", "phone_service", "paperless_billing"]
CATEGORICAL_FEATURES = [
    "gender", "contract", "payment_method", "multiple_lines", "internet_service",
    "online_security", "online_backup", "device_protection", "tech_support",
    "streaming_tv", "streaming_movies",
]
FEATURES = NUMERIC_FEATURES + BINARY_FEATURES + CATEGORICAL_FEATURES
TARGET = "churned"

FEATURE_COLUMNS_SQL = ", ".join(["customer_id"] + FEATURES + [TARGET])

# Probability thresholds for the risk level stored in the predictions table
LOW_RISK_BELOW = 0.30
HIGH_RISK_FROM = 0.60


def clean(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Data cleaning applied to rows read from the database.

    - removes duplicate customer ids
    - converts NUMERIC columns to float
    - fills NULL total_charges (customers with tenure 0, not billed yet)
      with tenure_months * monthly_charges (= 0)
    - converts BOOLEAN columns to 0/1
    - trims category strings
    """
    rows_in = len(df)
    df = df.drop_duplicates(subset="customer_id").copy()

    for col in NUMERIC_FEATURES:
        df[col] = pd.to_numeric(df[col], errors="coerce").astype(float)

    missing = df["total_charges"].isna()
    df.loc[missing, "total_charges"] = df.loc[missing, "tenure_months"] * df.loc[missing, "monthly_charges"]

    for col in BINARY_FEATURES:
        df[col] = df[col].astype(bool).astype(int)

    for col in CATEGORICAL_FEATURES:
        df[col] = df[col].astype(str).str.strip()

    stats = {
        "rows_in": rows_in,
        "duplicates_removed": rows_in - len(df),
        "total_charges_filled": int(missing.sum()),
        "rows_out": len(df),
    }
    return df, stats


def build_preprocessor() -> ColumnTransformer:
    """Normalisation and encoding (fitted on the training split only)."""
    numeric = Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("scale", StandardScaler()),           # z-score normalisation
    ])
    return ColumnTransformer([
        ("num", numeric, NUMERIC_FEATURES),
        ("bin", "passthrough", BINARY_FEATURES),
        ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL_FEATURES),
    ])


def feature_frame(df: pd.DataFrame) -> pd.DataFrame:
    return df[FEATURES]


def risk_level(probability: float) -> str:
    if probability < LOW_RISK_BELOW:
        return "Low"
    if probability < HIGH_RISK_FROM:
        return "Medium"
    return "High"
