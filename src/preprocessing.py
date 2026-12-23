"""Data loading and feature preparation for Flipkart CSAT classification."""
from __future__ import annotations
import re
import numpy as np
import pandas as pd

TARGET = "CSAT Score"

def load_data(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    df.columns = [str(c).strip() for c in df.columns]
    required = {"CSAT Score", "Issue_reported at", "issue_responded"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Dataset is missing required columns: {sorted(missing)}")
    return df

def _parse_datetime(series: pd.Series) -> pd.Series:
    # Dataset contains mixed date formats; day-first parsing handles the supplied file.
    return pd.to_datetime(series, errors="coerce", dayfirst=True)

def build_features(raw: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Build leakage-conscious predictors and return X, y.

    IDs and employee names are excluded to reduce memorization and privacy exposure.
    Survey date and order identifiers are also excluded. Missing values are handled
    inside sklearn pipelines so imputation is learned from training data only.
    """
    df = raw.copy()
    df.columns = [str(c).strip() for c in df.columns]
    if TARGET not in df:
        raise ValueError(f"Target column '{TARGET}' not found.")

    y = pd.to_numeric(df[TARGET], errors="coerce")
    keep = y.notna()
    df, y = df.loc[keep].copy(), y.loc[keep].astype(int)

    reported = _parse_datetime(df["Issue_reported at"])
    responded = _parse_datetime(df["issue_responded"])
    response_minutes = (responded - reported).dt.total_seconds() / 60.0
    response_minutes = response_minutes.where(response_minutes >= 0)

    X = pd.DataFrame(index=df.index)
    categorical = [
        "channel_name", "category", "Sub-category", "Product_category",
        "Tenure Bucket", "Agent Shift"
    ]
    for col in categorical:
        if col in df:
            X[col] = df[col].fillna("Unknown").astype(str).str.strip().replace("", "Unknown")

    if "Item_price" in df:
        X["Item_price"] = pd.to_numeric(df["Item_price"], errors="coerce")
    X["response_minutes"] = response_minutes
    if "connected_handling_time" in df:
        X["connected_handling_time"] = pd.to_numeric(df["connected_handling_time"], errors="coerce")

    # Text is retained as a feature but missing comments become an explicit empty string.
    if "Customer Remarks" in df:
        X["customer_remarks"] = df["Customer Remarks"].fillna("").astype(str)

    # Remove rows with invalid target and ensure stable row alignment.
    X = X.replace([np.inf, -np.inf], np.nan)
    return X, y

def clean_text(value: str) -> str:
    value = str(value).lower()
    value = re.sub(r"https?://\S+|www\.\S+", " ", value)
    value = re.sub(r"[^a-z\s]", " ", value)
    return re.sub(r"\s+", " ", value).strip()
