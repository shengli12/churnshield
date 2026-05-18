"""Feature engineering pipeline for churn prediction."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


NUMERIC_FEATURES = [
    "senior_citizen",
    "tenure_months",
    "monthly_charges",
    "total_charges",
    "num_support_calls",
]

CATEGORICAL_FEATURES = [
    "partner",
    "contract",
    "payment_method",
    "internet_service",
    "tech_support",
    "streaming_tv",
]

TARGET = "churn"


def build_preprocessor() -> ColumnTransformer:
    numeric_pipe = Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("scale", StandardScaler()),
    ])

    categorical_pipe = Pipeline([
        ("impute", SimpleImputer(strategy="most_frequent")),
        ("encode", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])

    return ColumnTransformer([
        ("num", numeric_pipe, NUMERIC_FEATURES),
        ("cat", categorical_pipe, CATEGORICAL_FEATURES),
    ], remainder="drop")


def add_derived_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add engineered columns before the sklearn pipeline."""
    df = df.copy()

    # Charge per month of tenure — high values suggest price sensitivity
    df["charge_per_month"] = (
        df["total_charges"].fillna(df["monthly_charges"]) / df["tenure_months"].clip(lower=1)
    ).round(4)

    # Support call intensity relative to tenure
    df["support_intensity"] = (df["num_support_calls"] / df["tenure_months"].clip(lower=1)).round(4)

    return df


def split_features_target(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    X = df.drop(columns=["customer_id", TARGET], errors="ignore")
    y = df[TARGET]
    return X, y
