"""Tests for feature engineering."""

import numpy as np
import pandas as pd
import pytest

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from data_gen import make_churn_dataset
from features import (
    add_derived_features,
    build_preprocessor,
    split_features_target,
    NUMERIC_FEATURES,
    CATEGORICAL_FEATURES,
)


@pytest.fixture(scope="module")
def raw_df():
    return make_churn_dataset(n_customers=200, seed=0)


def test_dataset_shape(raw_df):
    assert raw_df.shape == (200, 13)


def test_churn_column_binary(raw_df):
    assert set(raw_df["churn"].unique()).issubset({0, 1})


def test_add_derived_features(raw_df):
    df = add_derived_features(raw_df)
    assert "charge_per_month" in df.columns
    assert "support_intensity" in df.columns
    assert df["charge_per_month"].notna().all()


def test_charge_per_month_positive(raw_df):
    df = add_derived_features(raw_df)
    assert (df["charge_per_month"] >= 0).all()


def test_split_features_target(raw_df):
    X, y = split_features_target(raw_df)
    assert "churn" not in X.columns
    assert "customer_id" not in X.columns
    assert len(X) == len(y)


def test_preprocessor_output_shape(raw_df):
    df = add_derived_features(raw_df)
    X, y = split_features_target(df)

    pre = build_preprocessor()
    X_transformed = pre.fit_transform(X)

    # at minimum we get as many columns as numeric features
    assert X_transformed.shape[0] == len(X)
    assert X_transformed.shape[1] > len(NUMERIC_FEATURES)


def test_preprocessor_no_nan(raw_df):
    df = add_derived_features(raw_df)
    X, _ = split_features_target(df)

    pre = build_preprocessor()
    X_t = pre.fit_transform(X)
    assert not np.isnan(X_t).any()


def test_missing_total_charges_handled():
    df = make_churn_dataset(n_customers=100, seed=1)
    assert df["total_charges"].isna().any(), "Expected some missing total_charges"
    df = add_derived_features(df)
    X, _ = split_features_target(df)
    pre = build_preprocessor()
    X_t = pre.fit_transform(X)
    assert not np.isnan(X_t).any()
