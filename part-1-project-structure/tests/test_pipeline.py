"""Tests for features, training and prediction.

They build a tiny DataFrame in memory instead of reading data/01_raw/, so they
run anywhere (a fresh clone, CI) without needing the raw CSV.
"""

import numpy as np
import pandas as pd
import pytest

from my_ml_project.features import FEATURES, build_features
from my_ml_project.predict import predict
from my_ml_project.train import train_model


@pytest.fixture
def churn_df() -> pd.DataFrame:
    rng = np.random.default_rng(0)
    n = 200
    df = pd.DataFrame(
        {
            "age": rng.integers(18, 70, size=n),
            "income": rng.normal(60_000, 15_000, size=n),
            "tenure_months": rng.integers(1, 72, size=n),
        }
    )
    df["churned"] = (df["tenure_months"] < 12).astype(int)
    return df


def test_build_features_splits_target(churn_df):
    X, y = build_features(churn_df)
    assert list(X.columns) == FEATURES
    assert "churned" not in X.columns
    assert len(X) == len(y) == len(churn_df)


def test_train_and_predict_return_binary_labels(churn_df):
    model = train_model(churn_df)
    X, _ = build_features(churn_df)
    preds = predict(model, X)
    assert len(preds) == len(X)
    assert set(preds.unique()) <= {0, 1}
    assert preds.index.equals(X.index)
