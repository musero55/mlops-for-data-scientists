"""Feature engineering.

Keep feature logic here as plain, testable functions, so your notebook, your
training script and (later) your API share one source of truth.
"""

from __future__ import annotations

import pandas as pd

FEATURES = ["age", "income", "tenure_months"]
TARGET = "churned"


def build_features(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Turn a raw DataFrame into a feature matrix X and a target y."""
    X = df[FEATURES].copy()
    y = df[TARGET].astype(int)
    return X, y
