"""Inference logic.

Turns a fitted model and some rows into predictions.
"""

from __future__ import annotations

import pandas as pd


def predict(model, X: pd.DataFrame) -> pd.Series:
    """Return 0/1 churn predictions for the rows in X, aligned to X's index."""
    return pd.Series(model.predict(X), index=X.index, name="churn_pred")
