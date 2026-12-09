"""Training logic (the real work, kept out of the thin script).

`train_model` takes data in and returns a fitted model. Keeping it as a
function, not a script, means scripts, notebooks, tests, and pipelines can all
call it without copying code.
"""

from __future__ import annotations

import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from my_ml_project.config import load_config
from my_ml_project.features import build_features


def train_model(df: pd.DataFrame) -> Pipeline:
    """Fit and return a scaler + logistic regression pipeline."""
    params = load_config()["model"]
    X, y = build_features(df)

    # The scaler lives inside the pipeline, so the saved .pkl carries it:
    # whoever loads the model can't forget to scale the inputs.
    model = Pipeline(
        [
            ("scaler", StandardScaler()),
            (
                "clf",
                LogisticRegression(
                    C=params["C"],
                    max_iter=params["max_iter"],
                    random_state=params["random_state"],
                ),
            ),
        ]
    )
    model.fit(X, y)
    return model
