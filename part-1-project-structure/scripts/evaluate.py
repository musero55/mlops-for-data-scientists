"""Thin entry point: evaluate the saved model on the held-out test split.

    uv run scripts/evaluate.py

Like scripts/train.py, this just wires things together.
"""

from __future__ import annotations

from pathlib import Path

import joblib
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score

from my_ml_project.data import load_data, split_data
from my_ml_project.features import build_features
from my_ml_project.predict import predict

MODEL_PATH = Path(__file__).resolve().parent.parent / "models" / "model.pkl"


def main() -> None:
    if not MODEL_PATH.exists():
        raise SystemExit("No model found. Run `uv run scripts/train.py` first.")

    model = joblib.load(MODEL_PATH)
    _, test_df = split_data(load_data())  # same seed as train.py -> unseen rows
    X, y = build_features(test_df)
    preds = predict(model, X)

    print(f"Evaluated on {len(y)} held-out rows")
    print(f"  accuracy : {accuracy_score(y, preds):.3f}")
    print(f"  precision: {precision_score(y, preds):.3f}")
    print(f"  recall   : {recall_score(y, preds):.3f}")
    print(f"  f1       : {f1_score(y, preds):.3f}")


if __name__ == "__main__":
    main()
