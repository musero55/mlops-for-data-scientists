"""Data loading and splitting.

`load_data` reads the raw CSV from data/01_raw/ (written by
scripts/make_raw_data.py, which stands in for an external source).
"""

from __future__ import annotations

import pandas as pd
from sklearn.model_selection import train_test_split

from my_ml_project.config import PROJECT_ROOT, load_config

EXPECTED_COLUMNS = {"age", "income", "tenure_months", "churned"}


def load_data() -> pd.DataFrame:
    """Load the raw churn dataset and check it has the columns we expect."""
    cfg = load_config()["data"]
    path = PROJECT_ROOT / cfg["raw_dir"] / cfg["raw_file"]
    if not path.exists():
        raise FileNotFoundError(
            f"No raw data at {path}. Run `uv run scripts/make_raw_data.py` first."
        )

    df = pd.read_csv(path)

    missing = EXPECTED_COLUMNS - set(df.columns)
    if missing:
        raise ValueError(f"Raw data is missing columns: {sorted(missing)}")
    return df.dropna()


def split_data(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Reproducible, stratified train/test split driven by config.yaml."""
    cfg = load_config()
    train_df, test_df = train_test_split(
        df,
        test_size=cfg["data"]["test_size"],
        random_state=cfg["model"]["random_state"],
        stratify=df[cfg["data"]["target"]],
    )
    return train_df, test_df
