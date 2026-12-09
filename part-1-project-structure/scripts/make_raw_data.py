"""Simulate an external data source: write a synthetic churn CSV to data/01_raw/.

    uv run scripts/make_raw_data.py

In a real project this file wouldn't exist: the raw data would arrive from a
database, an API or another team. Here it stands in for that source, so that
load_data() can read from data/01_raw/ exactly as it would with real data.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from my_ml_project.config import PROJECT_ROOT, load_config

N_ROWS = 2000


def make_churn_data(n_rows: int, seed: int) -> pd.DataFrame:
    """Synthetic churn data: newer, lower-income customers churn more."""
    rng = np.random.default_rng(seed)
    df = pd.DataFrame(
        {
            "age": rng.integers(18, 70, size=n_rows),
            "income": rng.normal(60_000, 15_000, size=n_rows).round(2),
            "tenure_months": rng.integers(1, 72, size=n_rows),
        }
    )
    churn_signal = (df["tenure_months"] < 12) | (df["income"] < 45_000)
    df["churned"] = (churn_signal & (rng.random(n_rows) < 0.8)).astype(int)
    return df


def main() -> None:
    config = load_config()
    seed = config["model"]["random_state"]
    raw_dir = PROJECT_ROOT / config["data"]["raw_dir"]

    df = make_churn_data(N_ROWS, seed)

    raw_dir.mkdir(parents=True, exist_ok=True)
    out_path = raw_dir / config["data"]["raw_file"]
    df.to_csv(out_path, index=False)
    print(f"Wrote {len(df)} rows to {out_path} (churn rate: {df['churned'].mean():.1%})")


if __name__ == "__main__":
    main()
