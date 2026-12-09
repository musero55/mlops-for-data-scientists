"""Load config/config.yaml once, so paths and hyperparameters live in one place."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

# src/my_ml_project/config.py -> project root is two levels above the package.
PROJECT_ROOT = Path(__file__).resolve().parents[2]
CONFIG_PATH = PROJECT_ROOT / "config" / "config.yaml"


def load_config() -> dict[str, Any]:
    """Return the parsed config.yaml as a dict."""
    return yaml.safe_load(CONFIG_PATH.read_text())
