"""Settings from config.yaml, project paths and random seed."""

from pathlib import Path
import random

import numpy as np
import yaml

# Root folder of the project (one level above this file: src/config.py)
PROJECT_ROOT = Path(__file__).resolve().parents[1]


def resolve_path(path):
    """Turn a path relative to the project root into a full path."""
    path = Path(path)
    if path.is_absolute():
        return path
    return PROJECT_ROOT / path


def load_config(config_path="config.yaml"):
    """Read the YAML config file and return it as a dict."""
    with open(resolve_path(config_path), "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def set_seed(seed=42):
    """Fix random seeds so that runs can be repeated with the same result."""
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
    except ImportError:
        return
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
