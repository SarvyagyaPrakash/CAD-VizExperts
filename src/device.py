"""Device detection and deterministic seed helpers."""

from __future__ import annotations

import random
import numpy as np
import torch


def get_device() -> torch.device:
    """Detect Apple Silicon MPS or CPU (no CUDA/paid APIs)."""
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def set_deterministic(seed: int = 42) -> None:
    """Fix all random seeds for reproducible results."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
