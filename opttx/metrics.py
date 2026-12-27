"""Validate scalar metrics while tracing a step."""

from typing import Any

import jax


def ensure_metrics_static_and_scalar(metrics: Any, *, require_loss: bool = False) -> None:
    """Auxiliary metrics may omit the loss. A complete objective must include it."""
    if not isinstance(metrics, dict):
        raise TypeError(f"Metrics must be a dict, got {type(metrics)}")
    if require_loss and "loss" not in metrics:
        raise ValueError("Metrics must contain 'loss' key")
    for key, value in metrics.items():
        if not isinstance(key, str) or not key:
            raise TypeError("Metric keys must be nonempty strings")
        if not isinstance(value, jax.Array):
            raise ValueError(f"Metric '{key}' must be a jax.Array, got {type(value)}")
        if value.shape != ():
            raise ValueError(f"Metric '{key}' must be scalar, got shape {value.shape}")
