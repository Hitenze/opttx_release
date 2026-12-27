"""Scalar schedules for hyperparameters and loss weights."""

from __future__ import annotations

from typing import Any, Callable

import jax.numpy as jnp

from .hparams import positive_int, static_real


def _as_float(step: Any) -> Any:
    """Cast a (possibly traced) integer step to the default float dtype."""
    return jnp.asarray(step).astype(jnp.result_type(float))


def constant_schedule(value: float) -> Callable[[Any], Any]:
    """A schedule that always returns ``value`` (as a scalar array)."""

    value = static_real("value", value)

    def schedule(step: Any) -> Any:
        return _as_float(step) * 0.0 + value

    return schedule


def warmup_schedule(base_value: float, warmup_steps: int) -> Callable[[Any], Any]:
    """Ramp linearly from zero to base_value over warmup_steps, then hold."""
    base_value = static_real("base_value", base_value)
    denom = positive_int("warmup_steps", warmup_steps)

    def schedule(step: Any) -> Any:
        factor = jnp.minimum(1.0, _as_float(step) / denom)
        return base_value * factor

    return schedule
