"""Resolve hyperparameters on the global training step."""

from __future__ import annotations

import math
import numbers
from typing import Any, Callable, Mapping, Optional, Union

import jax.numpy as jnp

ScalarOrSchedule = Union[float, int, Callable[[Any], Any]]


def resolve_hparam(
    name: str,
    spec: ScalarOrSchedule,
    step: Any,
    overrides: Optional[Mapping[str, Any]] = None,
) -> Any:
    """Use a one-step override, then a schedule or constant. Require a real scalar."""
    if overrides is not None and name in overrides:
        value = overrides[name]
    elif callable(spec):
        value = spec(step)
    else:
        value = spec
    if value is None or callable(value) or isinstance(value, (str, bytes)):
        raise TypeError(f"Hyperparameter {name!r} must be a real scalar")
    if jnp.ndim(value) != 0:
        raise ValueError(
            f"Hyperparameter '{name}' must resolve to a scalar, but got shape {jnp.shape(value)}."
        )
    if jnp.iscomplexobj(value) or jnp.issubdtype(jnp.asarray(value).dtype, jnp.bool_):
        raise TypeError(f"Hyperparameter {name!r} must be real")
    return value


def validate_overrides(
    allowed: "frozenset[str]",
    overrides: Optional[Mapping[str, Any]],
) -> None:
    """Reject unknown or structural keys before tracing the update."""
    if overrides is None:
        return
    if not isinstance(overrides, Mapping):
        raise TypeError(f"hparams must be a mapping of name -> scalar, got {type(overrides)}")
    if any(not isinstance(k, str) or not k for k in overrides):
        raise TypeError("Override keys must be nonempty strings")
    unknown = set(overrides) - set(allowed)
    if unknown:
        raise ValueError(
            f"Unknown runtime hyperparameter override(s) {sorted(unknown)}. "
            f"Allowed keys: {sorted(allowed)}."
        )


def reject_negative(name: str, value: Any) -> Any:
    """Reject invalid concrete numbers. Traced values are checked by step."""
    if not callable(value) and not isinstance(value, numbers.Real):
        resolve_hparam(name, value, 0)
    if isinstance(value, bool):
        raise TypeError(f"{name!r} must be a real scalar")
    if isinstance(value, numbers.Real):
        if not math.isfinite(value):
            raise ValueError(f"{name!r} must be finite")
        if value < 0:
            raise ValueError(f"'{name}' must be non-negative, got {value}.")
    return value


def reject_schedule(name: str, value: Any) -> Any:
    """Reject a schedule for a static option."""
    if callable(value):
        raise ValueError(f"'{name}' must be a static value, not a schedule/callable.")
    return value


def positive_int(name: str, value: int, *, allow_zero: bool = False) -> int:
    """Require static loop bounds. Booleans are not valid sizes."""
    reject_schedule(name, value)
    if type(value) is not int or value < int(not allow_zero):
        raise ValueError(f"{name} must be an int >= {int(not allow_zero)}")
    return value


def static_real(name: str, value: float, *, positive: bool = False, unit: bool = False) -> float:
    """Finite nonnegative constant, optionally positive or in [0, 1)."""
    reject_schedule(name, value)
    if isinstance(value, bool) or not isinstance(value, numbers.Real):
        raise TypeError(f"{name} must be a static real number")
    reject_negative(name, value)
    if positive and value == 0:
        raise ValueError(f"{name} must be positive")
    if unit and value >= 1:
        raise ValueError(f"{name} must be in [0, 1)")
    return float(value)


def static_bool(name: str, value: bool) -> bool:
    """Structural Boolean switches may not be schedules or scalars."""
    if type(value) is not bool:
        raise TypeError(f"{name} must be a static bool")
    return value
