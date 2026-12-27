"""Flax method dispatch for objective terms."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from typing import Any


def check_method(method: Any) -> None:
    if method is not None and not isinstance(method, str) and not callable(method):
        raise ValueError(f"method must be None, str, or callable, got {type(method)}")


def apply_with_method(
    apply_fn: Callable[..., Any],
    variables: dict[str, Any],
    *args: Any,
    method: Callable | str | None = None,
    training: bool | None = None,
    rngs: Mapping[str, Any] | None = None,
    mutable: bool | Sequence[str] = False,
    **kwargs: Any,
) -> Any:
    """Pass only requested Flax options. Mutable calls return (output, updates)."""
    check_method(method)
    if method is not None:
        kwargs["method"] = method
    if training is not None:
        kwargs["training"] = training
    if rngs is not None:
        kwargs["rngs"] = rngs
    if mutable:
        kwargs["mutable"] = mutable
    return apply_fn(variables, *args, **kwargs)
