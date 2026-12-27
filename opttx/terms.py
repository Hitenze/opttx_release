"""Loss terms and their model entry points."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Literal

from .apply import check_method


@dataclass(frozen=True)
class TermSpec:
    """Bind a named loss to a batch key and an optional Flax method.

    loss_fn(output, batch) returns a scalar or a (loss, metrics) pair.
    Use reduction="mean" when the loss is a vector with one value per sample.
    """

    name: str
    batch_key: str
    loss_fn: Callable[..., Any]
    method: Callable | str | None = None
    reduction: Literal["scalar", "mean"] = "scalar"

    def __post_init__(self):
        if not isinstance(self.name, str) or not self.name:
            raise ValueError("name must be a non-empty string")
        if not isinstance(self.batch_key, str) or not self.batch_key:
            raise ValueError("batch_key must be a non-empty string")
        if not callable(self.loss_fn):
            raise ValueError("loss_fn must be callable")
        check_method(self.method)
        if self.reduction not in ("scalar", "mean"):
            raise ValueError("reduction must be 'scalar' or 'mean'")
        if "/" in self.name:
            raise ValueError("term names cannot contain '/'")
