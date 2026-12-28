"""Serializable training state and mixed precision parameter storage."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from numbers import Number
from typing import TYPE_CHECKING, Any

import jax
import jax.numpy as jnp
import numpy as np
from flax import struct

if TYPE_CHECKING:
    from .optimizers.base import Optimizer


def _normalize_step(step: Any) -> jax.Array:
    value = jnp.asarray(step)
    if value.shape != ():
        raise ValueError("step must be a scalar jax.Array")
    if not jnp.issubdtype(value.dtype, jnp.integer):
        raise ValueError("step must be an integer dtype")
    return jnp.asarray(value, dtype=value.dtype)


def _low(leaf: Any) -> bool:
    return jnp.asarray(leaf).dtype in (jnp.float16, jnp.bfloat16)


def _masters(params: Any) -> tuple[jax.Array, ...]:
    """Only store shadows for low precision leaves, in pytree order."""
    return tuple(jnp.asarray(p, jnp.float32) for p in jax.tree.leaves(params) if _low(p))


def _strong(tree: Any) -> Any:
    """Convert leaves to arrays with fixed dtypes.

    A weakly typed scalar promotes differently from the same value after a
    rollback or a restored checkpoint.
    """

    def convert(leaf: Any) -> jax.Array:
        x = jnp.asarray(leaf)
        return jax.lax.convert_element_type(x, x.dtype) if getattr(x, "weak_type", False) else x

    return jax.tree.map(convert, tree)


def _cast_like(tree: Any, template: Any) -> Any:
    return jax.tree.map(lambda x, p: jnp.asarray(x, dtype=jnp.asarray(p).dtype), tree, template)


@struct.dataclass
class TrainState:
    """Training state for a single model.

    `step` and `rngs` are global. Switching resets only the optimizer's local
    state and history signature. Model weights are always stored in their
    original dtypes. Use `with_params` to replace weights from an external source.
    """

    step: jax.Array
    params: Any
    opt_state: Any
    apply_fn: Callable[..., Any] = struct.field(pytree_node=False)
    batch_stats: Any = None
    rngs: Mapping[str, jax.Array] | None = None
    master_params: tuple[jax.Array, ...] | None = None
    history_signature: jax.Array | None = None
    optimizer_name: str | None = struct.field(pytree_node=False, default=None)

    if TYPE_CHECKING:
        # Flax supplies this method in struct.dataclass.
        def replace(self, **changes: Any) -> TrainState: ...

    def __post_init__(self) -> None:
        # JAX reconstructs pytrees with placeholders while lowering and
        # with stacked steps at a vmap boundary. Neither is a new scalar step.
        if isinstance(self.step, (Number, np.ndarray, jax.Array)) and (
            self.master_params is None or jnp.ndim(self.step) == 0
        ):
            object.__setattr__(self, "step", _normalize_step(self.step))
        if self.master_params is None:
            object.__setattr__(self, "master_params", _masters(self.params))

    @classmethod
    def create(
        cls,
        *,
        apply_fn: Callable[..., Any],
        params: Any,
        optimizer: Optimizer | None = None,
        opt_state: Any = None,
        step: Any = 0,
        batch_stats: Any = None,
        rngs: Mapping[str, jax.Array] | None = None,
    ) -> TrainState:
        """Construct the model state and optionally initialize an optimizer."""
        if optimizer is not None and opt_state is not None:
            raise ValueError("Provide optimizer or opt_state, not both")
        state = cls(
            _normalize_step(step),
            _strong(params),
            opt_state,
            apply_fn,
            _strong(batch_stats),
            rngs,
        )
        return optimizer.init(state) if optimizer is not None else state

    def with_params(self, params: Any) -> TrainState:
        """Replace weights and clear incompatible optimizer history and shadows."""
        return self.replace(
            params=_strong(params),
            master_params=None,
            opt_state=None,
            optimizer_name=None,
            history_signature=None,
        )

    def switch_optimizer(
        self, optimizer: Optimizer, *, example_batch: Any = None, validate: bool = False
    ) -> TrainState:
        """Start a fresh optimization phase while preserving the global clock."""
        return optimizer.init(
            self.replace(opt_state=None, history_signature=None, optimizer_name=None),
            example_batch=example_batch,
            validate=validate,
        )

    def working_params(self) -> Any:
        """Return FP32 master leaves in place of FP16 and BF16 parameters."""
        if not self.master_params:
            return _strong(self.params)
        shadows = iter(self.master_params)
        return jax.tree.map(lambda p: next(shadows) if _low(p) else p, _strong(self.params))

    def _updated(self, params: Any, **updates: Any) -> TrainState:
        published = _cast_like(params, self.params)
        masters = tuple(
            jnp.asarray(x, jnp.float32)
            for x, p in zip(jax.tree.leaves(params), jax.tree.leaves(self.params), strict=True)
            if _low(p)
        )
        return self.replace(params=published, master_params=masters, step=self.step + 1, **updates)
