"""Estimate persistent training buffers before allocating them on a device."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import jax

from .optimizers.base import Accelerator, Optimizer
from .optimizers.cg import CGOptimizer
from .optimizers.lbfgs import LBFGSOptimizer
from .optimizers.muon import MUON
from .optimizers.nltgcr_crossbatch import CrossBatchNLTGCROptimizer
from .optimizers.shampoo import Shampoo
from .optimizers.soap import SOAP
from .state import TrainState


@dataclass(frozen=True)
class StateEstimate:
    """Byte counts for parameters, master copies and optimizer buffers.

    History is a subset of optimizer_bytes. Excludes batch data, model
    collections, RNGs, global step, compiled code and temporary workspace.
    """

    parameter_bytes: int
    master_bytes: int
    optimizer_bytes: int
    history_bytes: int
    largest_buffer: str
    largest_buffer_bytes: int
    routes: dict[str, str]

    @property
    def total_bytes(self) -> int:
        """Total persistent storage for parameters and optimizer buffers."""
        return self.parameter_bytes + self.master_bytes + self.optimizer_bytes


def _size(x: Any) -> int:
    # JAX extended dtypes, including typed PRNG keys, can occupy multiple
    # machine words and need not be convertible to a NumPy dtype.
    return int(x.size * x.dtype.itemsize)


def _history(optimizer: Optimizer, state: Any) -> Any:
    if isinstance(optimizer, Accelerator):
        h = state[optimizer._history_key]
        return (
            h["DX_flat"],
            h["DF_flat"],
            h["x_old_vec"],
            h["f_old_vec"],
            _history(optimizer.base, state["base"]),
        )
    if isinstance(optimizer, CGOptimizer) and optimizer.precond == "qn":
        return state["qn_S"], state["qn_Y"]
    if isinstance(optimizer, CrossBatchNLTGCROptimizer):
        return state["P_flat"], state["AP_flat"]
    if isinstance(optimizer, LBFGSOptimizer):
        return state[0].diff_params_memory, state[0].diff_updates_memory
    return ()


def estimate_state_bytes(optimizer: Optimizer, params: Any) -> StateEstimate:
    """Trace initialization without allocating any model-sized buffers.

    Accepts a pytree of arrays or jax.ShapeDtypeStruct objects. Routes describe
    matrix treatment for SOAP, Shampoo and MUON. "history_bytes" counts stored
    directions, gradients and curvature images of subspace methods.
    """

    def layout(p: Any) -> tuple[Any, ...]:
        state = optimizer.init(TrainState.create(params=p, apply_fn=lambda v, x: x))
        return state.params, state.master_params, state.opt_state, state.history_signature

    actual, masters, internal, signature = jax.eval_shape(layout, params)
    sizes = {
        jax.tree_util.keystr(path) or "<root>": _size(x)
        for path, x in jax.tree_util.tree_leaves_with_path(internal)
    }
    if signature is not None:
        sizes["history_signature"] = _size(signature)
    history = sum(map(_size, jax.tree.leaves(_history(optimizer, internal))))
    largest = max(sizes, key=lambda key: sizes[key], default="")
    routes: dict[str, str] = {}
    inner = optimizer
    while isinstance(inner, Accelerator):
        inner = inner.base
    for path, p in jax.tree_util.tree_leaves_with_path(actual):
        name = jax.tree_util.keystr(path) or "<root>"
        if isinstance(inner, (SOAP, Shampoo)):
            route = inner.route(p)
            routes[name] = (
                "both"
                if route.left and route.right
                else "left"
                if route.left
                else "right"
                if route.right
                else "adam"
                if isinstance(inner, SOAP)
                else "momentum"
            )
        elif isinstance(inner, MUON):
            routes[name] = "empty" if not p.size else "newton-schulz" if p.ndim == 2 else "adamw"
    return StateEstimate(
        sum(map(_size, jax.tree.leaves(actual))),
        sum(map(_size, jax.tree.leaves(masters))),
        sum(sizes.values()),
        history,
        largest,
        sizes.get(largest, 0),
        routes,
    )
