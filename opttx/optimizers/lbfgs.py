"""Limited-memory BFGS with a zoom line search (Liu & Nocedal, 1989)."""

from __future__ import annotations

from typing import Any, Optional

import jax
import jax.numpy as jnp
import optax

from ..hparams import (
    static_bool,
    static_real,
)
from ..objective import Objective
from ..state import _cast_like
from .base import BaseOptimizer, Proposal, Step


class LBFGSOptimizer(BaseOptimizer):
    """Run a line search with a fixed batch and random draw.

    Search directions and history use at least FP32. Trial points are rounded
    to the precision of the parameters and every search starts from a unit
    step. Changing loss weights clears the history.
    """

    DYNAMIC_HPARAMS: frozenset[str] = frozenset()

    def __init__(
        self,
        objective: Objective,
        learning_rate: Optional[float] = None,
        memory_size: int = 10,
        scale_init_precond: bool = True,
        max_linesearch_steps: int = 20,
    ):
        self.objective = objective
        self.learning_rate = (
            None if learning_rate is None else static_real("learning_rate", learning_rate)
        )
        if not all(type(n) is int and n > 0 for n in (memory_size, max_linesearch_steps)):
            raise ValueError("memory_size and max_linesearch_steps must be positive integers")
        self.memory_size = memory_size
        self.scale_init_precond = static_bool("scale_init_precond", scale_init_precond)
        self.max_linesearch_steps = max_linesearch_steps

        self._opt = optax.lbfgs(
            learning_rate=learning_rate,
            memory_size=memory_size,
            scale_init_precond=scale_init_precond,
            linesearch=optax.scale_by_zoom_linesearch(
                max_linesearch_steps=max_linesearch_steps,
                initial_guess_strategy="one",
            ),
        )

    tracks_weights = True

    def _init(self, params: Any) -> Any:
        return self._opt.init(params)

    def _propose(self, step: Step, opt_state: Any) -> Proposal:
        dtype = jnp.result_type(step.value, jnp.asarray(0.0).dtype, jnp.float32)

        def trial(params: Any) -> jax.Array:
            # The step size can promote FP32 leaves. Search over storable points only.
            return jnp.asarray(step.problem.loss(_cast_like(params, step.params)), dtype)

        updates, new = self._opt.update(
            step.grads,
            opt_state,
            step.params,
            value=jnp.asarray(step.value, dtype),
            grad=step.grads,
            value_fn=trial,
        )
        params = optax.apply_updates(step.params, updates)
        search = new[-1]
        info = search.info
        success = (
            jnp.isfinite(search.value)
            & jnp.isfinite(search.learning_rate)
            & (info.decrease_error <= 0)
            & (info.curvature_error <= 0)
        )
        return Proposal(
            params,
            new,
            {
                "linesearch/iterations": info.num_linesearch_steps,
                "linesearch/step_size": search.learning_rate,
                "linesearch/success": success,
                "linesearch/history_reset": step.reset,
            },
            success,
        )
