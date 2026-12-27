"""Truncated Gram–Schmidt updates within a single batch."""

from __future__ import annotations

from typing import Any

import jax
import jax.numpy as jnp

from ..hparams import (
    ScalarOrSchedule,
    positive_int,
    reject_negative,
    static_bool,
    static_real,
)
from ..objective import Objective
from ..solvers.tgs import iterate_tgs
from .base import BaseOptimizer, Proposal, Step, guard_descent


class TGSOptimizer(BaseOptimizer):
    """Take tgs_iters updates, starting with one gradient step.

    The learning rate applies to each inner update. With ensure_descent,
    an uphill proposal triggers a retry with a single gradient step.
    """

    def __init__(
        self,
        objective: Objective,
        learning_rate: ScalarOrSchedule = 0.1,
        tgs_iters: int = 5,
        mem_size: int = 5,
        safeguard: float = 1e3,
        reversed: bool = False,
        *,
        ensure_descent: bool = False,
    ):
        self.ensure_descent = static_bool("ensure_descent", ensure_descent)
        self.objective = objective
        self.learning_rate = reject_negative("learning_rate", learning_rate)
        self.tgs_iters = positive_int("tgs_iters", tgs_iters)
        self.mem_size = positive_int("mem_size", mem_size)
        self.safeguard = static_real("safeguard", safeguard, positive=True)
        self.reversed = static_bool("reversed", reversed)

    DYNAMIC_HPARAMS = frozenset({"learning_rate"})

    def _init(self, params: Any) -> Any:
        return {"total_tgs_iters": jnp.int32(0)}

    def _propose(self, step: Step, opt_state: Any) -> Proposal:
        grad_fn = jax.grad(step.problem.loss)
        new_params, tgs_iters = iterate_tgs(
            grad_fn=grad_fn,
            x0=step.params,
            initial_grad=step.grads,
            maxiter=self.tgs_iters,
            mem_size=self.mem_size,
            learning_rate=step.hp["learning_rate"],
            safeguard=self.safeguard,
            reversed=self.reversed,
        )

        new_opt_state = {
            "total_tgs_iters": opt_state["total_tgs_iters"] + tgs_iters,
        }

        trial = Proposal(new_params, new_opt_state, {"solver/iterations": tgs_iters})
        if not self.ensure_descent:
            return trial
        fallback = jax.tree.map(
            lambda p, g: (p - step.hp["learning_rate"] * g).astype(p.dtype), step.params, step.grads
        )
        return guard_descent(step, trial, Proposal(fallback, new_opt_state, {}), "solver/fallback")
