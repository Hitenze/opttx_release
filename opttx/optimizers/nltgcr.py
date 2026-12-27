"""NLTGCR with a fixed curvature operator per batch."""

from __future__ import annotations

from typing import Any

import jax
import jax.numpy as jnp

from ..curvature import Curvature, check_curvature
from ..hparams import ScalarOrSchedule, positive_int, reject_negative, static_real
from ..objective import Objective
from ..solvers._subspace import Basis
from ..solvers.nltgcr import iterate_nltgcr
from .base import BaseOptimizer, Proposal, Step


class _NLTGCR(BaseOptimizer):
    DYNAMIC_HPARAMS = frozenset({"learning_rate", "damping"})

    def __init__(self, objective, learning_rate, damping, mem_size, curvature_type, safeguard):
        self.objective = objective
        self.learning_rate = reject_negative("learning_rate", learning_rate)
        self.damping = reject_negative("damping", damping)
        self.mem_size = positive_int("mem_size", mem_size)
        self.curvature_type = check_curvature(curvature_type)
        self.safeguard = static_real("safeguard", safeguard, positive=True)

    def _solve(self, step: Step, iterations: int, basis: Basis | None = None):
        return iterate_nltgcr(
            step.damped_curvature(self.curvature_type),
            jax.grad(step.problem.loss),
            step.params,
            step.grads,
            maxiter=iterations,
            mem_size=self.mem_size,
            learning_rate=step.hp["learning_rate"],
            safeguard=self.safeguard,
            basis=basis,
        )


class NLTGCROptimizer(_NLTGCR):
    """Start a fresh search basis on each batch.

    Each inner update uses the current gradient and the same damped
    curvature operator. The learning rate applies to every inner update.
    """

    def __init__(
        self,
        objective: Objective,
        learning_rate: ScalarOrSchedule = 0.01,
        damping: ScalarOrSchedule = 1e-3,
        nltgcr_iters: int = 5,
        mem_size: int = 5,
        curvature_type: Curvature = "ggn",
        safeguard: float = 1e3,
    ):
        super().__init__(objective, learning_rate, damping, mem_size, curvature_type, safeguard)
        self.nltgcr_iters = positive_int("nltgcr_iters", nltgcr_iters)

    def _init(self, params: Any) -> Any:
        return {"total_nltgcr_iters": jnp.int32(0)}

    def _propose(self, step: Step, opt_state: Any) -> Proposal:
        params, _ = self._solve(step, self.nltgcr_iters)
        total = opt_state["total_nltgcr_iters"] + self.nltgcr_iters
        return Proposal(
            params, {"total_nltgcr_iters": total}, {"solver/iterations": self.nltgcr_iters}
        )
