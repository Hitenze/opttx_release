"""Conjugate residuals for symmetric curvature operators."""

from __future__ import annotations

from typing import Any

import jax.numpy as jnp

from ..curvature import Curvature, check_curvature
from ..hparams import (
    ScalarOrSchedule,
    positive_int,
    reject_negative,
)
from ..objective import Objective
from ..solvers.cr import cr_solve
from ._utils import krylov_proposal
from .base import BaseOptimizer, Proposal, Step


class CROptimizer(BaseOptimizer):
    """Solve (A + damping I) p = grad and subtract learning_rate * p.

    The Hessian may be indefinite. Inspect solver/reason and solver/residual
    to distinguish convergence, truncation and breakdown.
    """

    DYNAMIC_HPARAMS = frozenset({"learning_rate", "damping", "rtol", "atol"})

    def __init__(
        self,
        objective: Objective,
        learning_rate: ScalarOrSchedule = 1.0,
        damping: ScalarOrSchedule = 1e-3,
        cr_iters: int = 10,
        rtol: ScalarOrSchedule = 1e-5,
        atol: ScalarOrSchedule = 0.0,
        curvature_type: Curvature = "hessian",
    ):
        self.objective = objective
        self.learning_rate = reject_negative("learning_rate", learning_rate)
        self.damping = reject_negative("damping", damping)
        self.cr_iters = positive_int("cr_iters", cr_iters, allow_zero=True)
        self.rtol = reject_negative("rtol", rtol)
        self.atol = reject_negative("atol", atol)
        self.curvature_type = check_curvature(curvature_type)

    def _init(self, params: Any) -> dict[str, Any]:
        return {"total_cr_iters": jnp.int32(0)}

    def _propose(self, step: Step, opt_state: Any) -> Proposal:
        hp = step.hp
        mv = step.damped_curvature(self.curvature_type)
        result = cr_solve(mv, step.grads, maxiter=self.cr_iters, rtol=hp["rtol"], atol=hp["atol"])
        new = {"total_cr_iters": opt_state["total_cr_iters"] + result.info.iterations}
        return krylov_proposal(step, result, new)
