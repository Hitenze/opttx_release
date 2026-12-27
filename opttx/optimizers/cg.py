"""Damped conjugate gradients for positive definite curvature operators."""

from __future__ import annotations

from typing import Any, Literal, Optional

import jax
import jax.numpy as jnp

from ..curvature import Curvature, check_curvature
from ..hparams import (
    ScalarOrSchedule,
    positive_int,
    reject_negative,
    static_real,
)
from ..objective import Objective
from ..solvers.cg import cg_solve
from ..solvers.pcg import (
    _preconditioner,
    _stacked_roll_append,
    _stacked_zeros_like,
    pcg_solve,
)
from ._utils import krylov_proposal
from .base import BaseOptimizer, Proposal, Step


class CGOptimizer(BaseOptimizer):
    """Solve (A + damping I) p = grad, then subtract learning_rate * p.

    The solve stops at max(atol, rtol * ||grad||) or cg_iters iterations.
    With precond="qn", store up to qn_window * cg_iters pairs (p, Ap).
    Changing the loss weights or damping resets the history. qn_reset_tau
    also clears pairs when the preceding quotient leaves (1/tau, tau).
    """

    DYNAMIC_HPARAMS = frozenset({"learning_rate", "damping", "rtol", "atol"})

    def __init__(
        self,
        objective: Objective,
        learning_rate: ScalarOrSchedule = 1.0,
        damping: ScalarOrSchedule = 1e-3,
        cg_iters: int = 10,
        rtol: ScalarOrSchedule = 1e-5,
        atol: ScalarOrSchedule = 0.0,
        curvature_type: Curvature = "ggn",
        precond: Optional[Literal["qn"]] = None,
        qn_window: int = 1,
        qn_reset_tau: Optional[float] = None,
    ):
        self.objective = objective
        self.learning_rate = reject_negative("learning_rate", learning_rate)
        self.damping = reject_negative("damping", damping)
        self.cg_iters = positive_int("cg_iters", cg_iters, allow_zero=True)
        self.rtol = reject_negative("rtol", rtol)
        self.atol = reject_negative("atol", atol)
        self.curvature_type = check_curvature(curvature_type)
        self.precond = precond
        self.tracks_weights = precond == "qn"
        self.history_parameters = ("damping",) if self.tracks_weights else ()
        self.qn_window = positive_int("qn_window", qn_window)
        self.qn_reset_tau = (
            None if qn_reset_tau is None else static_real("qn_reset_tau", qn_reset_tau)
        )

        if precond not in (None, "qn"):
            raise ValueError(f"precond must be None or 'qn', got {precond}")
        if precond == "qn" and curvature_type == "hessian":
            raise ValueError("precond='qn' requires a PSD curvature. Use 'ggn' or 'efisher'.")
        if qn_window != 1 and precond != "qn":
            raise ValueError("qn_window requires precond='qn'")
        if qn_reset_tau is not None:
            if precond != "qn":
                raise ValueError("qn_reset_tau requires precond='qn'")
            if qn_reset_tau <= 1.0:
                raise ValueError(
                    f"'qn_reset_tau' must be > 1 (memory is kept while "
                    f"1/tau < q0 < tau), got {qn_reset_tau}"
                )

    def _init(self, params: Any) -> dict[str, Any]:
        state: dict[str, Any] = {"total_cg_iters": jnp.int32(0)}
        if self.precond:
            rows = self.qn_window * self.cg_iters
            state.update(
                qn_S=_stacked_zeros_like(params, rows),
                qn_Y=_stacked_zeros_like(params, rows),
                qn_q=jnp.ones((), dtype=jnp.result_type(*jax.tree.leaves(params))),
            )
        return state

    def _reset(self, params: Any, old: Any) -> Any:
        return {**self._init(params), "total_cg_iters": old["total_cg_iters"]}

    def _propose(self, step: Step, opt_state: Any) -> Proposal:
        hp = step.hp
        mv = step.damped_curvature(self.curvature_type)
        metrics: dict[str, Any] = {}
        new: dict[str, Any] = {}
        if self.precond:
            S, Y = opt_state["qn_S"], opt_state["qn_Y"]
            q = opt_state["qn_q"]
            stale = jnp.asarray(False)
            if self.qn_reset_tau is not None:
                tau = self.qn_reset_tau
                stale = ~((q > 1 / tau) & (q < tau))
                S, Y = jax.tree.map(lambda v: jnp.where(stale, 0, v), (S, Y))
            inv, count = _preconditioner(S, Y)
            result = pcg_solve(
                mv, step.grads, Minv=inv, maxiter=self.cg_iters, rtol=hp["rtol"], atol=hp["atol"]
            )
            harvest = result.history
            assert harvest is not None
            q0 = harvest["q0"]
            new.update(
                qn_q=jnp.where(count > 0, q0, 1.0).astype(q.dtype),
                qn_S=_stacked_roll_append(S, harvest["P"], self.cg_iters),
                qn_Y=_stacked_roll_append(Y, harvest["AP"], self.cg_iters),
            )
            metrics.update(
                {
                    "qn/q0": q0,
                    "qn/reset": stale | step.reset,
                    "qn/active_pairs": count,
                    "qn/capacity": self.qn_window * self.cg_iters,
                }
            )
        else:
            result = cg_solve(
                mv, step.grads, maxiter=self.cg_iters, rtol=hp["rtol"], atol=hp["atol"]
            )
        new["total_cg_iters"] = opt_state["total_cg_iters"] + result.info.iterations
        return krylov_proposal(step, result, new, metrics)
