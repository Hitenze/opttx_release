"""Carry NLTGCR search directions between batches."""

from __future__ import annotations

from typing import Any

import jax.numpy as jnp

from ..curvature import Curvature
from ..hparams import ScalarOrSchedule, positive_int
from ..objective import Objective
from ..solvers._subspace import Basis, subspace_layout
from .base import Proposal, Step
from .nltgcr import _NLTGCR


def _state(basis: Basis, total_iters):
    return {
        "P_flat": basis.directions,
        "AP_flat": basis.images,
        "xrec": basis.bounds,
        "valid_mask": basis.valid,
        "m": basis.used,
        "total_iters": total_iters,
    }


class CrossBatchNLTGCROptimizer(_NLTGCR):
    """Reuse up to mem_size pairs of directions and curvature images.

    Changes to loss weights, learning rate or damping clear the basis.
    The cumulative inner iteration count survives these resets.
    """

    tracks_weights = True
    history_parameters = ("learning_rate", "damping")

    def __init__(
        self,
        objective: Objective,
        learning_rate: ScalarOrSchedule = 0.01,
        damping: ScalarOrSchedule = 1e-3,
        iters_per_batch: int = 1,
        mem_size: int = 5,
        curvature_type: Curvature = "ggn",
        safeguard: float = 1e3,
    ):
        super().__init__(objective, learning_rate, damping, mem_size, curvature_type, safeguard)
        self.iters_per_batch = positive_int("iters_per_batch", iters_per_batch)

    def _init(self, params: Any) -> Any:
        vector, _, _ = subspace_layout(params)
        return _state(Basis.empty(vector, self.mem_size), jnp.int32(0))

    def _reset(self, params: Any, old: Any) -> Any:
        return {**self._init(params), "total_iters": old["total_iters"]}

    def _propose(self, step: Step, opt_state: Any) -> Proposal:
        basis = Basis(
            opt_state["P_flat"],
            opt_state["AP_flat"],
            opt_state["xrec"],
            opt_state["valid_mask"],
            opt_state["m"],
        )
        params, updated = self._solve(step, self.iters_per_batch, basis)
        return Proposal(
            params,
            _state(updated, opt_state["total_iters"] + self.iters_per_batch),
            {
                "solver/iterations": self.iters_per_batch,
                "solver/history_reset": step.reset,
                "solver/history_size": updated.used,
            },
        )
