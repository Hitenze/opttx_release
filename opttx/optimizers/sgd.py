"""Stochastic gradient descent with optional momentum."""

from __future__ import annotations

from typing import Any

import jax
import jax.numpy as jnp

from ..hparams import (
    ScalarOrSchedule,
    reject_negative,
    static_bool,
    static_real,
)
from ..objective import Objective
from ._utils import apply_nesterov
from .base import BaseOptimizer, Proposal, Step


class SGD(BaseOptimizer):
    """SGD with classical or Nesterov momentum.

    Zero momentum needs no velocity buffers. See Polyak (1964) and Nesterov (1983).
    """

    DYNAMIC_HPARAMS = frozenset({"learning_rate"})

    _fuse_scan = True

    def __init__(
        self,
        objective: Objective,
        learning_rate: ScalarOrSchedule = 1e-2,
        momentum: float = 0.0,
        nesterov: bool = False,
    ):
        self.objective = objective
        self.learning_rate = reject_negative("learning_rate", learning_rate)
        self.momentum = static_real("momentum", momentum, unit=True)
        self.nesterov = static_bool("nesterov", nesterov)

    def _init(self, params: Any) -> Any:
        if self.momentum == 0:
            return {}
        return {"velocity": jax.tree.map(jnp.zeros_like, params)}

    def _propose(self, step: Step, opt_state: Any) -> Proposal:
        grads, lr = step.grads, step.hp["learning_rate"]
        new_state = {}
        if self.momentum == 0:
            direction = grads
        elif self.nesterov:
            direction, new_state["velocity"] = apply_nesterov(
                grads, opt_state["velocity"], self.momentum
            )
        else:
            direction = jax.tree.map(
                lambda v, g: self.momentum * v + g, opt_state["velocity"], grads
            )
            new_state["velocity"] = direction
        params = jax.tree.map(lambda p, d: p - lr * d, step.params, direction)
        return Proposal(params, new_state, {})
