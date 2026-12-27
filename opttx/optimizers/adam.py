"""Adam moment estimates and parameter updates."""

from __future__ import annotations

from typing import Any

import jax
import jax.numpy as jnp

from ..hparams import ScalarOrSchedule, reject_negative, static_real
from ..objective import Objective
from ._utils import adam_update, apply_weight_decay, init_adam_state
from .base import BaseOptimizer, Proposal, Step


class _AdamBase(BaseOptimizer):
    _fuse_scan = True

    def __init__(
        self,
        objective: Objective,
        learning_rate: ScalarOrSchedule = 1e-3,
        beta1: float = 0.9,
        beta2: float = 0.999,
        eps: float = 1e-8,
    ):
        self.objective = objective
        self.learning_rate = reject_negative("learning_rate", learning_rate)
        self.beta1 = static_real("beta1", beta1, unit=True)
        self.beta2 = static_real("beta2", beta2, unit=True)
        self.eps = static_real("eps", eps, positive=True)

    def _init(self, params: Any) -> Any:
        return init_adam_state(params)

    def _propose(self, step: Step, opt_state: Any) -> Proposal:
        params, grads, lr = step.params, step.grads, step.hp["learning_rate"]
        t = opt_state["t"] + 1
        direction, (m_new, v_new) = adam_update(
            grads,
            opt_state["m"],
            opt_state["v"],
            self.beta1,
            self.beta2,
            self.eps,
            t,
        )
        if "weight_decay" in step.hp:
            params = apply_weight_decay(params, lr, step.hp["weight_decay"])
        updated = jax.tree.map(
            lambda p, d: (p - lr * d).astype(jnp.asarray(p).dtype), params, direction
        )
        return Proposal(updated, {"m": m_new, "v": v_new, "t": t}, {})


class Adam(_AdamBase):
    """Adam with bias correction on the local update count.

    The learning-rate schedule follows the global step.
    Kingma & Ba (2014), https://arxiv.org/abs/1412.6980.
    """

    DYNAMIC_HPARAMS = frozenset({"learning_rate"})
