"""Muon updates for matrix parameters.

Jordan (2024), https://kellerjordan.github.io/posts/muon/.
"""

from __future__ import annotations

import math
from numbers import Real
from typing import Any

import jax
import jax.numpy as jnp

from ..hparams import ScalarOrSchedule, positive_int, reject_negative, static_bool, static_real
from ..objective import Objective
from ..solvers._linear import _vector_scale
from ._matrix import update_leaves
from ._utils import bias_factor, decay_factor
from .base import BaseOptimizer, Proposal, Step


def _newton_schulz(
    X: jnp.ndarray,
    steps: int,
    eps: float,
    ns_a: float,
    ns_b: float,
    ns_c: float,
) -> jnp.ndarray:
    """Run the polynomial iteration with the smaller Gram matrix."""
    # A power of two keeps the squares in range and changes no other digits.
    scale, _ = _vector_scale(X)
    X = X / scale
    X = X / (jnp.linalg.norm(X) + eps / scale)
    transpose = X.shape[0] > X.shape[1]

    def ns_step(x, _):
        gram = x @ x.T
        polynomial = ns_b * gram + (ns_c * gram) @ gram
        return ns_a * x + polynomial @ x, None

    result, _ = jax.lax.scan(ns_step, X.T if transpose else X, None, length=steps)
    return result.T if transpose else result


class MUON(BaseOptimizer):
    """Orthogonalize matrix momentum with Newton–Schulz iterations.

    Nonmatrix leaves use adaptive moments. With wd_on_2d_only enabled,
    only rank-two parameters receive weight decay.
    """

    DYNAMIC_HPARAMS = frozenset({"learning_rate", "weight_decay"})

    def __init__(
        self,
        objective: Objective,
        learning_rate: ScalarOrSchedule = 2e-2,
        beta: float = 0.95,
        beta1_1d: float = 0.9,
        beta2_1d: float = 0.999,
        ns_steps: int = 5,
        nesterov: bool = True,
        eps: float = 1e-7,
        weight_decay: ScalarOrSchedule = 0.0,
        wd_on_2d_only: bool = True,
        ns_coeffs: tuple[float, float, float] | None = None,
    ):
        self.objective = objective
        self.learning_rate = reject_negative("learning_rate", learning_rate)
        self.beta = static_real("beta", beta, unit=True)
        self.beta1_1d = static_real("beta1_1d", beta1_1d, unit=True)
        self.beta2_1d = static_real("beta2_1d", beta2_1d, unit=True)
        self.ns_steps = positive_int("ns_steps", ns_steps)
        self.nesterov = static_bool("nesterov", nesterov)
        self.eps = static_real("eps", eps, positive=True)
        self.weight_decay = reject_negative("weight_decay", weight_decay)
        self.wd_on_2d_only = static_bool("wd_on_2d_only", wd_on_2d_only)

        if ns_coeffs is None:
            ns_coeffs = (3.4445, -4.775, 2.0315)
        if len(ns_coeffs) != 3 or not all(
            isinstance(x, Real) and not isinstance(x, bool) and math.isfinite(x) for x in ns_coeffs
        ):
            raise ValueError("ns_coeffs must contain exactly three finite numbers")
        # NumPy scalars would promote FP32 matrices when x64 is enabled.
        self.ns_a, self.ns_b, self.ns_c = map(float, ns_coeffs)

    def _init(self, params: Any) -> Any:
        def init_leaf(p: jax.Array) -> dict[str, Any]:
            ps = {"momentum": jnp.zeros_like(p)}
            if p.ndim != 2:
                ps["variance"] = jnp.zeros_like(p)
            return ps

        return {"t": jnp.int32(0), "per_param": jax.tree.map(init_leaf, params)}

    def _propose(self, step: Step, opt_state: Any) -> Proposal:
        lr, wd = step.hp["learning_rate"], step.hp["weight_decay"]
        t = opt_state["t"] + 1

        def update_param(p, g, state):
            if not p.size:
                return p, state

            matrix = p.ndim == 2
            beta = self.beta if matrix else self.beta1_1d
            m = beta * state["momentum"] + (1.0 - beta) * g
            if self.nesterov:
                # Look ahead one step for momentum, but use the current gradient.
                direction = beta * (m / bias_factor(beta, t + 1)) + (1.0 - beta) * (
                    g / bias_factor(beta, t)
                )
            else:
                direction = m / bias_factor(beta, t)

            updated = {"momentum": m}
            if matrix:
                direction = _newton_schulz(
                    direction.astype(g.dtype),
                    self.ns_steps,
                    self.eps,
                    self.ns_a,
                    self.ns_b,
                    self.ns_c,
                )
                rows, cols = g.shape
                direction = direction * jnp.sqrt(jnp.maximum(1.0, cols / rows))
            else:
                v = self.beta2_1d * state["variance"] + (1.0 - self.beta2_1d) * (g**2)
                variance = v / bias_factor(self.beta2_1d, t)
                direction = direction / (jnp.sqrt(variance) + self.eps)
                updated["variance"] = v

            if matrix or not self.wd_on_2d_only:
                p = p * decay_factor(p, lr, wd)
            return p - lr * direction, updated

        params, states = update_leaves(
            update_param, step.params, step.grads, opt_state["per_param"]
        )
        return Proposal(params, {"t": t, "per_param": states}, {})
