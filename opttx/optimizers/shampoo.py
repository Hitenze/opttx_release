"""Shampoo preconditioning with damped inverse fourth roots.

Gupta, Koren & Singer (2018), https://arxiv.org/abs/1802.09568.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp

from ..hparams import ScalarOrSchedule, positive_int, static_real
from ..objective import Objective
from ..solvers._subspace import vector_norm
from ._matrix import MatrixOptimizer, update_grams
from ._utils import adam_update


def _compute_matrix_power(A: jax.Array, power: float, eps: float) -> jax.Array:
    """Scale the ridge by the largest eigenvalue of a symmetric Gram matrix."""
    values, vectors = jnp.linalg.eigh(A, symmetrize_input=False)
    largest = jnp.max(values)
    ridge = eps * jnp.maximum(largest, 1e-16)
    powers = (jnp.maximum(values, 0) + ridge) ** power
    root = vectors @ (powers[:, None] * vectors.T)
    # An empty Gram has no scale for relative damping. Keep the initial identity.
    return jnp.where(largest == 0, jnp.eye(A.shape[0], dtype=A.dtype), root)


def _limit_stale(direction, grad, sides, beta):
    """Cap the Frobenius norm at the upper bound for freshly updated Grams."""
    # L >= (1 - beta) G G.T and likewise for R. With two roots the squared
    # norm is at most rank(G)/(1 - beta). With one, use the nuclear norm bound.
    limit = (min(grad.shape) / (1 - beta)) ** 0.5
    if not (sides.left and sides.right):
        limit = jnp.sqrt(limit * vector_norm(grad))
    norm = vector_norm(direction)
    scale = jnp.where(norm > limit, limit / jnp.where(norm > 0, norm, 1), 1)
    return direction * scale.astype(direction.dtype)


class Shampoo(MatrixOptimizer):
    """Precondition matrix gradients and apply momentum to every leaf.

    Each eligible axis uses a damped inverse fourth root. Grafting matches
    the direction norm to an SGD or Adam step before momentum. Only Adam
    grafting stores extra moments. Between refreshes, ungrafted directions
    are bounded before momentum. Weight decay enters the gradient.
    """

    def __init__(
        self,
        objective: Objective,
        learning_rate: ScalarOrSchedule = 1e-3,
        momentum: float = 0.9,
        precond_beta: float = 0.9,
        eps: float = 1e-4,
        precond_frequency: int = 10,
        weight_decay: ScalarOrSchedule = 0.0,
        grafting: str = "none",
        grafting_beta1: float = 0.9,
        grafting_beta2: float = 0.999,
        max_precond_dim: int | None = 8192,
        start_preconditioning_step: int = 10,
    ):
        super().__init__(
            objective,
            learning_rate,
            precond_beta,
            eps,
            precond_frequency,
            weight_decay,
            max_precond_dim,
        )
        self.momentum = static_real("momentum", momentum, unit=True)
        self.grafting = grafting
        self.grafting_beta1 = static_real("grafting_beta1", grafting_beta1, unit=True)
        self.grafting_beta2 = static_real("grafting_beta2", grafting_beta2, unit=True)
        self.start_preconditioning_step = positive_int(
            "start_preconditioning_step", start_preconditioning_step, allow_zero=True
        )

        if grafting not in ("none", "sgd", "adam"):
            raise ValueError(f"grafting must be 'none', 'sgd', or 'adam', got {grafting}")

    def _buffers(self, p, sides, rows, cols):
        buffers = {
            "L_inv_4": jnp.eye(rows, dtype=p.dtype),
            "R_inv_4": jnp.eye(cols, dtype=p.dtype),
            "momentum": jnp.zeros_like(p),
        }
        if self.grafting == "adam" and sides.matrix:
            buffers.update(adam_m=jnp.zeros_like(p), adam_v=jnp.zeros_like(p))
        return buffers

    def _refresh_due(self, t):
        step = t + 1
        return (step % self.precond_frequency == 0) & (step >= self.start_preconditioning_step)

    def _update_leaf(self, p, g, state, sides, t, lr, wd):
        grad = g + wd * p
        direction = grad
        updated = dict(state)
        if sides.matrix:
            left, right = update_grams(grad, state, sides, self.precond_beta)
            roots = (state["L_inv_4"], state["R_inv_4"])

            def refresh(_):
                return (
                    _compute_matrix_power(left, -0.25, self.eps) if sides.left else roots[0],
                    _compute_matrix_power(right, -0.25, self.eps) if sides.right else roots[1],
                )

            lroot, rroot = jax.lax.cond(self._refresh_due(t), refresh, lambda _: roots, None)
            updated.update(L=left, R=right, L_inv_4=lroot, R_inv_4=rroot)
            if sides.left:
                direction = lroot @ direction
            if sides.right:
                direction = direction @ rroot

            if self.grafting != "none":
                reference = grad
                if self.grafting == "adam":
                    reference, (updated["adam_m"], updated["adam_v"]) = adam_update(
                        grad,
                        state["adam_m"],
                        state["adam_v"],
                        self.grafting_beta1,
                        self.grafting_beta2,
                        1e-8,
                        t + 1,
                    )
                # An absolute offset here would shrink the step for small gradients.
                length = vector_norm(direction)
                scale = vector_norm(reference) / jnp.where(length > 0, length, 1)
                direction = scale.astype(direction.dtype) * direction
            elif self.precond_frequency > 1:
                last = t - t % self.precond_frequency
                stale = (last >= max(1, self.start_preconditioning_step)) & ~self._refresh_due(t)
                direction = jax.lax.cond(
                    stale,
                    lambda d: _limit_stale(d, grad, sides, self.precond_beta),
                    lambda d: d,
                    direction,
                )

        updated["momentum"] = self.momentum * state["momentum"] + direction
        return p - lr * updated["momentum"], updated
