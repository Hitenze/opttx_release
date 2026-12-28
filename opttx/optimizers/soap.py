"""SOAP adapts Adam moments in the eigenbases of gradient Gram matrices.

Vyas et al. (2024), https://arxiv.org/abs/2409.11321.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp

from ..hparams import ScalarOrSchedule, positive_int, static_bool, static_real
from ..objective import Objective
from ._matrix import MatrixOptimizer, update_grams
from ._utils import adam_update


def _shift(A: jnp.ndarray, jitter: float) -> jnp.ndarray:
    """Add jitter times the mean eigenvalue so that small gradients keep their basis."""
    mean = jnp.trace(A) / A.shape[0]
    return A + jitter * jnp.where(mean > 0, mean, 1.0) * jnp.eye(A.shape[0], dtype=A.dtype)


def _eigh_desc(A: jnp.ndarray, jitter: float) -> jnp.ndarray:
    """Return eigenvectors in descending eigenvalue order."""
    _, Q = jnp.linalg.eigh(_shift(A, jitter), symmetrize_input=False)
    return Q[:, ::-1]


def _qr_refresh(
    A: jnp.ndarray,
    Q: jnp.ndarray,
    V: jnp.ndarray,
    axis: int,
    jitter: float,
    power_iter_steps: int,
) -> tuple[jnp.ndarray, jnp.ndarray]:
    """Refresh basis using power iteration and QR decomposition."""
    est_eig = jnp.diag(Q.T @ A @ Q)
    sort_idx = jnp.argsort(est_eig)[::-1]
    V_perm = jnp.take(V, sort_idx, axis=axis)
    Q_sorted = Q[:, sort_idx]
    shifted = _shift(A, jitter)

    def iter_step(index: int, Q_curr: jnp.ndarray) -> jnp.ndarray:
        Q_new, _ = jnp.linalg.qr(shifted @ Q_curr)
        return Q_new

    Q_new = jax.lax.fori_loop(0, power_iter_steps, iter_step, Q_sorted)
    return Q_new, V_perm


class SOAP(MatrixOptimizer):
    """Run Adam in a periodically refreshed basis on eligible matrix axes.

    A matrix uses its first gradient to initialize the basis. Other leaves
    start updating immediately. Each leaf counts its own Adam updates.
    """

    def __init__(
        self,
        objective: Objective,
        learning_rate: ScalarOrSchedule = 1e-2,
        beta1: float = 0.95,
        beta2: float = 0.95,
        precond_beta: float = 0.95,
        eps: float = 1e-8,
        jitter: float = 1e-6,
        precond_frequency: int = 10,
        power_iter_steps: int = 1,
        weight_decay: ScalarOrSchedule = 0.0,
        wd_on_2d_only: bool = True,
        max_precond_dim: int | None = 10000,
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
        self.beta1 = static_real("beta1", beta1, unit=True)
        self.beta2 = static_real("beta2", beta2, unit=True)
        self.jitter = static_real("jitter", jitter)
        self.power_iter_steps = positive_int("power_iter_steps", power_iter_steps)
        self.wd_on_2d_only = static_bool("wd_on_2d_only", wd_on_2d_only)

    def _buffers(self, p, sides, rows, cols):
        return {
            "QL": jnp.eye(rows, dtype=p.dtype),
            "QR": jnp.eye(cols, dtype=p.dtype),
            "M": jnp.zeros_like(p),
            "V": jnp.zeros_like(p),
            "initialized": jnp.asarray(not sides.matrix),
            "count": jnp.int32(0),
        }

    def _refresh_due(self, t):
        return t % self.precond_frequency == 0

    def _update_leaf(self, p, g, state, sides, t, lr, wd):
        count = state["count"]
        ready = state["initialized"]
        if sides.matrix:
            direction, updated = self._projected_update(g, state, sides)
        else:
            direction, (m, v) = adam_update(
                g, state["M"], state["V"], self.beta1, self.beta2, self.eps, count + 1
            )
            updated = dict(state, M=m, V=v)
        updated["count"] = count + ready.astype(jnp.int32)

        # The dimension limit affects preconditioning only. Decay follows rank.
        start = p if self.wd_on_2d_only and p.ndim != 2 else p * (1.0 - lr * wd)
        return jnp.where(ready, start - lr * direction, p), updated

    def _projected_update(self, g, state, sides):
        left, right = update_grams(g, state, sides, self.precond_beta)
        ql, qr = state["QL"], state["QR"]
        count = state["count"] + 1

        def project(x, left_basis, right_basis):
            if sides.left:
                x = left_basis.T @ x
            if sides.right:
                x = x @ right_basis
            return x

        def initialize(_):
            return (
                jnp.zeros_like(g),
                _eigh_desc(left, self.jitter) if sides.left else ql,
                _eigh_desc(right, self.jitter) if sides.right else qr,
                jnp.zeros_like(g),
                jnp.zeros_like(g),
            )

        def advance(_):
            direction, (m, v) = adam_update(
                project(g, ql, qr),
                state["M"],
                state["V"],
                self.beta1,
                self.beta2,
                self.eps,
                count,
            )
            update = project(direction, ql.T, qr.T)

            def refresh(_):
                # Rotate the first moment through parameter space. Variances
                # follow the axis permutation from the QR refresh.
                moment = project(m, ql.T, qr.T)
                new_ql, new_qr, variance = ql, qr, v
                if sides.left:
                    new_ql, variance = _qr_refresh(
                        left, ql, variance, 0, self.jitter, self.power_iter_steps
                    )
                if sides.right:
                    new_qr, variance = _qr_refresh(
                        right, qr, variance, 1, self.jitter, self.power_iter_steps
                    )
                return new_ql, new_qr, project(moment, new_ql, new_qr), variance

            rotated = jax.lax.cond(
                self._refresh_due(count), refresh, lambda _: (ql, qr, m, v), None
            )
            return update.astype(g.dtype), *rotated

        direction, new_ql, new_qr, m, v = jax.lax.cond(
            state["initialized"], advance, initialize, None
        )
        return direction, dict(
            state, L=left, R=right, QL=new_ql, QR=new_qr, M=m, V=v, initialized=jnp.asarray(True)
        )
