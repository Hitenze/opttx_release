"""Type-II Anderson acceleration.

Walker & Ni (2011), https://doi.org/10.1137/10078356X.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp

from ..hparams import ScalarOrSchedule, positive_int, static_real
from ..solvers._subspace import push_row
from .base import Accelerator, BaseOptimizer


def _mixing_coefficients(
    history: jax.Array, valid: jax.Array, residual: jax.Array, regularization: float
) -> jax.Array:
    """Fit the residual by ridge regression on numerically resolved singular modes.

    The ridge of a mode is relative to the squared norms of the rows in it. Scaling
    the loss or the learning rate leaves the coefficients unchanged, and a small
    independent row keeps its weight next to a large one.
    """
    adjoint = jnp.where(valid[:, None], history.conj(), 0)
    u, s, vh = jnp.linalg.svd(adjoint, full_matrices=False)
    # Estimate cancellation per mode. A global cutoff can erase an independent
    # small row, while fitting numerical noise can split duplicate directions.
    magnitude = jnp.abs(u)
    largest = jnp.max(s, initial=0)
    relative = s / jnp.where(largest > 0, largest, 1)
    share = magnitude**2
    damping = jnp.sqrt(regularization * (share.T @ (share @ relative**2))) * largest
    error = s * (jnp.finfo(s.dtype).eps * min(adjoint.shape))
    cutoff = magnitude.T @ (magnitude @ error)
    keep = s > cutoff
    scale = jnp.where(keep, jnp.hypot(s, damping), 1)
    projected = jnp.matmul(vh, residual, precision=jax.lax.Precision.HIGHEST)
    modes = jnp.where(keep, (s / scale) * (projected / scale), 0)
    gamma = jnp.matmul(u, modes, precision=jax.lax.Precision.HIGHEST)
    return jnp.where(valid, gamma, 0)


class AAAccelerator(Accelerator):
    """Mix base updates using regularized least squares on residual differences.

    Store gradient differences and scale the whole history by the current
    learning rate before fitting the residual. The ridge is
    relative to the squared size of the stored differences. The thin SVD yields
    minimum-norm coefficients when regularization is zero. Set ensure_descent
    to retry the base proposal when the mixed step increases the loss.
    """

    _history_key = "aa"

    def __init__(
        self,
        base_optimizer: BaseOptimizer,
        learning_rate: ScalarOrSchedule = 1.0,
        beta: float = 1.0,
        mem_size: int = 5,
        regularization: float = 1e-6,
        *,
        ensure_descent: bool = False,
    ):
        self._configure(base_optimizer, learning_rate, ensure_descent)
        self.beta = static_real("beta", beta)
        self.mem_size = positive_int("mem_size", mem_size)
        self.regularization = static_real("regularization", regularization)

    def _mix(self, x, residual, learning_rate, history):
        m = history["m"]
        dx = push_row(history["DX_flat"], m, x - history["x_old_vec"])
        df = push_row(history["DF_flat"], m, residual - history["f_old_vec"])
        valid = push_row(history["valid_mask"], m, True)
        gamma = _mixing_coefficients(
            learning_rate * df, valid, learning_rate * residual, self.regularization
        )
        dx_correction = jnp.matmul(dx.T, gamma, precision=jax.lax.Precision.HIGHEST)
        df_correction = jnp.matmul(df.T, gamma, precision=jax.lax.Precision.HIGHEST)
        params = x - dx_correction + self.beta * learning_rate * (residual - df_correction)
        return params, dict(
            history, DX_flat=dx, DF_flat=df, valid_mask=valid, m=jnp.minimum(m + 1, self.mem_size)
        )
