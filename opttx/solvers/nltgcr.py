"""Nonlinear truncated generalized conjugate residuals (NLTGCR).

He, Tang, Zhao, Saad & Xi (2024), https://doi.org/10.1137/23M1576360.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import jax
import jax.numpy as jnp

from ..hparams import positive_int, reject_negative, static_real
from ._subspace import Basis, inexact_tree, subspace_layout, vector_norm

# Relative size below which a carried basis already contains a pair.
_KNOWN = 1e-2


def _scale(vector):
    """Factor out the largest component before taking norms or projecting."""
    largest = jnp.max(jnp.abs(vector))
    # Keep the reciprocal normal when a backend lowers division to multiplication.
    limit = 1.0 / float(jnp.finfo(vector.dtype).tiny)
    return jnp.minimum(jnp.where(largest > 0, largest, 1.0), limit)


def _seed(direction, image, capacity):
    """Leave the basis empty when the curvature image is zero.

    A nonfinite image must reach the parameters so that the step is rejected.
    """
    basis = Basis.empty(direction, capacity)
    scale = _scale(image)
    # Combining both divisors can overflow even when each stage is representable.
    unit, scaled = jax.lax.optimization_barrier((image / scale, direction / scale))
    length = jnp.linalg.norm(unit)
    valid = length != 0
    norm = jnp.where(valid, length, 1.0)
    p = jnp.where(valid, scaled / norm, 0.0)
    return Basis(
        basis.directions.at[0].set(p),
        basis.images.at[0].set(unit / norm),
        basis.bounds.at[0].set(jnp.max(jnp.abs(p))),
        basis.valid.at[0].set(valid),
        valid.astype(jnp.int32),
    )


def iterate_nltgcr(
    matvec, grad_fn, x0, initial_grad, *, maxiter, mem_size, learning_rate, safeguard, basis=None
):
    """Refresh the final basis only when it will be reused on the next batch."""
    _, pack, unpack = subspace_layout(x0)
    residual = jax.tree.map(jnp.negative, initial_grad)
    carry_basis = basis is not None

    def extend(history, r, ar):
        """Append a pair, or restart from it when the images are nearly dependent."""
        p, ap, bound = history.orthogonalize(r, ar)
        norm, length = vector_norm(ap), vector_norm(ar)
        scale = jnp.where(norm == 0, 1.0, norm)
        # The bound has units of inverse curvature. Multiplying by the curvature
        # along r makes the restart independent of the scale of the loss.
        growth = (bound / scale) * (length / vector_norm(r))
        usable = (growth <= safeguard) & (norm >= history.eps) & jnp.isfinite(norm)
        # A batch seen before adds nothing if the basis predicts both r and A r.
        # Restarting would drop the directions of all other batches.
        known = (
            carry_basis
            & (norm <= _KNOWN * length)
            & (jnp.max(jnp.abs(p)) <= _KNOWN * jnp.max(jnp.abs(r)))
        )
        return jax.lax.cond(
            usable,
            lambda: history.append(p / scale, ap / scale, bound / scale),
            lambda: jax.lax.cond(known, lambda: history, lambda: _seed(r, ar, mem_size)),
        )

    def seed(r):
        return _seed(pack(r), pack(matvec(r)), mem_size)

    if carry_basis:
        r = pack(residual)
        unit = r / _scale(r)
        # A residual outside the retained space would otherwise not move x.
        unseen = vector_norm(basis.coefficients(unit)) <= _KNOWN * vector_norm(unit)
        basis = jax.lax.cond(
            basis.used == 0,
            seed,
            lambda res: jax.lax.cond(
                unseen, lambda: extend(basis, r, pack(matvec(res))), lambda: basis
            ),
            residual,
        )
    else:
        basis = seed(residual)

    def project(x, r, history):
        scale = _scale(r)
        unit = r / scale
        weights = history.coefficients(unit)
        d = jnp.sum(history.directions * weights[:, None], axis=0)
        # Step to the side of the residual. With negative curvature this reverses
        # the projection and the residual can grow.
        d = jnp.where(jnp.dot(d, unit) > 0, -d, d)
        return unpack(pack(x) - learning_rate * d * scale)

    def advance(_, carry):
        x, r, history = carry
        x = project(x, r, history)
        residual = jax.tree.map(jnp.negative, grad_fn(x))
        r = pack(residual)
        return x, r, extend(history, r, pack(matvec(residual)))

    initial = (x0, pack(residual), basis)
    count = maxiter if carry_basis else maxiter - 1
    x, r, history = jax.lax.fori_loop(0, count, advance, initial)
    if carry_basis:
        return x, history
    return project(x, r, history), None


def nltgcr_solve_fori(
    matvec: Callable[[Any], Any],
    grad_fn: Callable[[Any], Any],
    x0: Any,
    maxiter: int = 10,
    mem_size: int = 5,
    learning_rate: float = 1.0,
    safeguard: float = 1e3,
) -> tuple[Any, int]:
    """Return (parameters, update count) after maxiter NLTGCR updates.

    Keep matvec fixed and recompute the gradient at each iterate. Restart
    from the current residual if the projected image vanishes or its
    normalized growth bound exceeds safeguard.
    """
    positive_int("maxiter", maxiter, allow_zero=True)
    positive_int("mem_size", mem_size)
    static_real("safeguard", safeguard, positive=True)
    reject_negative("learning_rate", learning_rate)
    x0 = inexact_tree(x0)
    if maxiter == 0:
        return x0, 0
    params, _ = iterate_nltgcr(
        matvec,
        grad_fn,
        x0,
        grad_fn(x0),
        maxiter=maxiter,
        mem_size=mem_size,
        learning_rate=learning_rate,
        safeguard=safeguard,
    )
    return params, maxiter
