"""Anderson acceleration with truncated Gram–Schmidt.

Tang, Xu, He, Saad & Xi (2024), https://doi.org/10.1137/24M1648600.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, NamedTuple

import jax
import jax.numpy as jnp

from ..hparams import positive_int, reject_negative, static_real
from ._subspace import Basis, inexact_tree, subspace_layout, vector_norm


def _reverse(basis: Basis) -> Basis:
    """Reorthogonalize the oldest retained pair against the newly added pair."""
    dx, df = basis.directions, basis.images
    weight = jnp.dot(df[-1], df[0])
    first_f = df[0] - weight * df[-1]
    first_x = dx[0] - weight * dx[-1]
    length = vector_norm(first_f)
    bound = basis.bounds[0] + jnp.abs(weight) * basis.bounds[-1]
    return jax.lax.cond(
        length >= basis.eps,
        lambda: basis._replace(
            directions=dx.at[0].set(first_x / length),
            images=df.at[0].set(first_f / length),
            bounds=basis.bounds.at[0].set(bound / length),
        ),
        lambda: Basis.empty(first_f, basis.capacity),
    )


class TGSPair(NamedTuple):
    dx: jax.Array
    df: jax.Array
    growth: jax.Array
    restart: jax.Array

    def append_to(self, basis: Basis, reversed: bool) -> Basis:
        updated = basis.append(self.dx, self.df, self.growth)
        if reversed and basis.capacity > 1:
            updated = jax.lax.cond(basis.used >= basis.capacity, _reverse, lambda b: b, updated)
        return updated


def tgs_pair(basis: Basis, dx, df, *, safeguard, reversed) -> TGSPair:
    """Check accumulated growth before including the normalized differences."""
    dx, df, bound = basis.orthogonalize(dx, df, skip_oldest=reversed)
    norm = vector_norm(df)
    scale = jnp.maximum(norm, basis.eps)
    growth = bound / scale
    total = jnp.sqrt(jnp.sum(jnp.where(basis.valid, basis.bounds**2, 0.0)) + growth**2)
    restart = (total > safeguard) | (norm < basis.eps) | ~jnp.isfinite(norm)
    return TGSPair(dx / scale, df / scale, growth, restart)


def tgs_correction(basis: Basis, residual):
    weights = basis.coefficients(residual)[:, None]
    correction = -jnp.sum(basis.directions * weights, axis=0)
    remainder = residual - jnp.sum(basis.images * weights, axis=0)
    return correction, remainder


def tgs_solve_fori(
    grad_fn: Callable[[Any], Any],
    x0: Any,
    maxiter: int = 10,
    mem_size: int = 5,
    learning_rate: float = 1.0,
    safeguard: float = 1e3,
    reversed: bool = False,
) -> tuple[Any, int]:
    """Return (parameters, update count) after exactly maxiter TGS updates.

    The initial gradient step counts toward the budget. A degenerate difference
    or a growth bound above safeguard clears the basis. Set reversed to
    reorthogonalize the oldest retained pair when the window rolls over.
    """
    positive_int("maxiter", maxiter, allow_zero=True)
    positive_int("mem_size", mem_size)
    static_real("safeguard", safeguard, positive=True)
    reject_negative("learning_rate", learning_rate)
    x0 = inexact_tree(x0)
    if maxiter == 0:
        return x0, 0

    return iterate_tgs(
        grad_fn,
        x0,
        grad_fn(x0),
        maxiter=maxiter,
        mem_size=mem_size,
        learning_rate=learning_rate,
        safeguard=safeguard,
        reversed=reversed,
    )


def iterate_tgs(
    grad_fn, x0, initial_grad, *, maxiter, mem_size, learning_rate, safeguard, reversed
):
    x, pack, unpack = subspace_layout(x0)
    f = -pack(initial_grad)
    first = unpack(x + learning_rate * f)

    def advance(_, carry):
        params, previous_x, previous_f, basis = carry
        x = pack(params)
        f = -pack(grad_fn(params))
        pair = tgs_pair(
            basis, x - previous_x, f - previous_f, safeguard=safeguard, reversed=reversed
        )

        def restart(_):
            return unpack(x + learning_rate * f), Basis.empty(x, mem_size)

        def extrapolate(_):
            updated = pair.append_to(basis, reversed)
            correction, remainder = tgs_correction(updated, f)
            return unpack(x + (correction + learning_rate * remainder)), updated

        new_params, updated = jax.lax.cond(pair.restart, restart, extrapolate, None)
        return new_params, x, f, updated

    initial = (first, x, f, Basis.empty(x, mem_size))
    params, _, _, _ = jax.lax.fori_loop(1, maxiter, advance, initial)
    return params, maxiter
