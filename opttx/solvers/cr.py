"""Conjugate residuals for symmetric, possibly indefinite systems."""

from __future__ import annotations

from typing import Any, NamedTuple

import jax
import jax.numpy as jnp

from ..curvature import Matvec
from ._linear import (
    SolveResult,
    SolverStatus,
    _initial_residual,
    _scaled_dot,
    _ScaledDot,
    _tree_axpy,
    _unit_direction,
    _vector_scale,
    checked_product,
    finish,
    iterate,
    setup,
    vector_finite,
)


class CRState(NamedTuple):
    x: Any
    r: Any
    p: Any
    ap: Any
    numerator: _ScaledDot
    norm: jax.Array
    k: jax.Array
    lookahead: jax.Array
    failure: jax.Array


def _cr(matvec, b, x0, maxiter, rtol, atol, fixed=False):
    threshold, failure = setup(b, x0, maxiter, rtol, atol)
    x, r0 = _initial_residual(matvec, b, x0)
    norm = _scaled_dot(r0, r0).norm()
    scale, exponent = _vector_scale(r0, preserve_components=True)
    zero = _ScaledDot(jnp.zeros_like(norm), jnp.int32(0))
    zeros = jax.tree.map(jnp.zeros_like, r0)
    initial = CRState(x, r0, zeros, zeros, zero, norm, jnp.int32(0), jnp.asarray(False), failure)

    def advance(s):
        # Defer each product until the residual and the budget demand it.
        # After orthogonality use A r as the next direction and restart CR.
        direction = jax.lax.cond(s.lookahead, lambda: s.p, lambda: _unit_direction(s.r, scale))
        image = checked_product(matvec, direction)
        numerator = jax.lax.cond(
            s.lookahead, lambda: s.numerator, lambda: _scaled_dot(direction, image)
        )
        beta = jnp.where(s.lookahead, 0, numerator.ratio(s.numerator))
        p = _tree_axpy(beta, s.p, direction)
        ap = _tree_axpy(beta, s.ap, image)
        denom = _scaled_dot(ap, ap)
        finite = jnp.isfinite(denom.fraction) & jnp.isfinite(numerator.fraction)

        def change_direction():
            # <r, A²r> = ||Ar||² for a Hermitian system.
            a2 = _scaled_dot(image, image)
            valid = finite & jnp.isfinite(a2.fraction)
            code = jnp.where(valid, SolverStatus.BREAKDOWN, SolverStatus.NONFINITE)
            return jax.lax.cond(
                valid & (a2.fraction > 0) & ~s.lookahead,
                lambda: s._replace(
                    p=image, ap=zeros, numerator=a2, k=s.k + 1, lookahead=jnp.asarray(True)
                ),
                lambda: s._replace(k=s.k + 1, failure=jnp.int32(code)),
            )

        def project():
            alpha = numerator.shifted(exponent).ratio(denom)
            x = _tree_axpy(alpha, p, s.x)
            r = _tree_axpy(-alpha, ap, s.r)
            norm1 = _scaled_dot(r, r).norm()
            prev = jax.lax.cond(s.lookahead, lambda: zero, lambda: numerator)
            proposed = CRState(x, r, p, ap, prev, norm1, s.k + 1, jnp.asarray(False), s.failure)
            return jax.lax.cond(
                ~jnp.isnan(norm1) & vector_finite(x),
                lambda: proposed,
                lambda: s._replace(k=s.k + 1, failure=jnp.int32(SolverStatus.NONFINITE)),
            )

        return jax.lax.cond(
            ~finite | (numerator.fraction == 0) | (denom.fraction == 0),
            change_direction,
            project,
        )

    final = iterate(initial, advance, maxiter, threshold, fixed) if maxiter else initial
    matvecs = final.k + int(x0 is not None)
    return SolveResult(
        final.x, finish(final.k, norm, final.norm, threshold, final.failure, matvecs)
    )


def cr_solve(
    matvec: Matvec, b: Any, x0: Any = None, maxiter: int = 10, *, rtol: Any = 1e-5, atol: Any = 0.0
) -> SolveResult:
    """Solve Ax=b with a norm tolerance and one look-ahead step at orthogonality."""
    return _cr(matvec, b, x0, maxiter, rtol, atol)


def cr_solve_fori(matvec: Matvec, b: Any, x0: Any = None, maxiter: int = 10) -> SolveResult:
    """Execute fixed loop bounds, masking completed and broken recurrences."""
    return _cr(matvec, b, x0, maxiter, 0.0, 0.0, True)
