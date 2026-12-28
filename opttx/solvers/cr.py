"""Conjugate residuals for symmetric, possibly indefinite systems.

The switch between residual and image directions follows the modified conjugate
residual method of Chandra, Eisenstat & Schultz (1977).
"""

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
    strong_types,
    vector_finite,
)

# A step that removes less than this fraction of the residual norm leaves almost
# no new direction in it. For a semidefinite operator the numerator r.A r has no
# cancellation, and only a vanishing step calls for a different direction.
_STAGNATION = 1e-2
_ORTHOGONAL = 1e-6


class CRState(NamedTuple):
    x: Any
    r: Any
    p: Any
    ap: Any
    older_p: Any
    older_ap: Any
    numerator: _ScaledDot
    denom: _ScaledDot
    older_denom: _ScaledDot
    rr: _ScaledDot
    norm: jax.Array
    gain: jax.Array
    signs: jax.Array
    k: jax.Array
    stagnant: jax.Array
    failure: jax.Array


def _cr(matvec, b, x0, maxiter, rtol, atol, fixed=False):
    threshold, failure = setup(b, x0, maxiter, rtol, atol)
    b, x0 = strong_types(b, x0)
    x, r0 = _initial_residual(matvec, b, x0)
    rr = _scaled_dot(r0, r0)
    norm = rr.norm()
    scale, exponent = _vector_scale(r0, preserve_components=True)
    zero = _ScaledDot(jnp.zeros_like(norm), jnp.int32(0))
    zeros = jax.tree.map(jnp.zeros_like, r0)
    initial = CRState(
        x,
        r0,
        zeros,
        zeros,
        zeros,
        zeros,
        zero,
        zero,
        zero,
        rr,
        norm,
        jnp.zeros_like(norm),
        jnp.zeros(2, bool),
        jnp.int32(0),
        jnp.asarray(False),
        failure,
    )
    eps = jnp.finfo(norm.dtype).eps

    def size(tree):
        # Only used in stopping tests. Keep the square root out of the derivative.
        tree = jax.lax.stop_gradient(tree)
        return _scaled_dot(tree, tree).norm()

    def advance(s):
        # A p always enlarges the Krylov space. A r does so only if the last
        # step changed r, but keeps the shorter recurrence and rounds better.
        direction = jax.lax.cond(
            s.stagnant,
            lambda: _unit_direction(s.ap, _vector_scale(s.ap, preserve_components=True)[0]),
            lambda: _unit_direction(s.r, scale),
        )
        image = checked_product(matvec, direction)
        length = size(image)
        reach = size(direction)
        gain = jnp.maximum(s.gain, length / reach)
        slope = _scaled_dot(direction, image)
        level = slope.ratio(_scaled_dot(direction, direction))
        signs = s.signs | (jnp.stack([level, -level]) > 10 * eps * gain)

        def from_residual():
            beta = slope.ratio(s.numerator)
            return _tree_axpy(beta, s.p, direction), _tree_axpy(beta, s.ap, image), slope

        def from_image():
            last = -_scaled_dot(image, s.ap).ratio(s.denom)
            older = -_scaled_dot(image, s.older_ap).ratio(s.older_denom)
            p = _tree_axpy(older, s.older_p, _tree_axpy(last, s.p, direction))
            ap = _tree_axpy(older, s.older_ap, _tree_axpy(last, s.ap, image))
            return p, ap, _scaled_dot(_unit_direction(s.r, scale), ap)

        p, ap, numerator = jax.lax.cond(s.stagnant, from_image, from_residual)
        denom = _scaled_dot(ap, ap)
        projection = numerator.shifted(exponent)
        alpha = projection.ratio(denom)
        x = _tree_axpy(alpha, p, s.x)
        r = _tree_axpy(-alpha, ap, s.r)
        rr = _scaled_dot(r, r)
        norm = rr.norm()
        finite = (
            jnp.isfinite(denom.fraction)
            & jnp.isfinite(numerator.fraction)
            & ~jnp.isnan(norm)
            & vector_finite(x)
        )
        reduction = projection.times(projection).ratio(denom.times(s.rr))
        # Stop once the rounding error in A (alpha p) outweighs what the step
        # removes, or A r is rounding itself. The rest of r then lies in the null
        # space to working precision, and x is the best point this solve can reach.
        rounding = eps * gain * jnp.abs(alpha) * size(p)
        gained = jnp.maximum(reduction * s.norm, 1e-4 * initial.norm)
        unresolved = jnp.isfinite(rounding) & (rounding > gained)
        unresolved = unresolved | (~s.stagnant & (length <= eps * gain * reach))
        code = jnp.select(
            [~finite, denom.fraction == 0, unresolved],
            [SolverStatus.NONFINITE, SolverStatus.BREAKDOWN, SolverStatus.ITERATION_LIMIT],
            default=0,
        ).astype(jnp.int32)
        limit = jnp.where(jnp.all(signs), _STAGNATION, _ORTHOGONAL)
        proposed = CRState(
            x,
            r,
            p,
            ap,
            s.p,
            s.ap,
            numerator,
            denom,
            s.denom,
            rr,
            norm,
            gain,
            signs,
            s.k + 1,
            reduction < limit**2,
            code,
        )

        def discard():
            # Nothing is left of A p after orthogonalization. The space is
            # complete, so start again from the residual that rounding left.
            fresh = initial._replace(
                x=s.x, r=s.r, rr=s.rr, norm=s.norm, gain=gain, signs=signs, k=s.k + 1
            )
            stopped = s._replace(k=s.k + 1, failure=code)
            return jax.lax.cond(exhausted, lambda: fresh, lambda: stopped)

        exhausted = finite & s.stagnant & (denom.norm() <= 10 * eps * length)
        return jax.lax.cond((code == 0) & ~exhausted, lambda: proposed, discard)

    final = iterate(initial, advance, maxiter, threshold, fixed) if maxiter else initial
    matvecs = final.k + int(x0 is not None)
    return SolveResult(
        final.x, finish(final.k, norm, final.norm, threshold, final.failure, matvecs)
    )


def cr_solve(
    matvec: Matvec, b: Any, x0: Any = None, maxiter: int = 10, *, rtol: Any = 1e-5, atol: Any = 0.0
) -> SolveResult:
    """Solve Ax=b to a residual norm tolerance.

    When a step barely changes the residual, the next direction comes from the
    last image instead and stays orthogonal to the two preceding images. This
    keeps the residual minimal over the Krylov space of an indefinite system.
    """
    return _cr(matvec, b, x0, maxiter, rtol, atol)


def cr_solve_fori(matvec: Matvec, b: Any, x0: Any = None, maxiter: int = 10) -> SolveResult:
    """Execute fixed loop bounds, masking completed and broken recurrences."""
    return _cr(matvec, b, x0, maxiter, 0.0, 0.0, True)
