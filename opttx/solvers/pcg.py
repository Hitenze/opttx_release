"""Preconditioned CG with optional recycling of search directions and images.

Morales & Nocedal (2000), Automatic preconditioning by limited memory
quasi-Newton updating, SIAM J. Optim. 10(4), 1079–1096.
"""

from __future__ import annotations

from typing import Any, Callable, NamedTuple

import jax
import jax.numpy as jnp

from ._linear import (
    SolveResult,
    SolverStatus,
    _divide,
    _hermitian_dot,
    _initial_residual,
    _scaled_dot,
    _ScaledDot,
    _tree_axpy,
    _tree_scale,
    _unit_direction,
    _vector_scale,
    checked_product,
    finish,
    iterate,
    setup,
    strong_types,
    vector_finite,
)


class PCGState(NamedTuple):
    """State for PCG iteration."""

    x: Any  # Current solution (pytree)
    r: Any  # Residual (pytree)
    p: Any  # Search direction (pytree)
    rz: _ScaledDot
    failure: jax.Array
    norm: jax.Array
    k: jnp.ndarray  # Iteration count
    P: Any  # Harvested search directions, stacked pytree (maxiter leading axis)
    AP: Any  # Harvested A @ p images, stacked pytree (maxiter leading axis)


def _stacked_zeros_like(tree: Any, m: int) -> Any:
    """Zeros pytree whose leaves gain a leading axis of size m."""
    return jax.tree_util.tree_map(lambda leaf: jnp.zeros((m,) + leaf.shape, dtype=leaf.dtype), tree)


def _stacked_write(buf: Any, vec: Any, k: Any) -> Any:
    """Write pytree vec into slot k of a stacked pytree buffer."""
    return jax.tree_util.tree_map(
        lambda b, v: jax.lax.dynamic_update_index_in_dim(b, v.astype(b.dtype), k, 0),
        buf,
        vec,
    )


def _stacked_slice(buf: Any, i: int) -> Any:
    """Static-index slice buf[i] of a stacked pytree."""
    return jax.tree_util.tree_map(lambda b: b[i], buf)


def _stacked_roll_append(buf: Any, new: Any, block: int) -> Any:
    """Append one solve, discarding the oldest block of pairs."""
    return jax.tree_util.tree_map(
        lambda old, fresh: jnp.concatenate([old[block:], fresh], axis=0),
        buf,
        new,
    )


def _q0_from_harvest(P: Any, AP: Any, r0: Any, exponent) -> jnp.ndarray:
    """Return (pᵀ A p)/(pᵀ r) for the first preconditioned direction.

    An exact inverse gives one, also the default when there are no pairs.
    """
    p0 = _stacked_slice(P, 0)
    Ap0 = _stacked_slice(AP, 0)
    num = _scaled_dot(p0, Ap0)
    den = _scaled_dot(p0, r0)
    num = num.shifted(exponent)
    return jnp.where(den.fraction != 0, num.ratio(den), jnp.ones_like(num.fraction))


def make_lbfgs_preconditioner(P: Any, AP: Any) -> Callable[[Any], Any]:
    """Build a matrix-free L-BFGS inverse, ignoring invalid or non-positive pairs."""
    return _preconditioner(P, AP)[0]


def _preconditioner(P: Any, AP: Any) -> tuple[Callable[[Any], Any], jax.Array]:
    """Build an L-BFGS two-loop inverse from stacked (p, Ap) pairs.

    Early stopping can leave holes between blocks. Scale the initial
    inverse from the newest finite positive pair, or use identity if empty.
    """
    leaves = jax.tree_util.tree_leaves(P)
    m = int(leaves[0].shape[0]) if leaves else 0

    if m == 0:
        return (lambda v: v), jnp.int32(0)

    def normalize_pair(s, y):
        s_scale, s_exp = _vector_scale(s)
        _, y_exp = _vector_scale(y)
        scale = jnp.ldexp(jnp.ones_like(s_scale), (s_exp + y_exp) // 2)
        return jax.tree_util.tree_map(
            lambda v: jnp.asarray(v, jnp.result_type(v, jnp.float32)) / scale, (s, y)
        )

    P, AP = jax.vmap(normalize_pair)(P, AP)
    sy, yy = jax.vmap(lambda s, y: (_scaled_dot(s, y), _scaled_dot(y, y)))(P, AP)
    active = (
        (sy.fraction > 0)
        & (yy.fraction > 0)
        & jnp.isfinite(sy.fraction)
        & jnp.isfinite(yy.fraction)
    )

    def discard_invalid(x):
        mask = active.reshape((m,) + (1,) * (x.ndim - 1))
        return jnp.where(mask, x, 0.0)

    P, AP = jax.tree.map(discard_invalid, (P, AP))
    dots = jax.vmap(lambda s, y: _hermitian_dot(s, y).real)(P, AP)
    last = jnp.max(jnp.where(active, jnp.arange(m), -1))

    def last_or_one(dot):
        return _ScaledDot(
            jnp.where(last >= 0, dot.fraction[last], 1), jnp.where(last >= 0, dot.exponent[last], 0)
        )

    num, den = last_or_one(sy), last_or_one(yy)
    gamma = num.ratio(den)

    def rescaled_h0(q):
        nm, ne = jnp.frexp(num.fraction)
        dm, de = jnp.frexp(den.fraction)
        fraction = nm / dm
        exponent = num.exponent - den.exponent + ne - de

        def scale_part(v):
            vm, ve = jnp.frexp(v.astype(fraction.dtype))
            return jnp.ldexp(fraction * vm, exponent + ve)

        def scale_leaf(v):
            result = scale_part(v.real)
            if jnp.iscomplexobj(v):
                result = jax.lax.complex(result, scale_part(v.imag))
            return result.astype(v.dtype)

        return jax.tree_util.tree_map(scale_leaf, q)

    def minv(v: Any) -> Any:
        def backward(q, data):
            s, y, dot = data
            a = _divide(_hermitian_dot(s, q), dot)
            return _tree_axpy(-a, y, q), a

        q, alphas = jax.lax.scan(backward, v, (P, AP, dots), reverse=True)
        q = jax.lax.cond(
            jnp.isfinite(gamma) & (gamma != 0), lambda x: _tree_scale(gamma, x), rescaled_h0, q
        )

        def forward(q, data):
            s, y, dot, alpha = data
            beta = _divide(_hermitian_dot(y, q), dot)
            return _tree_axpy(alpha - beta, s, q), None

        return jax.lax.scan(forward, q, (P, AP, dots, alphas))[0]

    return minv, jnp.sum(active, dtype=jnp.int32)


def _pcg(matvec, b, minv, x0, maxiter, rtol, atol, *, fixed=False, harvest=True):
    """Shared CG and PCG recurrence. Only the latter allocates pair storage."""
    threshold, failure = setup(b, x0, maxiter, rtol, atol)
    b, x0 = strong_types(b, x0)
    x, r0 = _initial_residual(matvec, b, x0)
    apply = lambda v: v if minv is None or not maxiter else checked_product(minv, v)
    z = apply(r0)
    rr = _scaled_dot(r0, r0)
    norm = rr.norm()
    scale, exponent = _vector_scale(z, preserve_components=True)
    p = _unit_direction(z, scale)
    buffers = _stacked_zeros_like(b, maxiter) if harvest else None
    initial = PCGState(
        x,
        r0,
        p,
        rr if minv is None else _scaled_dot(r0, z),
        failure,
        norm,
        jnp.int32(0),
        buffers,
        buffers,
    )

    def advance(state):
        x, r, p, rz, _, _, k, P, AP = state
        ap = checked_product(matvec, p)
        pap = _scaled_dot(p, ap)
        alpha = rz.shifted(-exponent).ratio(pap)
        x1 = _tree_axpy(alpha, p, x)
        r1 = _tree_axpy(-alpha, ap, r)
        z1 = apply(r1)
        rr1 = _scaled_dot(r1, r1)
        norm1 = rr1.norm()
        rz1 = rr1 if minv is None else _scaled_dot(r1, z1)
        p1 = _tree_axpy(rz1.ratio(rz), p, _unit_direction(z1, scale))
        nonfinite = ~(
            jnp.isfinite(pap.fraction)
            & jnp.isfinite(rz.fraction)
            & ~jnp.isnan(norm1)
            & jnp.isfinite(alpha)
            & vector_finite(x1)
        )
        reason = jnp.select(
            [nonfinite, rz.fraction <= 0, pap.fraction <= 0],
            [SolverStatus.NONFINITE, SolverStatus.BREAKDOWN, SolverStatus.NONPOSITIVE_CURVATURE],
            default=0,
        ).astype(jnp.int32)
        if harvest:
            P = _stacked_write(P, p, k)
            AP = _stacked_write(AP, ap, k)
        proposed = PCGState(x1, r1, p1, rz1, reason, norm1, k + 1, P, AP)
        return jax.lax.cond(
            reason == 0, lambda: proposed, lambda: state._replace(k=k + 1, failure=reason)
        )

    final = iterate(initial, advance, maxiter, threshold, fixed) if maxiter else initial
    info = finish(
        final.k, norm, final.norm, threshold, final.failure, final.k + int(x0 is not None)
    )
    if not harvest:
        return SolveResult(final.x, info)

    def restore_pair(p, ap):
        pair = (p, ap)
        restored = _tree_scale(scale, pair)
        fits = jnp.array(True)
        for v, w in zip(jax.tree.leaves(pair), jax.tree.leaves(restored)):
            fits = fits & jnp.all(w / scale == v)
        return jax.tree.map(lambda v, w: jnp.where(fits, w, v), pair, restored)

    if maxiter:
        P, AP = jax.vmap(restore_pair, axis_size=maxiter)(final.P, final.AP)
        q0 = _q0_from_harvest(final.P, final.AP, r0, exponent)
    else:
        P, AP, q0 = final.P, final.AP, jnp.ones_like(norm)
    return SolveResult(final.x, info, {"P": P, "AP": AP, "q0": q0})


def pcg_solve(
    matvec: Callable[[Any], Any],
    b: Any,
    Minv: Callable[[Any], Any] | None = None,
    x0: Any = None,
    maxiter: int = 10,
    *,
    rtol: Any = 1e-5,
    atol: Any = 0.0,
) -> SolveResult:
    """Solve a positive definite system with an optional SPD inverse preconditioner.

    Uses the same norm criterion as cg_solve and records P, AP, and the first
    Rayleigh quotient q0. Pairs use a common binary scale if needed for range.
    """
    return _pcg(matvec, b, Minv, x0, maxiter, rtol, atol)


def pcg_solve_fori(
    matvec: Callable[[Any], Any],
    b: Any,
    Minv: Callable[[Any], Any] | None = None,
    x0: Any = None,
    maxiter: int = 10,
) -> SolveResult:
    """Use fixed loop bounds and report the actual number of effective iterations."""
    return _pcg(matvec, b, Minv, x0, maxiter, 0.0, 0.0, fixed=True)
