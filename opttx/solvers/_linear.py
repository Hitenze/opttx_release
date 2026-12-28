"""Shared linear solver data structures and scaled PyTree arithmetic."""

from __future__ import annotations

from enum import IntEnum
from typing import Any, NamedTuple

import jax
import jax.numpy as jnp

from ..hparams import positive_int, reject_negative


class SolverStatus(IntEnum):
    CONVERGED = 0
    INITIAL_RESIDUAL = 1
    ITERATION_LIMIT = 2
    NONPOSITIVE_CURVATURE = 3
    BREAKDOWN = 4
    NONFINITE = 5
    INVALID_INPUT = 6


class SolverInfo(NamedTuple):
    """Norms are those of the initial and final recursive residuals."""

    iterations: jax.Array
    initial_residual: jax.Array
    residual: jax.Array
    converged: jax.Array
    reason: jax.Array
    matvecs: jax.Array


class SolveResult(NamedTuple):
    """A Krylov solution, scalar diagnostics and optional PCG history."""

    solution: Any
    info: SolverInfo
    history: dict[str, Any] | None = None


class _ScaledDot(NamedTuple):
    fraction: jnp.ndarray
    exponent: jnp.ndarray

    def shifted(self, exponent):
        return _ScaledDot(self.fraction, self.exponent + exponent)

    def times(self, other):
        """Multiply the mantissas so that neither product overflows."""
        left, le = jnp.frexp(self.fraction)
        right, re = jnp.frexp(other.fraction)
        return _ScaledDot(left * right, self.exponent + other.exponent + le + re)

    def ratio(self, other):
        def rescaled():
            num, ne = jnp.frexp(self.fraction)
            den, de = jnp.frexp(other.fraction)
            quotient = _divide(num, den)
            exponent = self.exponent - other.exponent + ne - de
            # JAX 0.10 differentiates ldexp at zero as if the exponent were zero.
            info = jnp.finfo(quotient.dtype)
            slope = jnp.ldexp(
                jnp.ones_like(quotient), jnp.clip(exponent, info.minexp, info.maxexp - 1)
            )
            return jnp.where(quotient == 0, quotient * slope, jnp.ldexp(quotient, exponent))

        return jax.lax.cond(
            (self.exponent == 0) & (other.exponent == 0),
            lambda: _divide(self.fraction, other.fraction),
            rescaled,
        )

    def norm(self, factor=None) -> jax.Array:
        """Apply a tolerance before restoring the scale of a possibly overflowing norm."""
        root = jnp.sqrt(jnp.where(self.exponent % 2, 2 * self.fraction, self.fraction))
        exponent = self.exponent // 2
        if factor is not None:
            mantissa, shift = jnp.frexp(jnp.asarray(factor, dtype=jnp.result_type(root, factor)))
            root, exponent = root * mantissa, exponent + shift
        # The norm of a finite residual can overflow. Reserve NaN for invalid
        # components so iteration can reduce an infinite initial norm.
        return jnp.where(jnp.isfinite(self.fraction), jnp.ldexp(root, exponent), jnp.nan)


def _tree_dot(a: Any, b: Any) -> jnp.ndarray:
    """Compute dot product of two pytrees."""
    leaves_a = jax.tree_util.tree_leaves(a)
    leaves_b = jax.tree_util.tree_leaves(b)
    dtype = jnp.result_type(jnp.float32, *leaves_a, *leaves_b)
    products = (
        jnp.sum(jnp.asarray(x, dtype) * jnp.asarray(y, dtype)) for x, y in zip(leaves_a, leaves_b)
    )
    return sum(products, jnp.zeros((), dtype=dtype))


def _vector_scale(tree, *, preserve_components=False):
    """Choose a binary scale, keeping nonzero components normal when used in a matvec."""
    leaves = jax.tree_util.tree_leaves(tree)
    dtype = jnp.result_type(jnp.float32, *leaves)
    real_dtype = jnp.empty((), dtype=dtype).real.dtype
    largest = jnp.zeros((), dtype=real_dtype)
    # Both the scale and its reciprocal must stay normal.
    upper_exp = jnp.int32(-jnp.finfo(real_dtype).minexp)
    for leaf in leaves:
        v = jnp.asarray(leaf)
        parts = (v.real, v.imag) if jnp.iscomplexobj(v) else (v,)
        for part in parts:
            mag = jnp.abs(part.astype(real_dtype))
            largest = jnp.maximum(largest, jnp.max(mag, initial=0))
            if preserve_components and jnp.issubdtype(part.dtype, jnp.floating):
                smallest = jnp.min(jnp.where(mag != 0, mag, jnp.inf), initial=jnp.inf)
                _, low = jnp.frexp(smallest)
                bound = low - 1 - jnp.finfo(part.dtype).minexp
                upper_exp = jnp.where(
                    jnp.isfinite(smallest), jnp.minimum(upper_exp, bound), upper_exp
                )
    _, exponent = jnp.frexp(largest)
    # Scaling up a tiny component must not push the largest one out of range.
    upper_exp = jnp.maximum(upper_exp, jnp.minimum(exponent - 1, 0))
    exponent = jnp.clip(exponent - 1, jnp.finfo(real_dtype).minexp, upper_exp)
    scale = jnp.ldexp(jnp.ones_like(largest), exponent)
    return scale, exponent


def _unit_direction(tree, scale):
    return jax.tree_util.tree_map(lambda v: (v / scale).astype(jnp.asarray(v).dtype), tree)


def _hermitian_dot(a, b):
    leaves = jax.tree_util.tree_leaves(a) + jax.tree_util.tree_leaves(b)
    dtype = jnp.result_type(jnp.float32, *leaves)
    if jnp.issubdtype(dtype, jnp.complexfloating):
        a = jax.tree_util.tree_map(jnp.conj, a)
    return _tree_dot(a, b)


def _scaled_dot(a, b):
    """Keep the powers of two outside the inner product and its subsequent ratios."""

    def rescaled():
        a_scale, a_exp = _vector_scale(a)
        b_scale, b_exp = _vector_scale(b)
        a_unit = jax.tree_util.tree_map(lambda v: v / a_scale, a)
        b_unit = jax.tree_util.tree_map(lambda v: v / b_scale, b)
        return _ScaledDot(_hermitian_dot(a_unit, b_unit).real, a_exp + b_exp)

    dot = _hermitian_dot(a, b).real
    normal = jnp.isfinite(dot) & (jnp.abs(dot) >= jnp.finfo(dot.dtype).tiny)
    return jax.lax.cond(normal, lambda: _ScaledDot(dot, jnp.int32(0)), rescaled)


def _tree_axpy(alpha: jnp.ndarray, x: Any, y: Any) -> Any:
    """Compute alpha * x + y in the destination leaf dtypes."""

    def update(xi, yi):
        dtype = jnp.asarray(yi).dtype
        if not jnp.issubdtype(dtype, jnp.inexact):
            raise TypeError("Krylov vectors must have inexact leaf dtypes")
        return (alpha * xi + yi).astype(dtype)

    return jax.tree_util.tree_map(update, x, y)


def _tree_scale(alpha: jnp.ndarray, x: Any) -> Any:
    return jax.tree_util.tree_map(lambda xi: (alpha * xi).astype(jnp.asarray(xi).dtype), x)


def _tree_zeros_like(x: Any) -> Any:
    return jax.tree_util.tree_map(jnp.zeros_like, x)


def checked_product(fn: Any, v: Any) -> Any:
    """Reject broadcasting and silent loss of vector components."""
    out = fn(v)
    layout: Any = jax.tree.structure(v)
    if layout != jax.tree.structure(out) or any(
        jnp.shape(x) != jnp.shape(y) or jnp.asarray(x).dtype != jnp.asarray(y).dtype
        for x, y in zip(jax.tree.leaves(v), jax.tree.leaves(out), strict=True)
    ):
        raise ValueError("A linear operator must preserve vector tree, shapes and dtypes")
    return jax.tree.map(jnp.asarray, out)


def vector_finite(tree: Any) -> jax.Array:
    finite = jnp.asarray(True)
    for v in jax.tree.leaves(tree):
        finite = finite & jnp.all(jnp.isfinite(v))
    return finite


def strong_types(*trees: Any) -> Any:
    """Fix scalar dtypes, which a loop carry would otherwise promote after one step."""
    return jax.tree.map(lambda x: jax.lax.convert_element_type(x, jnp.asarray(x).dtype), trees)


def _initial_residual(matvec, b, x0):
    if x0 is None:
        return _tree_zeros_like(b), b
    return x0, jax.tree_util.tree_map(jnp.subtract, b, checked_product(matvec, x0))


def _divide(numerator, denominator):
    """Divide nonzero denominators at their original scale; return zero at breakdown."""
    valid = denominator != 0
    return jnp.where(valid, numerator, 0) / jnp.where(valid, denominator, 1)


def setup(b: Any, x0: Any, maxiter: int, rtol: Any, atol: Any) -> tuple[jax.Array, jax.Array]:
    positive_int("maxiter", maxiter, allow_zero=True)
    for name, value in (("rtol", rtol), ("atol", atol)):
        reject_negative(name, value)
        if jnp.ndim(value) != 0 or jnp.iscomplexobj(value):
            raise ValueError(f"{name} must be a real scalar")
    for v in jax.tree.leaves((b, x0)):
        if not jnp.issubdtype(jnp.asarray(v).dtype, jnp.inexact):
            raise TypeError("Krylov vectors must have inexact leaf dtypes")
    if x0 is not None:
        layout: Any = jax.tree.structure(x0)
        if layout != jax.tree.structure(b) or any(
            jnp.shape(v) != jnp.shape(w) or jnp.asarray(v).dtype != jnp.asarray(w).dtype
            for v, w in zip(jax.tree.leaves(x0), jax.tree.leaves(b))
        ):
            raise ValueError("Initial guess must match the right hand side tree, shapes and dtypes")
    threshold = jnp.maximum(atol, _scaled_dot(b, b).norm(rtol))
    valid = (rtol >= 0) & (atol >= 0) & jnp.isfinite(rtol) & jnp.isfinite(atol)
    return threshold, jnp.where(valid, 0, SolverStatus.INVALID_INPUT).astype(jnp.int32)


def finish(
    k: jax.Array,
    start: jax.Array,
    end: jax.Array,
    threshold: jax.Array,
    failure: jax.Array,
    matvecs: jax.Array,
) -> SolverInfo:
    reason = jnp.select(
        [failure != 0, ~jnp.isfinite(end), end > threshold, k == 0],
        [
            failure,
            SolverStatus.NONFINITE,
            SolverStatus.ITERATION_LIMIT,
            SolverStatus.INITIAL_RESIDUAL,
        ],
        default=SolverStatus.CONVERGED,
    ).astype(jnp.int32)
    return SolverInfo(k, start, end, reason <= SolverStatus.INITIAL_RESIDUAL, reason, matvecs)


def iterate(init: Any, advance: Any, maxiter: int, threshold: jax.Array, fixed: bool) -> Any:
    """Mask inactive iterations even for fixed-length, reverse-mode scans."""

    def active(s: Any) -> jax.Array:
        return (s.k < maxiter) & (s.failure == 0) & (s.norm > threshold)

    if fixed:

        def step(i: int, s: Any) -> Any:
            return jax.lax.cond(active(s), advance, lambda x: x, s)

        return jax.lax.fori_loop(0, maxiter, step, init)
    return jax.lax.while_loop(active, advance, init)
