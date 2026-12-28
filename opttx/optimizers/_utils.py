"""Parameter updates shared across optimizers."""

from __future__ import annotations

import math
from numbers import Real
from typing import Any

import jax
import jax.numpy as jnp

from ..solvers._linear import SolveResult, SolverStatus
from .base import Proposal, Step


def krylov_proposal(
    step: Step,
    result: SolveResult,
    state: dict[str, Any],
    diagnostics: dict[str, Any] | None = None,
) -> Proposal:
    """Allow truncated solves and reject breakdowns or invalid products."""
    metrics = {f"solver/{k}": v for k, v in result.info._asdict().items()}
    if diagnostics:
        metrics.update(diagnostics)
    params = jax.tree.map(
        lambda p, d: p - step.hp["learning_rate"] * d, step.params, result.solution
    )
    return Proposal(params, state, metrics, result.info.reason <= SolverStatus.ITERATION_LIMIT)


def apply_momentum(grads: Any, momentum_state: Any, beta: float) -> Any:
    """Exponential moving average of gradients."""
    return jax.tree.map(
        lambda m, g: beta * m + (1.0 - beta) * g,
        momentum_state,
        grads,
    )


def apply_nesterov(grads: Any, momentum_state: Any, beta: float) -> tuple[Any, Any]:
    """Return the lookahead direction and updated velocity."""

    def advance(v, g):
        return beta * v + g

    new_velocity = jax.tree.map(advance, momentum_state, grads)
    direction = jax.tree.map(advance, new_velocity, grads)
    return direction, new_velocity


def bias_factor(beta: float, step: Any) -> jax.Array:
    """Return 1 - beta**step without losing it to FP32 rounding when beta is near one."""
    if beta > 0.999:
        return -jnp.expm1(step * math.log(beta))
    return 1.0 - jnp.power(beta, step)


def bias_correction(moment: Any, beta: float, step: jnp.ndarray) -> Any:
    """Remove the zero-initialization bias after step updates."""
    correction_factor = bias_factor(beta, step)
    return jax.tree.map(lambda m: m / correction_factor, moment)


def init_adam_state(params: Any) -> dict:
    """Initialize Adam moments in at least float32 precision."""
    moments = jax.tree.map(
        lambda p: jnp.zeros_like(p, dtype=jnp.result_type(p, jnp.float32)), params
    )
    return {
        "m": moments,
        "v": jax.tree.map(jnp.zeros_like, moments),
        "t": jnp.array(0, dtype=jnp.int32),
    }


def adam_update(
    grads: Any,
    m: Any,
    v: Any,
    beta1: float,
    beta2: float,
    eps: float,
    step: jnp.ndarray,
) -> tuple[Any, tuple[Any, Any]]:
    """Return the bias-corrected direction and both uncorrected moments."""
    grads = jax.tree.map(lambda g: jnp.asarray(g, dtype=jnp.result_type(g, jnp.float32)), grads)
    m_new = apply_momentum(grads, m, beta1)
    v_new = jax.tree.map(lambda v_i, g: beta2 * v_i + (1.0 - beta2) * (g * g), v, grads)

    m_hat = bias_correction(m_new, beta1, step)
    v_hat = bias_correction(v_new, beta2, step)

    direction = jax.tree.map(
        lambda m_h, v_h: m_h / (jnp.sqrt(v_h) + eps),
        m_hat,
        v_hat,
    )

    return direction, (m_new, v_new)


def decay_factor(p: Any, learning_rate: Any, weight_decay: Any) -> Any:
    """Return 1 - learning_rate * weight_decay in the precision of the parameter.

    A half precision override would round the factor to one.
    """
    rate, decay = (
        float(v) if isinstance(v, Real) else jnp.asarray(v, dtype=jnp.asarray(p).dtype)
        for v in (learning_rate, weight_decay)
    )
    return 1.0 - rate * decay


def apply_weight_decay(params: Any, learning_rate: float, weight_decay: float) -> Any:
    """Multiply each leaf by 1 - learning_rate * weight_decay."""
    return jax.tree.map(lambda p: p * decay_factor(p, learning_rate, weight_decay), params)
