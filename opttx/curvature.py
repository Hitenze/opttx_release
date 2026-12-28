"""Matrix-free curvature, linearized at one batch, step and parameter tree."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from numbers import Real
from typing import Any, Literal

import jax
import jax.numpy as jnp
import numpy as np

from .hparams import reject_negative
from .objective import BoundObjective, Objective, _Term
from .state import _cast_like

Curvature = Literal["hessian", "ggn", "efisher"]
Matvec = Callable[[Any], Any]


def check_curvature(kind: Curvature) -> Curvature:
    if kind not in ("ggn", "efisher", "hessian"):
        raise ValueError(f"curvature_type must be 'ggn', 'efisher', or 'hessian', got {kind}")
    return kind


def _ggn(problem: BoundObjective, term: _Term, params: Any) -> Matvec:
    """Use the full batched Jacobian, including cross-sample dependencies."""

    model = term.when_active(lambda p: problem.forward(term, p)[0])
    shapes, layout = jax.tree.flatten(jax.eval_shape(model, params))
    moving = [jnp.issubdtype(x.dtype, jnp.inexact) for x in shapes]

    def forward(p: Any) -> tuple[list[Any], list[Any]]:
        leaves = jax.tree.leaves(model(p))
        return (
            [x for x, keep in zip(leaves, moving, strict=True) if keep],
            [x for x, keep in zip(leaves, moving, strict=True) if not keep],
        )

    out, jvp, constant = jax.linearize(forward, params, has_aux=True)
    _, vjp, _ = jax.vjp(forward, params, has_aux=True)

    def combine(active: list[Any]) -> Any:
        """Put integer and Boolean outputs back in place. They carry no tangent."""
        a, c = iter(active), iter(constant)
        return jax.tree.unflatten(layout, [next(a) if keep else next(c) for keep in moving])

    loss = term.when_active(lambda y: term.reduced(combine(y))[0])
    _, hy = jax.linearize(jax.grad(loss), out)
    return lambda v: vjp(hy(jvp(v)))[0]


def _efisher(problem: BoundObjective, term: _Term, params: Any) -> Matvec:
    if term.spec.reduction != "mean":
        raise ValueError(
            f"Empirical Fisher needs reduction='mean' and a per-sample loss vector for {term.spec.name!r}"
        )
    arrays = [x for x in jax.tree.leaves(term.batch) if getattr(x, "ndim", 0)]
    if not arrays or any(x.shape[0] != arrays[0].shape[0] for x in arrays):
        raise ValueError("Empirical Fisher needs consistent sample axes")
    count = arrays[0].shape[0]
    if count == 0:
        if not problem.skip_zero or isinstance(term.weight, Real) and term.weight != 0:
            raise ValueError(f"Empirical Fisher term {term.spec.name!r} has an empty batch")
        return lambda v: jax.tree.map(
            lambda x: jnp.full_like(x, jnp.where(term.weight == 0, 0.0, jnp.nan)), v
        )
    losses = term.when_active(lambda p: term.losses(problem.forward(term, p)[0])[0])
    _, jvp = jax.linearize(losses, params)
    _, vjp = jax.vjp(losses, params)
    # Average before the transpose. The sum over a large batch can overflow FP16.
    return lambda v: vjp(jvp(v) / count)[0]


def linearize_curvature(kind: str, problem: BoundObjective, params: Any) -> Matvec:
    """Build once per optimization step. Never keep the closure across steps."""
    if kind == "hessian":
        _, hvp = jax.linearize(jax.grad(problem.loss), params)
        return lambda v: hvp(v)
    builder = {"ggn": _ggn, "efisher": _efisher}[kind]
    parts = [(t.weight, builder(problem, t, params)) for t in problem.terms]

    def product(v: Any) -> Any:
        out = jax.tree.map(jnp.zeros_like, params)
        for weight, fn in parts:
            out = jax.tree.map(lambda a, x, w=weight: a + w * x, out, fn(v))
        return _cast_like(out, params)

    return product


def build_hessian_matvec(
    objective: Objective,
    apply_fn: Callable[..., Any],
    variables: Mapping[str, Any],
    batch: Mapping[str, Any],
    step: Any,
    *,
    rngs: Mapping[str, Any] | None = None,
    loss_weights: Mapping[str, Any] | None = None,
) -> Matvec:
    """Linearize the gradient of the full weighted loss, including model curvature."""
    bound = objective.bind(apply_fn, variables, batch, step, rngs=rngs, loss_weights=loss_weights)
    return linearize_curvature("hessian", bound, variables["params"])


def build_ggn_matvec(
    objective: Objective,
    apply_fn: Callable[..., Any],
    variables: Mapping[str, Any],
    batch: Mapping[str, Any],
    step: Any,
    *,
    rngs: Mapping[str, Any] | None = None,
    loss_weights: Mapping[str, Any] | None = None,
) -> Matvec:
    """Build sum(w J.T H_output J) for generalized Gauss–Newton products.

    The loss reduction supplies the normalization. Positive semidefiniteness
    requires nonnegative weights and convexity in each model output.
    """
    bound = objective.bind(apply_fn, variables, batch, step, rngs=rngs, loss_weights=loss_weights)
    return linearize_curvature("ggn", bound, variables["params"])


def build_efisher_matvec(
    objective: Objective,
    apply_fn: Callable[..., Any],
    variables: Mapping[str, Any],
    batch: Mapping[str, Any],
    step: Any,
    *,
    rngs: Mapping[str, Any] | None = None,
    loss_weights: Mapping[str, Any] | None = None,
) -> Matvec:
    """Build sum(w G.T G / n), with per-example loss gradients as rows of G.

    Use TermSpec(reduction="mean") and a vector of per-sample losses. The full
    batched model is evaluated before the individual losses are differentiated.
    """
    bound = objective.bind(apply_fn, variables, batch, step, rngs=rngs, loss_weights=loss_weights)
    return linearize_curvature("efisher", bound, variables["params"])


def build_damped_matvec(base_matvec: Matvec, damping: Any) -> Matvec:
    """Add a nonnegative Tikhonov shift to a matrix-free operator.

    A traced shift cannot be checked here. Validate it before compiling.
    """
    reject_negative("damping", damping)
    if isinstance(damping, (jax.Array, np.generic, np.ndarray)) and not isinstance(
        damping, jax.core.Tracer
    ):
        reject_negative("damping", np.asarray(damping).item())
    return _damped(base_matvec, damping)


def _damped(base_matvec: Matvec, damping: Any) -> Matvec:
    def damped(v: Any) -> Any:
        return jax.tree.map(
            lambda av, u: jnp.asarray(av + damping * u, dtype=jnp.asarray(u).dtype),
            base_matvec(v),
            v,
        )

    return damped
