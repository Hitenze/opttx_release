"""Matrix routes and state partitioning, keyed by the parameter treedef."""

from abc import abstractmethod
from collections.abc import Callable
from typing import Any, NamedTuple

import jax
import jax.numpy as jnp

from ..hparams import positive_int, reject_negative, static_real
from .base import BaseOptimizer, Proposal, Step


class Route(NamedTuple):
    matrix: bool
    left: bool
    right: bool


def route(p: Any, limit: int | None) -> Route:
    if p.ndim != 2 or min(p.shape) == 0:
        return Route(False, False, False)
    rows, cols = p.shape
    left = limit is None or rows <= limit
    right = limit is None or cols <= limit
    return Route(left or right, left, right)


def update_grams(g, state, sides: Route, beta):
    """Update the exponential averages of the row and column Gram matrices."""

    def average(old, gram):
        return beta * old + (1.0 - beta) * gram

    left, right = state["L"], state["R"]
    if sides.left:
        left = average(left, g @ g.T)
    if sides.right:
        right = average(right, g.T @ g)
    return left, right


class MatrixOptimizer(BaseOptimizer):
    """Route leaves to one-sided, two-sided or unpreconditioned updates."""

    DYNAMIC_HPARAMS = frozenset({"learning_rate", "weight_decay"})

    def __init__(
        self,
        objective,
        learning_rate,
        precond_beta,
        eps,
        precond_frequency,
        weight_decay,
        max_precond_dim,
    ):
        self.objective = objective
        self.learning_rate = reject_negative("learning_rate", learning_rate)
        self.precond_beta = static_real("precond_beta", precond_beta, unit=True)
        self.eps = static_real("eps", eps, positive=True)
        self.precond_frequency = positive_int("precond_frequency", precond_frequency)
        self.weight_decay = reject_negative("weight_decay", weight_decay)
        self.max_precond_dim = (
            None if max_precond_dim is None else positive_int("max_precond_dim", max_precond_dim)
        )

    def route(self, p: jax.Array) -> Route:
        return route(p, self.max_precond_dim)

    @abstractmethod
    def _buffers(self, p, sides, rows, cols): ...

    @abstractmethod
    def _refresh_due(self, t): ...

    @abstractmethod
    def _update_leaf(self, p, g, state, sides, t, lr, wd): ...

    def _init(self, params: Any) -> Any:
        def init_leaf(p):
            sides = self.route(p)
            rows = p.shape[0] if sides.left else 0
            cols = p.shape[1] if sides.right else 0
            return {
                "L": jnp.zeros((rows, rows), p.dtype),
                "R": jnp.zeros((cols, cols), p.dtype),
                **self._buffers(p, sides, rows, cols),
            }

        return {"t": jnp.int32(0), "per_param": jax.tree.map(init_leaf, params)}

    def _propose(self, step: Step, opt_state: Any) -> Proposal:
        t = opt_state["t"]

        def update(p, g, state):
            lr = jnp.asarray(step.hp["learning_rate"], dtype=p.dtype)
            wd = jnp.asarray(step.hp["weight_decay"], dtype=p.dtype)
            return self._update_leaf(p, g, state, self.route(p), t, lr, wd)

        params, states = update_leaves(update, step.params, step.grads, opt_state["per_param"])
        has_matrix = any(self.route(p).matrix for p in jax.tree.leaves(params))
        diff = jax.tree.map(jnp.subtract, params, step.params)
        update_norm = jnp.sqrt(sum(jnp.vdot(d, d).real for d in jax.tree.leaves(diff)))
        return Proposal(
            params,
            {"t": t + 1, "per_param": states},
            {
                "preconditioner/refreshed": self._refresh_due(t) & has_matrix,
                "preconditioner/update_norm": update_norm,
            },
        )


def update_leaves(fn: Callable[..., Any], params: Any, grads: Any, states: Any) -> tuple[Any, Any]:
    """Use the parameter structure as a prefix. Tuples and dict keys are unrestricted."""
    tree: Any
    leaves, tree = jax.tree.flatten(params)
    results = [
        fn(p, g, s)
        for p, g, s in zip(
            leaves, tree.flatten_up_to(grads), tree.flatten_up_to(states), strict=True
        )
    ]
    return tree.unflatten([x for x, _ in results]), tree.unflatten([s for _, s in results])
