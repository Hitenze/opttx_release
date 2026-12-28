"""Multi-term objectives. Bind randomness and weights once per outer step."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from numbers import Real
from types import MappingProxyType
from typing import Any

import jax
import jax.numpy as jnp
from flax.core import unfreeze

from .apply import apply_with_method
from .hparams import (
    ScalarOrSchedule,
    reject_negative,
    resolve_hparam,
    static_bool,
    validate_overrides,
)
from .metrics import ensure_metrics_static_and_scalar
from .state import TrainState, _cast_like
from .terms import TermSpec

Metrics = dict[str, jax.Array]
_RESERVED = (
    "loss",
    "weight",
    "hparams",
    "solver",
    "qn",
    "status",
    "accepted",
    "linesearch",
    "preconditioner",
    "accelerator",
    "optimizer",
)


def _store_like(updated: Any, stored: Any) -> Any:
    """Return mutable statistics in the container types and dtypes of the training state."""
    leaves, layout = jax.tree.flatten(unfreeze(updated))
    expected: Any = jax.tree.structure(unfreeze(stored))
    if layout != expected:
        raise ValueError("The model must preserve the structure of batch_stats")
    # Frozen and plain dictionaries both flatten in sorted key order.
    return _cast_like(jax.tree.unflatten(jax.tree.structure(stored), leaves), stored)


def _inactive(fn: Callable[..., Any], x: Any) -> Any:
    return jax.tree.map(lambda s: jnp.zeros(s.shape, s.dtype), jax.eval_shape(fn, x))


@dataclass(frozen=True)
class _Term:
    spec: TermSpec
    batch: Any
    weight: Any
    rngs: Mapping[str, jax.Array] | None

    def when_active(self, fn: Callable[..., Any], *, monitor: bool = False) -> Callable[..., Any]:
        """Keep inactive NaNs out of both forward and reverse differentiation."""

        def off(x: Any) -> Any:
            if monitor:
                return jax.lax.stop_gradient(fn(x))
            return _inactive(fn, x)

        if isinstance(self.weight, Real):
            return fn if self.weight != 0 else off

        def run(x: Any) -> Any:
            return jax.lax.cond(self.weight != 0, fn, off, x)

        return run

    def losses(self, output: Any) -> tuple[jax.Array, Metrics]:
        raw = self.spec.loss_fn(output, self.batch)
        loss, extra = raw if isinstance(raw, tuple) else (raw, {})
        loss = jnp.asarray(loss)
        if not jnp.issubdtype(loss.dtype, jnp.floating):
            raise TypeError(f"Term {self.spec.name!r} must return a floating-point loss")
        if self.spec.reduction == "mean":
            arrays = [x for x in jax.tree.leaves(self.batch) if getattr(x, "ndim", 0)]
            if loss.ndim != 1 or not arrays or any(loss.size != x.shape[0] for x in arrays):
                raise ValueError(f"Term {self.spec.name!r} must return one loss per sample")
        elif loss.ndim != 0:
            raise ValueError(f"Term {self.spec.name!r} must return a scalar loss")
        if not isinstance(extra, dict):
            raise TypeError("Term metrics must be a dict")
        return loss, extra

    def reduced(self, output: Any) -> tuple[jax.Array, Metrics]:
        loss, extra = self.losses(output)
        if self.spec.reduction == "mean":
            loss = jnp.mean(loss, dtype=jnp.result_type(loss, jnp.float32))
        return loss, extra


@dataclass(frozen=True)
class BoundObjective:
    """One batch and one deterministic set of random keys and weights."""

    terms: tuple[_Term, ...]
    apply_fn: Callable[..., Any]
    variables: Mapping[str, Any]
    update_stats: bool
    skip_zero: bool
    storage: Any = None

    def forward(self, term: _Term, params: Any) -> tuple[Any, Any]:
        if self.storage is not None:
            params = _cast_like(params, self.storage)
        variables = {**self.variables, "params": params}
        result = apply_with_method(
            self.apply_fn,
            variables,
            term.batch,
            method=term.spec.method,
            rngs=term.rngs,
            mutable=["batch_stats"] if self.update_stats else False,
        )
        stats = self.variables.get("batch_stats")
        if self.update_stats:
            output, updates = result
            return output, _store_like(updates["batch_stats"], stats)
        return result, stats

    def _evaluate_term(self, term: _Term, params: Any) -> tuple[Any, Metrics, Any]:
        def run(p: Any) -> tuple[Any, Metrics, Any]:
            out, stats = self.forward(term, p)
            loss, aux = term.reduced(out)
            return loss, aux, stats

        return term.when_active(run, monitor=not self.skip_zero)(params)

    def evaluate(self, params: Any) -> tuple[jax.Array, tuple[Metrics, Any]]:
        metrics: Metrics = {}
        total: Any = 0.0
        stats = self.variables.get("batch_stats")
        for term in self.terms:
            loss, aux, proposed = self._evaluate_term(term, params)
            ensure_metrics_static_and_scalar(aux)
            for key, value in aux.items():
                # Accelerators prefix the metrics of the wrapped optimizer with base/.
                root = key
                while root.startswith("base/"):
                    root = root.removeprefix("base/")
                if key in metrics or root.partition("/")[0] in _RESERVED:
                    raise ValueError(f"Duplicate or reserved auxiliary metric: {key!r}")
                metrics[key] = value
            name, weight = term.spec.name, term.weight
            metrics[f"loss/{name}"] = loss
            metrics[f"weight/{name}"] = jnp.asarray(weight)
            if isinstance(weight, Real) and weight != 0:
                total = total + weight * loss
            else:
                total = total + jnp.where(weight != 0, weight * loss, jnp.zeros_like(loss))
            if self.update_stats:
                stats = proposed
        metrics["loss"] = jnp.asarray(total)
        ensure_metrics_static_and_scalar(metrics, require_loss=True)
        return metrics["loss"], (metrics, stats)

    def loss(self, params: Any) -> jax.Array:
        return self.evaluate(params)[0]


class Objective:
    """A nonempty collection of named loss terms.

    Missing weights default to 1. Only declared names can be overridden.
    Inactive terms can report their raw values, or be skipped entirely with
    `skip_zero_weight=True`. A mutable statistics collection requires a single
    term and an apply function accepting Flax's `mutable` argument.
    """

    def __init__(
        self,
        terms: Sequence[TermSpec],
        loss_weights: Mapping[str, ScalarOrSchedule] | None = None,
        *,
        skip_zero_weight: bool = False,
        batch_stats_mode: str = "frozen",
    ):
        self.terms = tuple(terms)
        if not self.terms:
            raise ValueError("An objective must contain at least one term")
        if batch_stats_mode not in ("frozen", "update"):
            raise ValueError("batch_stats_mode must be 'frozen' or 'update'")
        if len(self.terms) > 1 and batch_stats_mode == "update":
            raise ValueError("Multi-term objectives cannot update batch_stats")
        self.batch_stats_mode = batch_stats_mode
        self.skip_zero_weight = static_bool("skip_zero_weight", skip_zero_weight)
        specs: dict[str, ScalarOrSchedule] = {}
        for term in self.terms:
            if not isinstance(term, TermSpec):
                raise TypeError("Every objective term must be a TermSpec")
            if term.name in specs:
                raise ValueError(f"Duplicate objective term name: {term.name!r}")
            specs[term.name] = 1.0
        validate_overrides(frozenset(specs), loss_weights)
        for name, value in (loss_weights or {}).items():
            specs[name] = reject_negative(f"weight/{name}", value)
        self.loss_weights = MappingProxyType(specs)

    def bind(
        self,
        apply_fn: Callable[..., Any],
        variables: Mapping[str, Any],
        batch: Mapping[str, Any],
        step: Any,
        *,
        rngs: Mapping[str, Any] | None = None,
        loss_weights: Mapping[str, Any] | None = None,
        storage: Any = None,
    ) -> BoundObjective:
        """Resolve one outer step, with a repeatable draw for every term."""
        if not isinstance(batch, Mapping):
            raise TypeError("batch must be a mapping")
        if self.batch_stats_mode == "update" and variables.get("batch_stats") is None:
            raise ValueError("Updating batch_stats requires initialized batch_stats")
        validate_overrides(frozenset(self.loss_weights), loss_weights)
        step_keys = {name: jax.random.fold_in(key, step) for name, key in (rngs or {}).items()}
        terms = []
        for i, term in enumerate(self.terms):
            if term.batch_key not in batch:
                raise ValueError(f"Missing batch key {term.batch_key!r} for term {term.name!r}")
            keys = (
                step_keys
                if len(self.terms) == 1
                else {name: jax.random.fold_in(key, i) for name, key in step_keys.items()}
            )
            weight = resolve_hparam(term.name, self.loss_weights[term.name], step, loss_weights)
            if isinstance(weight, Real):
                reject_negative(f"weight/{term.name}", weight)
            terms.append(_Term(term, batch[term.batch_key], weight, keys or None))
        return BoundObjective(
            tuple(terms),
            apply_fn,
            variables,
            self.batch_stats_mode == "update",
            self.skip_zero_weight,
            storage,
        )

    def _bind_state(
        self,
        state: TrainState,
        batch: Mapping[str, Any],
        loss_weights: Mapping[str, Any] | None = None,
    ) -> BoundObjective:
        variables = {"params": state.params}
        if state.batch_stats is not None:
            variables["batch_stats"] = state.batch_stats
        return self.bind(
            state.apply_fn,
            variables,
            batch,
            state.step,
            rngs=state.rngs,
            loss_weights=loss_weights,
            storage=state.params if state.master_params else None,
        )

    def evaluate(
        self,
        apply_fn: Callable[..., Any],
        variables: Mapping[str, Any],
        batch: Mapping[str, Any],
        step: Any,
        *,
        rngs: Mapping[str, Any] | None = None,
        loss_weights: Mapping[str, Any] | None = None,
    ) -> Metrics:
        """Evaluate without committing model statistics."""
        ctx = self.bind(apply_fn, variables, batch, step, rngs=rngs, loss_weights=loss_weights)
        return ctx.evaluate(variables.get("params", {}))[1][0]

    def evaluate_state(
        self,
        state: TrainState,
        batch: Mapping[str, Any],
        *,
        loss_weights: Mapping[str, Any] | None = None,
    ) -> Metrics:
        """Evaluate the current weights at the state's global step."""
        return self._bind_state(state, batch, loss_weights).evaluate(state.params)[1][0]

    def evaluate_after(
        self,
        before: TrainState,
        after: TrainState,
        batch: Mapping[str, Any],
        *,
        loss_weights: Mapping[str, Any] | None = None,
    ) -> Metrics:
        """Re-evaluate new parameters with the previous weights, statistics and draws."""
        return self._bind_state(before, batch, loss_weights).evaluate(after.params)[1][0]
