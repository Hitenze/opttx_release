"""Integrate Optax with the OptTx objective and the global step."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping
from typing import Any

import jax
import jax.numpy as jnp
import optax

from ..hparams import ScalarOrSchedule, reject_negative, resolve_hparam, validate_overrides
from ..objective import Objective
from .base import BaseOptimizer, Overrides, Proposal, Step


class OptaxOptimizer(BaseOptimizer):
    """Adapt an Optax gradient transformation.

    For overrides on prebuilt transforms use top-level inject_hyperparams
    and explicitly register the allowed numeric arguments. Optax-owned
    schedules are never overwritten. Use from_factory to key schedules on the
    OptTx global step. The factory takes dynamic keyword arguments only.
    """

    _fuse_scan = True

    def __init__(
        self,
        objective: Objective,
        optax_optimizer: optax.GradientTransformation,
        allowed_hparams: Iterable[str] = (),
    ):
        self.objective = objective
        self.optax_optimizer = optax_optimizer
        if isinstance(allowed_hparams, (str, bytes)):
            raise TypeError("allowed_hparams must be an iterable of names")
        self.DYNAMIC_HPARAMS = frozenset(allowed_hparams)
        if any(not isinstance(k, str) or not k for k in self.DYNAMIC_HPARAMS):
            raise TypeError("Expected nonempty hyperparameter names")
        self._specs: dict[str, ScalarOrSchedule] = {}

    @classmethod
    def from_factory(
        cls,
        objective: Objective,
        factory: Callable[..., optax.GradientTransformation],
        *,
        hparams: Mapping[str, ScalarOrSchedule],
    ) -> OptaxOptimizer:
        """Build a top-level injected transform with OptTx-managed schedules."""
        initial = {
            k: resolve_hparam(k, reject_negative(k, spec), jnp.asarray(0))
            for k, spec in hparams.items()
        }
        tx = optax.inject_hyperparams(factory)(**initial)
        opt = cls(objective, tx, hparams)
        opt._specs = dict(hparams)
        return opt

    def _init(self, params: Any) -> Any:
        state = self.optax_optimizer.init(params)
        if self.DYNAMIC_HPARAMS and not hasattr(state, "hyperparams"):
            raise ValueError(
                "Dynamic overrides require a top-level optax.inject_hyperparams transform"
            )
        injected = getattr(state, "hyperparams", {})
        missing = self.DYNAMIC_HPARAMS.difference(injected)
        if missing:
            raise ValueError(
                f"Requested keys are absent from the injected transform: {sorted(missing)}"
            )
        for key in self.DYNAMIC_HPARAMS:
            resolve_hparam(key, injected[key], 0)
        return state

    def _resolve(self, step: jax.Array, overrides: Overrides, opt_state: Any) -> dict[str, Any]:
        if overrides and not hasattr(opt_state, "hyperparams"):
            raise ValueError(
                "Use optax.inject_hyperparams or OptaxOptimizer.from_factory for overrides"
            )
        injected = getattr(opt_state, "hyperparams", {})
        scheduled = getattr(opt_state, "hyperparams_states", {})
        if overrides and set(scheduled).intersection(overrides):
            raise ValueError(
                "A native Optax schedule owns this key. Use from_factory for overrides"
            )
        validate_overrides(self.DYNAMIC_HPARAMS.intersection(injected), overrides)
        return {
            k: resolve_hparam(k, self._specs.get(k, injected[k]), step, overrides)
            for k in sorted(self.DYNAMIC_HPARAMS.intersection(injected).difference(scheduled))
        }

    def _propose(self, step: Step, opt_state: Any) -> Proposal:
        source = opt_state
        if step.hp:
            # Each invocation starts from the transform's original numeric
            # configuration. Restore only replaced values, preserving clocks.
            injected = source.hyperparams
            values = {
                k: jnp.asarray(v, dtype=jnp.result_type(injected[k], jnp.float32))
                for k, v in step.hp.items()
            }
            source = source._replace(hyperparams={**injected, **values})
        updates, new = self.optax_optimizer.update(step.grads, source, step.params)
        structure: Any = jax.tree.structure(updates)
        if structure != jax.tree.structure(step.params):
            raise ValueError("Optax update tree does not match parameters")
        for delta, p in zip(jax.tree.leaves(updates), jax.tree.leaves(step.params), strict=True):
            if (
                not hasattr(delta, "shape")
                or delta.shape != p.shape
                or not jnp.issubdtype(delta.dtype, jnp.floating)
            ):
                raise ValueError(
                    "Optax updates require floating arrays matching each parameter shape"
                )
        metrics = {f"hparams/{k}": v for k, v in getattr(new, "hyperparams", {}).items()}
        if step.hp:
            new = new._replace(
                hyperparams={**new.hyperparams, **{k: opt_state.hyperparams[k] for k in step.hp}}
            )
        return Proposal(optax.apply_updates(step.params, updates), new, metrics, True)
