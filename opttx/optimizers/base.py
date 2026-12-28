"""Public optimizer protocol and the shared outer training transaction."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Mapping
from dataclasses import dataclass
from enum import IntEnum
from numbers import Real
from typing import Any, NamedTuple, Protocol, runtime_checkable

import jax
import jax.numpy as jnp

from ..curvature import Curvature, Matvec, _damped, linearize_curvature
from ..hparams import reject_negative, resolve_hparam, static_bool, validate_overrides
from ..metrics import ensure_metrics_static_and_scalar
from ..objective import BoundObjective, Metrics, Objective
from ..solvers._subspace import subspace_layout
from ..state import TrainState, _cast_like

Overrides = Mapping[str, Any] | None


class StepStatus(IntEnum):
    """JIT-safe values in metrics['status']. Failed steps preserve all state."""

    OK = 0
    INACTIVE = 1
    INVALID_INPUT = 2
    NONFINITE = 3
    REJECTED = 4


@runtime_checkable
class Optimizer(Protocol):
    """Structural contract implemented by every built-in optimizer."""

    objective: Objective
    DYNAMIC_HPARAMS: frozenset[str]

    def init(
        self, state: TrainState, *, example_batch: Overrides = None, validate: bool = False
    ) -> TrainState: ...

    def step(
        self,
        state: TrainState,
        batch: Mapping[str, Any],
        hparams: Overrides = None,
        loss_weights: Overrides = None,
    ) -> tuple[TrainState, Metrics]: ...


@dataclass(frozen=True)
class Step:
    """Data that must be identical for every trial within an outer step."""

    problem: BoundObjective
    params: Any
    grads: Any
    value: jax.Array
    hp: dict[str, Any]
    reset: Any

    def damped_curvature(self, kind: Curvature) -> Matvec:
        operator = linearize_curvature(kind, self.problem, self.params)
        return _damped(operator, self.hp["damping"])


class Proposal(NamedTuple):
    params: Any
    opt_state: Any
    diagnostics: dict[str, Any]
    valid: Any = True
    inputs_valid: Any = True


def finite_tree(tree: Any) -> jax.Array:
    # Merge predicates for leaves of equal size, including differently
    # shaped weights and biases. A flat reduction uses one axis and never
    # broadcasts or concatenates parameter buffers.
    masks: dict[int, jax.Array] = {}
    for leaf in jax.tree.leaves(tree):
        x = jnp.asarray(leaf)
        if jnp.issubdtype(x.dtype, jnp.inexact):
            mask = jnp.isfinite(x).ravel()
            masks[x.size] = mask if x.size not in masks else masks[x.size] & mask
    finite = jnp.asarray(True)
    for mask in masks.values():
        finite = finite & jnp.all(mask)
    return finite


def _check_input(name: str, value: Any) -> Any:
    if isinstance(value, Real):
        reject_negative(name, value)
        return True
    return jnp.isfinite(value) & (value >= 0)


class BaseOptimizer(ABC):
    """Shared validation, mixed precision, step clock and atomic state updates."""

    objective: Objective
    DYNAMIC_HPARAMS: frozenset[str] = frozenset()
    SUPPORTED_DTYPES = (jnp.float16, jnp.bfloat16, jnp.float32, jnp.float64)
    tracks_weights = False
    _fuse_scan = False
    history_parameters: tuple[str, ...] = ()

    @abstractmethod
    def _init(self, params: Any) -> Any: ...

    @abstractmethod
    def _propose(self, step: Step, opt_state: Any) -> Proposal: ...

    def _resolve(self, step: jax.Array, overrides: Overrides, opt_state: Any) -> dict[str, Any]:
        validate_overrides(self.DYNAMIC_HPARAMS, overrides)
        return {
            name: resolve_hparam(name, getattr(self, name), step, overrides)
            for name in sorted(self.DYNAMIC_HPARAMS)
        }

    def _reset(self, params: Any, old: Any) -> Any:
        return self._init(params)

    def _check_objective(self) -> None:
        if getattr(self, "curvature_type", None) == "efisher" and any(
            t.reduction != "mean" for t in self.objective.terms
        ):
            raise ValueError("Empirical Fisher requires reduction='mean' per-sample losses")

    def init(
        self, state: TrainState, *, example_batch: Overrides = None, validate: bool = False
    ) -> TrainState:
        """Start a phase. Validation evaluates the model and checks term shapes."""
        if not isinstance(self.objective, Objective):
            raise TypeError("An Objective is required")
        params = state.working_params()
        leaves = jax.tree.leaves(state.params)
        if not leaves or any(jnp.asarray(p).dtype not in self.SUPPORTED_DTYPES for p in leaves):
            raise TypeError("Use a nonempty tree of FP16, BF16, FP32 or FP64 parameters")
        self._check_objective()
        if validate:
            if example_batch is None:
                raise ValueError("validate=True requires example_batch")
            self.objective.evaluate_state(state, example_batch)
        n = len(self.objective.terms) + len(self.history_parameters)
        signature = jnp.full(n, -1.0, dtype=jnp.result_type(float)) if self.tracks_weights else None
        return state.replace(
            opt_state=self._init(params),
            optimizer_name=type(self).__name__,
            history_signature=signature,
        )

    def step(
        self,
        state: TrainState,
        batch: Mapping[str, Any],
        hparams: Overrides = None,
        loss_weights: Overrides = None,
    ) -> tuple[TrainState, Metrics]:
        """Take an atomic outer step. Loss always refers to the input parameters."""
        return self._step(state, batch, hparams, loss_weights, defer_commit=False)

    def scan(
        self,
        state: TrainState,
        batch: Mapping[str, Any],
        *,
        length: int | None = None,
        hparams: Overrides = None,
        loss_weights: Overrides = None,
    ) -> tuple[TrainState, Metrics]:
        """Scan stacked batches, or repeat one batch with a static length.

        Results match a scan of step including on rejected or inactive updates.
        Use pure JAX objectives. The simple first-order paths can speculatively
        evaluate a block and replay it if any step does not commit. Override
        scalars apply to the entire block. Schedules still resolve at each step.
        """
        if length is not None and (type(length) is not int or length < 1):
            raise ValueError("length must be a positive static integer")
        xs = batch if length is None else None

        def checked() -> tuple[TrainState, Metrics]:
            def advance(s, b):
                return self.step(s, batch if length is not None else b, hparams, loss_weights)

            return jax.lax.scan(advance, state, xs, length=length)

        if not self._fuse_scan:
            return checked()

        def trial(carry, b):
            s, accepted = carry
            current = batch if length is not None else b
            nxt, m = self._step(s, current, hparams, loss_weights, defer_commit=True)
            return (nxt, accepted & m["accepted"]), m

        (end, ok), metrics = jax.lax.scan(trial, (state, jnp.asarray(True)), xs, length=length)
        return jax.lax.cond(ok, lambda: (end, metrics), checked)

    def _step(
        self,
        state: TrainState,
        batch: Mapping[str, Any],
        hparams: Overrides,
        loss_weights: Overrides,
        *,
        defer_commit: bool,
    ) -> tuple[TrainState, Metrics]:
        if state.optimizer_name != type(self).__name__:
            raise ValueError("Initialize this optimizer with init or state.switch_optimizer first")
        hp = self._resolve(state.step, hparams, state.opt_state)
        problem = self.objective._bind_state(state, batch, loss_weights)
        valid: Any = (state.step >= 0) & (state.step < jnp.iinfo(state.step.dtype).max)
        active: Any = False
        for name, v in hp.items():
            valid = valid & _check_input(name, v)
        for term in problem.terms:
            valid = valid & _check_input(term.spec.name, term.weight)
            active = active | (term.weight != 0)
        params = state.working_params()
        signature = state.history_signature
        old = state.opt_state
        reset: Any = False
        if signature is not None:
            current = jnp.asarray(
                [t.weight for t in problem.terms] + [hp[name] for name in self.history_parameters],
                dtype=signature.dtype,
            )
            reset = (signature[0] >= 0) & jnp.any(signature != current)
            old = jax.lax.cond(reset, lambda s: self._reset(params, s), lambda s: s, old)
            signature = current
        (value, (metrics, stats)), grads = jax.value_and_grad(problem.evaluate, has_aux=True)(
            params
        )
        proposal = self._propose(Step(problem, params, grads, value, hp, reset), old)
        valid = valid & proposal.inputs_valid
        internal = _cast_like(proposal.opt_state, state.opt_state)
        candidate = state._updated(
            proposal.params, opt_state=internal, batch_stats=stats, history_signature=signature
        )
        # A finite parameter is not sufficient. A squared gradient may
        # overflow an Adam variance while the resulting update is zero.
        finite = jnp.isfinite(value) & finite_tree((candidate.params, internal))
        if problem.update_stats:
            finite = finite & finite_tree(stats)
        eligible = jnp.asarray(valid) & active
        accepted = eligible & finite & proposal.valid
        status = jnp.select(
            [
                jnp.logical_not(valid),
                jnp.logical_not(active),
                ~finite,
                jnp.logical_not(proposal.valid),
            ],
            [
                StepStatus.INVALID_INPUT,
                StepStatus.INACTIVE,
                StepStatus.NONFINITE,
                StepStatus.REJECTED,
            ],
            default=StepStatus.OK,
        ).astype(jnp.int32)
        # Inactive steps advance the global schedule only. Invalid attempts can
        # be retried without losing the corresponding draw or solver history.
        result = candidate
        if not defer_commit:
            retained = state.replace(
                step=state.step + ((status == StepStatus.INACTIVE).astype(state.step.dtype))
            )
            result = jax.tree.map(
                lambda x, y: x if x is y else jax.lax.select(accepted, x, y), candidate, retained
            )
        extra = {f"hparams/{k}": jnp.asarray(v) for k, v in hp.items()}
        extra.update({k: jnp.asarray(v) for k, v in proposal.diagnostics.items()})
        if metrics.keys() & extra.keys():
            raise ValueError("Auxiliary metrics collide with optimizer diagnostics")
        ensure_metrics_static_and_scalar(extra)
        metrics.update(extra)
        metrics.update(accepted=accepted, status=status)
        return result, metrics


def guard_descent(step: Step, trial: Proposal, fallback: Proposal, key: str) -> Proposal:
    """Prefer a finite descent step. Keep the input state if both attempts fail."""
    value = step.problem.loss(trial.params)
    keep = jnp.isfinite(value) & (value <= step.value) & finite_tree(trial.opt_state)

    def use_fallback(_):
        loss = step.problem.loss(fallback.params)
        return fallback.params, fallback.opt_state, jnp.isfinite(loss) & (loss <= step.value)

    params, state, ok = jax.lax.cond(
        keep,
        lambda _: (trial.params, trial.opt_state, jnp.asarray(True)),
        use_fallback,
        operand=None,
    )
    diagnostics = {**trial.diagnostics, key: ~keep}
    return Proposal(
        params,
        state,
        diagnostics,
        ok & trial.valid & fallback.valid,
        trial.inputs_valid & fallback.inputs_valid,
    )


class Accelerator(BaseOptimizer):
    """Apply an OptTx base proposal and an outer correction in one transaction."""

    tracks_weights = True
    base: BaseOptimizer
    mem_size: int
    _history_key: str
    learning_rate: Any

    def _configure(self, base: BaseOptimizer, learning_rate: Any, ensure_descent: bool) -> None:
        self.ensure_descent = static_bool("ensure_descent", ensure_descent)
        self.base = base
        self.objective = base.objective
        self.learning_rate = reject_negative("learning_rate", learning_rate)
        self.DYNAMIC_HPARAMS = frozenset(
            ["learning_rate", *(f"base/{k}" for k in base.DYNAMIC_HPARAMS)]
        )
        self.history_parameters = tuple(f"base/{key}" for key in base.history_parameters)

    def _check_objective(self) -> None:
        self.base._check_objective()

    def _empty_history(self, params: Any) -> dict[str, Any]:
        vector, _, _ = subspace_layout(params)
        shape = (self.mem_size, vector.size)
        return {
            "DX_flat": jnp.zeros(shape, vector.dtype),
            "DF_flat": jnp.zeros(shape, vector.dtype),
            "valid_mask": jnp.zeros(self.mem_size, bool),
            "m": jnp.int32(0),
            "x_old_vec": jnp.zeros_like(vector),
            "f_old_vec": jnp.zeros_like(vector),
            "initialized": jnp.asarray(False),
        }

    def _init(self, params: Any) -> Any:
        return {"base": self.base._init(params), self._history_key: self._empty_history(params)}

    def _reset(self, params: Any, old: Any) -> Any:
        base = old["base"]
        if self.base.tracks_weights:
            base = self.base._reset(params, base)
        return {"base": base, self._history_key: self._empty_history(params)}

    def _resolve(self, step: jax.Array, overrides: Overrides, opt_state: Any) -> dict[str, Any]:
        validate_overrides(self.DYNAMIC_HPARAMS, overrides)
        own = resolve_hparam("learning_rate", self.learning_rate, step, overrides)
        passed = {k[5:]: v for k, v in (overrides or {}).items() if k.startswith("base/")}
        hp = self.base._resolve(step, passed, opt_state["base"])
        return {"learning_rate": own, **{f"base/{k}": v for k, v in hp.items()}}

    def _base_proposal(self, step: Step, old: Any) -> Proposal:
        hp = {k[5:]: v for k, v in step.hp.items() if k.startswith("base/")}
        substep = Step(step.problem, step.params, step.grads, step.value, hp, step.reset)
        proposal = self.base._propose(substep, old["base"])
        return proposal._replace(params=_cast_like(proposal.params, step.params))

    @abstractmethod
    def _mix(self, x, residual, learning_rate, history): ...

    def _propose(self, step: Step, opt_state: Any) -> Proposal:
        base = self._base_proposal(step, opt_state)
        x, pack, unpack = subspace_layout(base.params)
        lr = jnp.asarray(step.hp["learning_rate"], dtype=x.dtype)
        grad = jax.grad(step.problem.loss)(base.params)
        residual = -pack(grad)
        history = opt_state[self._history_key]

        # Differences compare successive base proposals, before any mixing.
        params, updated = jax.lax.cond(
            history["initialized"],
            lambda _: self._mix(x, residual, lr, history),
            lambda _: (x, history),
            None,
        )
        updated = dict(updated, x_old_vec=x, f_old_vec=residual, initialized=jnp.asarray(True))
        state = {"base": base.opt_state, self._history_key: updated}
        diagnostics = {f"base/{k}": v for k, v in base.diagnostics.items()}
        diagnostics.update(
            {"accelerator/history_size": updated["m"], "accelerator/reset": step.reset}
        )
        trial = Proposal(unpack(params), state, diagnostics, base.valid, base.inputs_valid)
        return self._corrected(step, base, trial)

    def _corrected(self, step: Step, base: Proposal, trial: Proposal) -> Proposal:
        if not self.ensure_descent:
            return trial
        history = {"base": base.opt_state, self._history_key: self._empty_history(step.params)}
        fallback = base._replace(opt_state=history)
        result = guard_descent(step, trial, fallback, "accelerator/fallback")
        used = result.diagnostics["accelerator/fallback"]
        result.diagnostics.update(
            {
                "accelerator/reset": step.reset | used,
                "accelerator/history_size": jnp.where(
                    used, 0, trial.diagnostics["accelerator/history_size"]
                ),
            }
        )
        return result
