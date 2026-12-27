# Schedules and overrides

The global counter starts at zero. A runtime override takes priority for one call. Otherwise a callable receives `state.step`, or a constant is used as supplied. Loss weights and optimizer controls use separate mappings. Both accept finite nonnegative real scalar values.

```python
import jax
import jax.numpy as jnp
import opttx as tx

obj = tx.Objective([tx.TermSpec("fit", "x", lambda y, _: y.sum())])
opt = tx.SGD(obj, learning_rate=tx.warmup_schedule(0.2, 2))
state = tx.TrainState.create(
    apply_fn=lambda v, x: v["params"] * x, params=jnp.ones(2), optimizer=opt
)
batch = {"x": jnp.ones(2)}
step = jax.jit(opt.step)
first, m = step(state, batch, {"learning_rate": jnp.float32(0.003)})
second, n = step(first, batch)
assert jnp.allclose(first.params, 0.997)
assert jnp.allclose(second.params, 0.897)
assert jnp.isclose(n["hparams/learning_rate"], 0.1)
```

The second update uses the schedule at step one. A zero learning rate may still update moments, statistics and counters. Use an all-zero loss weight mapping for a schedule-only step.

## Runtime controls

| Managers | Keys in `hparams` |
| --- | --- |
| SGD, Adam, TGS | `learning_rate` |
| AdamW, MUON, SOAP, Shampoo | `learning_rate`, `weight_decay` |
| CG and CR | `learning_rate`, `damping`, `rtol`, `atol` |
| Both NL-TGCR managers | `learning_rate`, `damping` |
| L-BFGS | None. The line search controls the step. |
| Optax adapter | Registered, injected numeric keys. [Ownership rules](../optimizers/optax.md) apply. |
| AA and TGS accelerators | `learning_rate` for the correction and `base/<key>` for the wrapped manager |

Inspect `manager.DYNAMIC_HPARAMS` for the manager you are using. Iteration budgets, history sizes, moment coefficients in the built-in optimizers and curvature choices are structural. Changing them requires a new manager and fresh optimizer state.

## Avoid tracing surprises

Repeated calls with identical tree structure, shapes, scalar dtypes and weak types can reuse a compiled trace. Switching from `None` to a dictionary or changing its keys can trace a different program. Reuse the same jitted callable. Keep scalar arrays strongly typed. For a per-phase schedule use `lambda t: schedule(t - phase_start)` with a captured phase boundary.

`constant_schedule(value)` returns a constant scalar. `warmup_schedule(base_value, warmup_steps)` ramps linearly from zero to the target at a positive integer horizon and holds it. Optax schedule functions can also be passed to a native manager. [Check status](./steps.md) after updates with traced values.
