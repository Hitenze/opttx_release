# Step semantics

Every built-in manager accepts `init(state, *, example_batch=None, validate=False)` and `step(state, batch, hparams=None, loss_weights=None)`. The batch is a mapping. The returned pair contains an immutable training state and a dictionary of scalar JAX arrays. Use the [API index](../reference/index.md) for constructors.

## Which loss am I seeing?

| Expression | Parameters | Weights, statistics and random draws |
| --- | --- | --- |
| `metrics["loss"]` | Before the update | Input step |
| `objective.evaluate_after(before, after, batch)` | After the update | Input step |
| `objective.evaluate_state(after, batch)` | After the update | Next step |

When a call uses `loss_weights=...`, pass the same overrides to `evaluate_after` for a paired comparison. Log `loss/name` and `weight/name` per term. Managers with a dynamic learning rate report `hparams/learning_rate`. For L-BFGS, inspect `linesearch/step_size`.

## Which state should the next step use?

**Use the returned state even when `metrics["accepted"]` is false.** An inactive step advances the schedule. Discarding that state can leave a zero-weight warmup stuck at step zero. On the host, read `tx.StepStatus(int(metrics["status"]))`. Under JIT, compare the status directly with the enum.

| Code | Name | Effect |
| --- | --- | --- |
| 0 | `OK` | Commit the candidate, its statistics and optimizer history. Advance the global step. |
| 1 | `INACTIVE` | All loss weights are zero. Only the global step advances. |
| 2 | `INVALID_INPUT` | Invalid dynamic control, negative step or exhausted global counter. Preserve all state. |
| 3 | `NONFINITE` | Nonfinite objective, candidate weights, optimizer state or updated statistics. Preserve all state. |
| 4 | `REJECTED` | A solver, line search or descent guard rejected the proposal. Preserve all state. |

Structural errors and invalid concrete scalar arguments raise Python exceptions. For traced values use the status. An accepted update can increase the loss. Use `evaluate_after` to measure the change.

```python
import jax
import jax.numpy as jnp
import opttx as tx

obj = tx.Objective([tx.TermSpec("mse", "x", lambda y, _: jnp.mean(y**2))])
opt = tx.SGD(obj, 0.1)
s = tx.TrainState.create(
    apply_fn=lambda v, x: v["params"] * x, params=jnp.array(1.0), optimizer=opt
)
batch = {"x": jnp.ones(3)}
step = jax.jit(opt.step)
same, m = step(s, batch, {"learning_rate": jnp.float32(-1)})
assert m["status"] == tx.StepStatus.INVALID_INPUT and int(same.step) == 0
good, m = step(same, batch, {"learning_rate": jnp.float32(0.1)})
assert m["accepted"] and obj.evaluate_after(same, good, batch)["loss"] < m["loss"]
idle, m = step(good, batch, loss_weights={"mse": jnp.float32(0)})
assert not m["accepted"] and m["status"] == tx.StepStatus.INACTIVE
assert idle.step == good.step + 1 and idle.params == good.params
```

## Run a block

`manager.scan(state, batches)` consumes a leading step axis on each input. To repeat a fixed batch, pass a positive static `length`. Both forms return the final state and metrics stacked along the step axis. Scalar overrides apply to the block. Schedules are evaluated at each global step.

```python
import jax
import jax.numpy as jnp
import opttx as tx

obj = tx.Objective([tx.TermSpec("loss", "x", lambda y, _: jnp.mean(y**2))])
opt = tx.Adam(obj, 0.01)
s = tx.TrainState.create(apply_fn=lambda v, x: x * v["params"], params=jnp.ones(2), optimizer=opt)
s, m = jax.jit(opt.scan)(s, {"x": jnp.ones((4, 2))})
assert m["loss"].shape == (4,) and bool(m["accepted"].all())
s, m = jax.jit(lambda s: opt.scan(s, {"x": jnp.ones(2)}, length=3))(s)
assert int(s.step) == 7
```

SGD, Adam, AdamW and the Optax adapter may evaluate a block speculatively. If any step is inactive or rejected, the implementation repeats the block from its starting point with per-step rollback. Keep functions pure and safe to evaluate on tentative inputs. For host callbacks, external side effects, per-step override arrays or a custom stopping condition, write an explicit loop around `step`. Returning every metric costs memory proportional to the number of steps.
