# L-BFGS

L-BFGS uses `memory_size` recent parameter and gradient differences to choose a direction. A zoom line search evaluates trial points on the current batch. It tries the full quasi-Newton step first.

The zoom search runs with either the default `learning_rate=None` or a numeric direction scale set at construction. Runtime overrides are disabled.

```python
import jax
import jax.numpy as jnp
import opttx as tx

obj = tx.Objective([tx.TermSpec("fit", "x", lambda y, _: jnp.mean(y**2))])
opt = tx.LBFGSOptimizer(obj, memory_size=5, max_linesearch_steps=20)
s = tx.TrainState.create(
    apply_fn=lambda v, x: x @ v["params"], params=jnp.ones((2, 2)), optimizer=opt
)
batch = {"x": jnp.eye(2)}
step = jax.jit(opt.step)
after, m = step(s, batch)
assert m["accepted"] and m["linesearch/success"]
assert m["linesearch/iterations"] > 0
assert obj.evaluate_after(s, after, batch)["loss"] < m["loss"]
```

Check `linesearch/success` and `linesearch/iterations` when a trial is rejected. Keep the batch and preprocessing stable across steps. Changing a loss weight clears the pairs and sets `linesearch/history_reset`.

[Constructor and defaults](../reference/index.md#txlbfgsoptimizer)
