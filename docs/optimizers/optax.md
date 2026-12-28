# Optax adapter

Wrap a fixed transformation directly, for example `tx.OptaxOptimizer(obj, optax.chain(optax.clip_by_global_norm(1.0), optax.adam(0.01)))`. The update tree and leaf shapes must match the parameters.

For a schedule driven by the OptTx global step, use `from_factory`. This example changes the learning rate for one call and then resumes the schedule.

```python
import jax
import jax.numpy as jnp
import optax
import opttx as tx

obj = tx.Objective([tx.TermSpec("fit", "x", lambda y, _: jnp.mean(y**2))])
opt = tx.OptaxOptimizer.from_factory(
    obj, optax.sgd, hparams={"learning_rate": lambda t: 0.1 / (1 + t)}
)
s = tx.TrainState.create(
    apply_fn=lambda v, x: x @ v["params"], params=jnp.ones((2, 2)), optimizer=opt
)
batch = {"x": jnp.eye(2)}
step = jax.jit(opt.step)
one, m = step(s, batch, {"learning_rate": jnp.float32(0.003)})
two, n = step(one, batch)
assert m["accepted"] and n["accepted"]
assert jnp.allclose(one.params, 0.9985)
assert jnp.allclose(two.params, one.params * 0.975)
assert jnp.isclose(n["hparams/learning_rate"], 0.05)
```

A prebuilt `inject_hyperparams` transform accepts overrides only for registered top-level numeric keys in `allowed_hparams`. Optax-owned schedules retain their own clocks. If a registered one becomes negative or nonfinite, the step returns `INVALID_INPUT`. A transform requiring extra trial arguments needs a dedicated manager.

[Constructor and defaults](../reference/index.md#txoptaxoptimizer)
