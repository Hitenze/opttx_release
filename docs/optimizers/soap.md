# SOAP

SOAP runs Adam in a basis estimated from gradient statistics. A matrix with at least one eligible axis uses the first step to initialize its basis. Biases and matrices with no eligible axes update immediately.

Each leaf has its own bias-correction count. `precond_frequency` sets the refresh interval, `power_iter_steps` sets the work per refresh and `precond_beta` controls the moving average.

```python
import jax
import jax.numpy as jnp
import opttx as tx

obj = tx.Objective([tx.TermSpec("fit", "x", lambda y, _: jnp.mean(y**2))])
opt = tx.SOAP(obj, learning_rate=0.001, precond_frequency=5)
params = {"kernel": jnp.eye(2), "bias": jnp.ones(2)}
s = tx.TrainState.create(
    apply_fn=lambda v, x: x @ v["params"]["kernel"] + v["params"]["bias"],
    params=params,
    optimizer=opt,
)
batch = {"x": jnp.eye(2)}
step = jax.jit(opt.step)
one, m = step(s, batch)
two, n = step(one, batch)
assert m["accepted"] and n["accepted"] and m["preconditioner/refreshed"]
assert jnp.array_equal(one.params["kernel"], params["kernel"])
assert jnp.linalg.norm(one.params["bias"] - params["bias"]) > 0
assert jnp.linalg.norm(two.params["kernel"] - params["kernel"]) > 0
```

`max_precond_dim` limits each axis separately. Weight decay defaults to zero. With `wd_on_2d_only=True`, nonzero decay applies to rank-two leaves, including matrices that exceed both limits.

[Constructor and defaults](../reference/index.md#txsoap)
