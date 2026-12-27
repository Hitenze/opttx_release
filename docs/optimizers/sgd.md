# SGD

Without momentum, SGD uses the gradient directly and stores no velocity buffer. With momentum `m`, the new velocity is `m * old_velocity + gradient`.

Nesterov uses `gradient + m * new_velocity`. On the first step with `m = 0.9`, the direction is 1.9 times the gradient.

```python
import jax
import jax.numpy as jnp
import opttx as tx

obj = tx.Objective([tx.TermSpec("fit", "x", lambda y, _: jnp.mean(y**2))])
opt = tx.SGD(obj, learning_rate=0.1, momentum=0.9, nesterov=True)
s = tx.TrainState.create(
    apply_fn=lambda v, x: x @ v["params"], params=jnp.ones((2, 2)), optimizer=opt
)
batch = {"x": jnp.eye(2)}
step = jax.jit(opt.step)
after, m = step(s, batch)
assert m["accepted"]
# For this batch the gradient at every entry is 0.5.
assert jnp.allclose(after.params, 1 - 0.1 * 1.9 * 0.5)
```

For gradient clipping, compose `optax.clip_by_global_norm` and `optax.sgd` through the [Optax adapter](./optax.md).

[Constructor and defaults](../reference/index.md#txsgd)
