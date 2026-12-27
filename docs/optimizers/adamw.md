# AdamW

AdamW subtracts `learning_rate * weight_decay * params` from each leaf independently of the gradient moments.

The two calls below start from the same state. Setting the decay to zero for one call isolates its contribution to the update.

```python
import jax
import jax.numpy as jnp
import opttx as tx

obj = tx.Objective([tx.TermSpec("fit", "x", lambda y, _: jnp.mean(y**2))])
opt = tx.AdamW(obj, learning_rate=0.01, weight_decay=0.1)
s = tx.TrainState.create(
    apply_fn=lambda v, x: x @ v["params"], params=jnp.ones((2, 2)), optimizer=opt
)
batch = {"x": jnp.eye(2)}
step = jax.jit(opt.step)
normal, m = step(s, batch)
no_decay, _ = step(s, batch, {"weight_decay": jnp.float32(0)})
assert m["accepted"] and jnp.allclose(no_decay.params - normal.params, 0.001)
```

A smaller learning rate also reduces the shrinkage per step. For bias or normalization exclusions, pass a mask to a transformation through the [Optax adapter](./optax.md).

[Constructor and defaults](../reference/index.md#txadamw)
