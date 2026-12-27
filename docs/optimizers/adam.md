# Adam

Adam keeps moving averages of the gradient and its square. `beta1` and `beta2` set their decay rates. The denominator is `sqrt(v_hat) + eps`.

Bias correction uses the number of local updates. A schedule uses the global step, which survives an optimizer switch.

```python
import jax
import jax.numpy as jnp
import opttx as tx

obj = tx.Objective([tx.TermSpec("fit", "x", lambda y, _: jnp.mean(y**2))])
opt = tx.Adam(obj, learning_rate=0.01)
s = tx.TrainState.create(
    apply_fn=lambda v, x: x @ v["params"], params=jnp.ones((2, 2)), optimizer=opt
)
batch = {"x": jnp.eye(2)}
after, m = jax.jit(lambda start: opt.scan(start, batch, length=8))(s)
assert m["accepted"].all()
assert m["loss"][-1] < m["loss"][0] and int(after.step) == 8
```

Here `scan` repeats one batch eight times. Each loss is measured before its update. Use [`evaluate_after`](../guide/steps.md) to check the final parameters.

[Constructor and defaults](../reference/index.md#txadam)
