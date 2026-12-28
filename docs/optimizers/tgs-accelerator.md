# TGS accelerator

The TGS accelerator retains orthogonalized differences between calls. The wrapped manager keeps its own moments. Configure `base/learning_rate` for the base step and `learning_rate` for the correction.

`mem_size` limits retained pairs and `safeguard` controls restarts as described for [TGS](./tgs.md). For a fresh subspace at every step use the TGS optimizer.

```python
import jax
import jax.numpy as jnp
import opttx as tx

obj = tx.Objective([tx.TermSpec("fit", "target", lambda y, t: 0.5 * jnp.sum((y - t) ** 2))])
opt = tx.TGSAccelerator(tx.SGD(obj, 0.1), learning_rate=0.05, mem_size=3, ensure_descent=True)
s = tx.TrainState.create(apply_fn=lambda v, _: v["params"], params=jnp.zeros(2), optimizer=opt)
batch = {"target": jnp.array([-1.0, 2.0])}
step = jax.jit(opt.step)
one, m = step(s, batch)
two, n = step(one, batch)
assert m["accepted"] and m["accelerator/history_size"] == 0
assert n["accepted"] and n["accelerator/history_size"] == 1
assert not n["accelerator/fallback"]
assert jnp.allclose(two.params, batch["target"], atol=1e-5)
```

With `ensure_descent=True`, a failed correction triggers a base trial. A fallback clears the acceleration history. If both trials fail, the original state is retained.

[Constructor and defaults](../reference/index.md#txtgsaccelerator)
