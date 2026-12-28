# Anderson acceleration

Mix recent proposals from a base optimizer by solving a small least-squares problem. `mem_size` limits the history, `regularization` stabilizes the solve relative to the squared size of the stored differences and `beta` damps the mixing. The solver screens out singular directions at the rounding scale of the rows that contribute to them.

The example overrides the wrapped optimizer’s `base/learning_rate` for one step. The first step stores a base proposal. On later steps the current accelerator rate scales the entire gradient history before the fit. A change in loss weights clears the history.

```python
import jax
import jax.numpy as jnp
import opttx as tx

obj = tx.Objective([tx.TermSpec("fit", "x", lambda y, _: 0.5 * y**2)])
opt = tx.AAAccelerator(tx.SGD(obj, 0.1), mem_size=3, ensure_descent=True)
s = tx.TrainState.create(apply_fn=lambda v, _: v["params"], params=jnp.float32(1), optimizer=opt)
batch = {"x": jnp.float32(0)}
step = jax.jit(opt.step)
one, m = step(s, batch, {"base/learning_rate": jnp.float32(0.05)})
assert m["accepted"] and m["accelerator/history_size"] == 0
assert jnp.isclose(one.params, 0.95)
two, n = step(one, batch, {"learning_rate": jnp.float32(1.12)})
assert n["accepted"] and n["accelerator/history_size"] == 1
assert not n["accelerator/fallback"] and jnp.abs(two.params) < 1e-5
```

With `ensure_descent=True`, check `accelerator/fallback` to see when the base proposal was tried. If both proposals fail, the state is unchanged.

[Constructor and defaults](../reference/index.md#txaaaccelerator)
