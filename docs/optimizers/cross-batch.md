# Cross-batch NL-TGCR

Cross-batch NL-TGCR retains up to `mem_size` direction pairs between calls. Use `iters_per_batch` to control the work before moving to the next batch.

A batch may repeat after the basis has already captured its residual. In that case the retained pairs stay in place. When the residual of a new batch is orthogonal to all retained images, the first iteration computes one extra curvature product and adds its own pair. Set `mem_size` to cover the directions of all batches in a cycle.

Changes in learning rate, damping or loss weights invalidate the pairs. The second call below changes damping and checks the reset flag.

```python
import jax
import jax.numpy as jnp
import opttx as tx

obj = tx.Objective([tx.TermSpec("fit", "x", lambda y, _: jnp.mean(y**2))])
opt = tx.CrossBatchNLTGCROptimizer(obj, iters_per_batch=1, mem_size=2, learning_rate=0.1)
s = tx.TrainState.create(
    apply_fn=lambda v, x: x @ v["params"], params=jnp.ones((2, 2)), optimizer=opt
)
batch = {"x": jnp.eye(2)}
step = jax.jit(opt.step)
one, m = step(s, batch)
two, n = step(one, batch, {"damping": jnp.float32(0.1)})
assert m["accepted"] and n["accepted"]
assert n["solver/history_reset"] and int(two.step) == 2
```

Monitor `solver/history_size`. If a schedule clears the history every step, the [within-batch method](./nltgcr.md) can build a subspace over several inner iterations instead.

[Constructor and defaults](../reference/index.md#txcrossbatchnltgcroptimizer)
