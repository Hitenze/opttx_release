# NL-TGCR

The [nonlinear truncated generalized conjugate residual method](https://doi.org/10.1137/23M1576360) builds a fresh subspace on each batch. It recomputes gradients at inner iterates and orthogonalizes curvature images. The default curvature is GGN.

`nltgcr_iters` limits inner work, `mem_size` caps the retained directions and `safeguard` controls restarts.

```python
import jax
import jax.numpy as jnp
import opttx as tx

obj = tx.Objective([tx.TermSpec("fit", "x", lambda y, _: jnp.mean(y**2))])
opt = tx.NLTGCROptimizer(obj, learning_rate=0.1, nltgcr_iters=2, mem_size=2)
s = tx.TrainState.create(
    apply_fn=lambda v, x: x @ v["params"], params=jnp.ones((2, 2)), optimizer=opt
)
batch = {"x": jnp.eye(2)}
step = jax.jit(opt.step)
after, m = step(s, batch)
assert m["accepted"] and m["solver/iterations"] == 2
assert int(after.step) == 1 and jnp.isfinite(after.params).all()
```

The two iterations above consume one global step. To reuse directions across batches, use [cross-batch NL-TGCR](./cross-batch.md).

[Constructor and defaults](../reference/index.md#txnltgcroptimizer)
