# TGS

[Truncated Gram–Schmidt (TGS)](https://doi.org/10.1137/24M1648600) accelerates gradient steps by orthogonalizing recent gradient differences. Each call starts a new subspace. The initial gradient step counts toward `tgs_iters`.

`mem_size` bounds the history. `safeguard` limits growth of the basis and triggers a restart. The bound is the root sum of squares over the retained pairs, as in the authors' C implementation. The restart rule in the paper is stated differently. The bound has units of inverse curvature, so multiply `safeguard` by 1/c after scaling the loss by c.

 A finite update can still raise the loss. Set `ensure_descent=True` to retry an uphill proposal with a single gradient step. If both trials fail, the state is unchanged.

For the loss `(p² − 1)² / 4`, a secant step near the local maximum at zero moves uphill. Here the optimizer accepts the gradient step from 0.25 to 0.2734375.

```python
import jax
import jax.numpy as jnp
import opttx as tx

obj = tx.Objective([tx.TermSpec("fit", "target", lambda p, y: (p**2 - y) ** 2 / 4)])
opt = tx.TGSOptimizer(obj, learning_rate=0.1, tgs_iters=2, ensure_descent=True)
s = tx.TrainState.create(apply_fn=lambda v, _: v["params"], params=jnp.float32(0.25), optimizer=opt)
batch = {"target": jnp.float32(1)}
after, m = jax.jit(opt.step)(s, batch)
assert m["accepted"] and m["solver/fallback"]
assert m["solver/iterations"] == 2
assert jnp.isclose(after.params, 0.2734375)
assert obj.evaluate_after(s, after, batch)["loss"] < m["loss"]
```

By default the new direction is orthogonalized against the full window before the oldest direction is dropped. With `reversed=True`, TGS drops the oldest direction first. For a window of length one, the latest pair defines a secant step.

[Constructor and defaults](../reference/index.md#txtgsoptimizer)
