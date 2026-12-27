# Conjugate residual

Conjugate residual minimizes the linear residual on a Krylov subspace. It can solve symmetric indefinite systems and defaults to `curvature_type="hessian"`.

Here the Hessian has eigenvalues 2 and −1. The Newton step reaches a saddle and increases the objective even though the solver converges. A shift of 1 would make the system singular.

```python
import jax
import jax.numpy as jnp
import opttx as tx

obj = tx.Objective([tx.TermSpec("saddle", "x", lambda y, _: y[0] ** 2 - 0.5 * y[1] ** 2)])
opt = tx.CROptimizer(obj, cr_iters=3, damping=0.0, rtol=1e-5)
s = tx.TrainState.create(
    apply_fn=lambda v, _: v["params"], params=jnp.array([1.0, 2.0]), optimizer=opt
)
batch = {"x": jnp.float32(0)}
after, m = jax.jit(opt.step)(s, batch)
assert m["accepted"] and m["solver/converged"]
assert jnp.linalg.norm(after.params) < 1e-5
assert obj.evaluate_after(s, after, batch)["loss"] > m["loss"]
```

Check the [solver residual](../guide/solvers.md) and evaluate the proposed step before using it for minimization.

[Constructor and defaults](../reference/index.md#txcroptimizer)
