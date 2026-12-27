# CG and QN preconditioning

Conjugate gradients approximately solves `(A + damping * I) p = gradient`, then subtracts `learning_rate * p`. The shifted system must be positive definite. For squared residuals, start with damped [GGN](../guide/curvature.md).

With `precond="qn"`, CG can retain search directions and their images from GGN or empirical Fisher solves. Two iterations and a two-step window give four pair slots in this example.

```python
import jax
import jax.numpy as jnp
import opttx as tx

obj = tx.Objective([tx.TermSpec("fit", "x", lambda y, _: jnp.mean(y**2))])
opt = tx.CGOptimizer(obj, cg_iters=2, damping=0.1, curvature_type="ggn", precond="qn", qn_window=2)
s = tx.TrainState.create(
    apply_fn=lambda v, x: x @ v["params"], params=jnp.ones((2, 2)), optimizer=opt
)
batch = {"x": jnp.eye(2)}
step = jax.jit(opt.step)
one, m = step(s, batch)
two, n = step(one, batch)
assert m["accepted"] and n["accepted"] and m["solver/converged"]
assert n["qn/active_pairs"] > 0 and n["qn/capacity"] == 4
assert obj.evaluate_after(s, two, batch)["loss"] < m["loss"]
```

Check `solver/residual` and `solver/matvecs` against the work budget. Each retained pair costs two parameter-sized trees. Changes in weights or damping clear the pairs. With `qn_reset_tau=tau`, the optimizer also discards the pairs unless the previous solve’s first quotient satisfies `1/tau < q0 < tau`.

[Constructor and defaults](../reference/index.md#txcgoptimizer)
