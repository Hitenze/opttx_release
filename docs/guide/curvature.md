# Curvature products

Choose a curvature approximation by the structure of the objective. A builder takes the same model variables, batch, step and optional random streams as a forward evaluation. It returns a linear function on a direction tree with the parameter structure, shapes and dtypes. Rebuild it when the linearization point changes.

| Builder | Product for direction $v$ | Use |
| --- | --- | --- |
| `build_hessian_matvec` | $\nabla^2 L\,v$ | Full model and loss curvature, possibly indefinite |
| `build_ggn_matvec` | $\sum_i w_i J_i^\top H_{\ell_i}J_i v$ | Generalized Gauss–Newton for losses convex in model output |
| `build_efisher_matvec` | $\sum_i w_i G_i^\top G_i v / n_i$ | Outer products of individual sample loss gradients |

$J_i$ is the Jacobian of the entire batched model output. $H_{\ell_i}$ includes the loss reduction. The rows of $G_i$ are gradients of individual losses before averaging. Each term contributes its weight once. The empirical Fisher needs `reduction="mean"` for every term. It generally differs from the GGN and can vanish at an interpolating solution. No expectation over model-generated labels is taken.

## See the difference on a linear model

```python
import jax.numpy as jnp
import opttx as tx


def model(variables, x):
    return x @ variables["params"]


term = tx.TermSpec("squares", "x", lambda y, _: 0.5 * y**2, reduction="mean")
obj = tx.Objective([term])
args = (obj, model, {"params": jnp.array([2.0, 3.0])}, {"x": jnp.eye(2)}, 0)
v = jnp.ones(2)
h = tx.build_hessian_matvec(*args)
g = tx.build_ggn_matvec(*args)
f = tx.build_efisher_matvec(*args)
assert jnp.allclose(h(v), jnp.array([0.5, 0.5]))
assert jnp.allclose(h(v), g(v))
assert jnp.allclose(f(v), jnp.array([2.0, 4.5]))
damped = tx.build_damped_matvec(g, 0.1)
assert jnp.allclose(damped(v), 0.6 * v)
```

## Damping and solver choice

`build_damped_matvec(A, damping)` adds $\lambda v$. A positive shift makes a positive semidefinite system positive definite. For a full Hessian, negative eigenvalues may remain. Use [CG](../optimizers/cg.md) for positive definite problems and consider [CR](../optimizers/cr.md) for symmetric indefinite ones. Monitor residuals independently and compare actual loss after an update.

OptTx uses full-batch linearizations so cross-example dependencies and a single step's random draws remain consistent. Matrix-free computation avoids a dense parameter Hessian. Saved activations and repeated products can still be expensive. For low-precision training the managers linearize with respect to master parameters and cast for the model. Standalone builders use exactly the variables supplied by the caller.
