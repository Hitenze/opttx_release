# Terms, batches and randomness

A term has a **name** for diagnostics, a **batch key** for routing data and a loss function. The model and the loss receive the same selected batch. A Flax method name or callable can route different terms through different model outputs. Multiple terms may share one batch key.

$$
L(\theta,t) = \sum_{i=1}^{k} w_i(t) \, \ell_i(f_i(\theta, B_i), B_i).
$$

Weights are nonnegative scalars. OptTx sums the weighted losses without dividing by the weight sum. An unspecified term has weight one. A duplicate name, missing batch, unknown weight or reserved metric key raises an error.

## Fit a derivative and a boundary value

Here $u(x)=a x+b$. The derivative uses a separate forward method. Each raw loss can be inspected even when its scheduled weight is zero.

```python
import jax.numpy as jnp
import opttx as tx


def apply(v, x, method=None):
    a, b = v["params"]
    return jnp.full_like(x, a) if method == "derivative" else a * x + b


slope = tx.TermSpec(
    "slope", "interior", lambda y, _: (y - 2) ** 2, method="derivative", reduction="mean"
)
boundary = tx.TermSpec("bc", "edge", lambda y, _: jnp.mean((y - 1) ** 2))
obj = tx.Objective([slope, boundary], {"bc": tx.warmup_schedule(4.0, 2)})
state = tx.TrainState.create(params=jnp.zeros(2), apply_fn=apply)
batch = {"interior": jnp.linspace(0, 1, 7), "edge": jnp.zeros(1)}
start = obj.evaluate_state(state, batch)
weighted = obj.evaluate_state(state.replace(step=2), batch)
assert start["loss/bc"] == 1 and start["weight/bc"] == 0
assert start["loss"] == 4 and weighted["loss"] == 8
```

## Reductions and metrics

- `reduction="scalar"` expects a real floating scalar. Reduce over the axes that have a physical meaning for your problem.
- `reduction="mean"` expects a vector of per-example floating losses. All nonscalar batch leaves share the leading sample size. OptTx averages that vector in at least FP32. This representation is required by [empirical Fisher](./curvature.md).
- A loss may return `(loss, {"mae": scalar_array})`. Auxiliary names are global across terms. The namespaces `loss`, `weight`, `hparams`, `status`, `accepted`, `solver`, `qn`, `optimizer`, `accelerator`, `preconditioner` and `linesearch` are reserved, also behind a `base/` prefix. JIT requires static keys and scalar JAX arrays.

A zero-weight term is disconnected from differentiation. By default its raw value is still computed for monitoring and can be nonfinite. Use `skip_zero_weight=True` to return zeros for its diagnostics and avoid the inactive forward execution. JAX still traces both branches, so supply a valid batch structure. An active mean over an empty sample is undefined. For changing batch shapes, prefer fixed shapes and an explicit mask.

## Dropout and BatchNorm

State holds **base keys**. OptTx folds the global step into each key, then folds in the term index for a multi-term objective. Keep term order stable. Every curvature product, line-search trial and final comparison within a step sees the same draw. A failed step preserves its draw for a retry.

With `batch_stats_mode="frozen"`, supply initialized statistics and configure Flax to use running averages. A single-term objective can instead use `"update"` with a training-mode model. The accepted step stores the statistics from the forward pass at its input parameters exactly once. They keep the container type and dtypes of the stored statistics. Multiple mutable terms would produce competing updates, so that combination raises an error.

```python
import jax
import jax.numpy as jnp
from flax import linen as nn
import opttx as tx


class Network(nn.Module):
    @nn.compact
    def __call__(self, x):
        x = nn.BatchNorm(use_running_average=False)(x)
        return nn.Dropout(0.25, deterministic=False)(x)


model = Network()
x = jnp.arange(16, dtype=jnp.float32).reshape(8, 2)
rngs = {"dropout": jax.random.key(17)}
v = model.init({"params": jax.random.key(0), **rngs}, x)
term = tx.TermSpec("mse", "x", lambda y, _: jnp.mean(y**2))
opt = tx.Adam(tx.Objective([term], batch_stats_mode="update"))
state = tx.TrainState.create(
    apply_fn=model.apply, params=v["params"], batch_stats=v["batch_stats"], rngs=rngs, optimizer=opt
)
new, m = jax.jit(opt.step)(state, {"x": x})
assert bool(m["accepted"]) and int(new.step) == 1
assert any(
    bool(jnp.any(a != b))
    for a, b in zip(jax.tree.leaves(new.batch_stats), jax.tree.leaves(state.batch_stats))
)
```

During evaluation, use an inference-mode model and a distinct evaluation batch for held-out metrics. [Switch and resume](./state.md) covers saving the streams and statistics.
