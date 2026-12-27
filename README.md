# OptTx

OptTx is a JAX optimization library for scientific machine learning. Combine several loss terms in one objective and switch optimizers without resetting the model, random streams or global step.

[Install](https://github.com/Hitenze/opttx_release/blob/main/docs/guide/start.md) · [Choose an optimizer](https://github.com/Hitenze/opttx_release/blob/main/docs/optimizers/index.md) · [API reference](https://github.com/Hitenze/opttx_release/blob/main/docs/reference/index.md) · [Changelog](https://github.com/Hitenze/opttx_release/blob/main/CHANGELOG.md)

## Install

Install the **0.1.0b1** candidate from a checkout with Python 3.11–3.14.

```sh
python -m pip install .
```

Start with a fresh optimizer state when moving to the beta. The training API and checkpoint format have changed.

## Fit a linear model

Fit two coefficients by least squares. After five Adam steps, use conjugate gradients to solve a damped generalized Gauss–Newton system.

```python
import jax
import jax.numpy as jnp
import opttx as tx


def predict(variables, data):
    x, _ = data
    return x @ variables["params"]


def mse(prediction, data):
    _, y = data
    return jnp.mean((prediction - y) ** 2)


batch = {"train": (jnp.eye(2), jnp.array([2.0, -1.0]))}
objective = tx.Objective([tx.TermSpec("fit", "train", mse)])
adam = tx.Adam(objective, learning_rate=0.05)
state = tx.TrainState.create(apply_fn=predict, params=jnp.zeros(2))
state = adam.init(state, validate=True, example_batch=batch)
step = jax.jit(adam.step)
for _ in range(5):
    state, metrics = step(state, batch)
    assert bool(metrics["accepted"])

cg = tx.CGOptimizer(objective, curvature_type="ggn", damping=0.001, cg_iters=2)
before = state.switch_optimizer(cg)
after, metrics = jax.jit(cg.step)(before, batch)
loss = objective.evaluate_after(before, after, batch)["loss"]
assert bool(metrics["accepted"]) and int(after.step) == 6
assert float(loss) < 1e-5
print("Loss before and after CG", float(metrics["loss"]), float(loss))
```

`metrics["loss"]` is measured before the update. `evaluate_after` uses the new parameters with the original weights, random draws and batch statistics. Inspect `metrics["status"]` if a step is rejected.

## Choosing a method

| Workload | Starting point |
| --- | --- |
| Stochastic minibatches | Adam, AdamW, SGD or an Optax transformation |
| PDE residuals and boundary data | Adam followed by damped GGN-CG |
| Ill-conditioned systems | CG with `precond="qn"` to recycle search directions |
| Symmetric indefinite systems | Conjugate residual |
| Smooth full-batch objectives | L-BFGS with zoom line search |
| Matrix parameters | MUON, SOAP or Shampoo |
| Short histories of gradients or steps | NL-TGCR, TGS or Anderson acceleration |

FP16 and BF16 model parameters use FP32 master copies. Enable JAX x64 before initializing FP64 parameters. Call `tx.estimate_state_bytes` to budget for optimizer history and preconditioners.

## User guide

- [Build a multi-term objective](https://github.com/Hitenze/opttx_release/blob/main/docs/guide/objectives.md) and [schedule its weights](https://github.com/Hitenze/opttx_release/blob/main/docs/guide/schedules.md).
- [Check step status and metrics](https://github.com/Hitenze/opttx_release/blob/main/docs/guide/steps.md), [switch methods and restore checkpoints](https://github.com/Hitenze/opttx_release/blob/main/docs/guide/state.md).
- [Choose a curvature product](https://github.com/Hitenze/opttx_release/blob/main/docs/guide/curvature.md) and [solve a linear system](https://github.com/Hitenze/opttx_release/blob/main/docs/guide/solvers.md).
- [Select precision and estimate memory](https://github.com/Hitenze/opttx_release/blob/main/docs/guide/precision.md) or [train on a graph](https://github.com/Hitenze/opttx_release/blob/main/docs/guide/graphs.md).
- [Troubleshooting](https://github.com/Hitenze/opttx_release/blob/main/docs/guide/faq.md) · [Support](https://github.com/Hitenze/opttx_release/blob/main/SUPPORT.md) · [Security](https://github.com/Hitenze/opttx_release/blob/main/SECURITY.md)

## License and citation

[MIT](https://github.com/Hitenze/opttx_release/blob/main/LICENSE). For software citation details, see [CITATION.cff](https://github.com/Hitenze/opttx_release/blob/main/CITATION.cff).
