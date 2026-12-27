# Install and train

Use a fresh environment with Python 3.11 through 3.14. Core requirements are JAX and jaxlib 0.10.2 or later, Flax 0.12.8 or later, Optax 0.2.9 or later, and NumPy 2 or later. JAX may require a newer NumPy.

## Install the checkout

Run these commands in the repository root, alongside `pyproject.toml`.

```sh
python -m venv .venv
. .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install .
python -m pip check
python -I -c "import opttx; print(opttx.__version__, opttx.__file__)"
```

For a local candidate, replace `.` with the exact wheel path. After publication, use `python -m pip install "opttx==0.1.0b1"`. See [JAX installation](https://docs.jax.dev/en/latest/installation.html) for accelerator-specific plugins and drivers. Confirm the selected backend before collecting performance data.

```python
import jax
import opttx as tx

print(tx.__version__, jax.devices())
assert tx.__version__ == "0.1.0b1"
```

## First fit with Flax

A `TermSpec` selects one entry from the outer batch. The model receives that entry. Here a single dense layer learns to map an input to zero.

```python
import jax
import jax.numpy as jnp
from flax import linen as nn
import opttx as tx

x = jnp.eye(3)
batch = {"points": x}
model = nn.Dense(1, use_bias=False)
params = model.init(jax.random.key(42), x)["params"]
objective = tx.Objective([tx.TermSpec("fit", "points", lambda y, _: jnp.mean(y**2))])
opt = tx.Adam(objective, learning_rate=0.01)
state = tx.TrainState.create(apply_fn=model.apply, params=params)
state = opt.init(state, example_batch=batch, validate=True)

step = jax.jit(opt.step)
first = objective.evaluate_state(state, batch)["loss"]
for _ in range(10):
    state, metrics = step(state, batch)
    assert bool(metrics["accepted"])
last = objective.evaluate_state(state, batch)["loss"]
assert last < first and int(state.step) == 10
```

`validate=True` checks the example batch, model and term shapes. Keep the jitted function outside the loop. When using a bound method, create a new compiled step after switching optimizers.

## Next

- [Compose several terms](./objectives.md) or [change the learning rate](./schedules.md).
- [Compare the 15 managers](../optimizers/index.md) and [switch training phases](./state.md).
- [Read status codes](./steps.md) or [diagnose a failed run](./faq.md).
