# Switch and resume

A `TrainState` contains the model parameters, optional FP32 master leaves, model statistics, base random keys, global step, optimizer name, optimizer buffers and any history signature. The Flax `apply_fn` stays static during JIT. Treat the state as immutable.

## Start another training phase

Use `state.switch_optimizer(manager)` even when moving between different configurations of the same manager. The call initializes local counters, moments, subspaces and line-search state from scratch. It preserves the global step, random streams, model weights and running statistics. The first update of the second phase reads the current global step. See [schedules](./schedules.md) for phase-specific controls.

For externally supplied model weights, use `state.with_params(new_params)` and initialize the manager again. This rebuilds master weights and invalidates history. Replacing just `params` via a dataclass update can leave low-precision parameters and master copies out of sync.

## Continue the same phase

`checkpoint_bytes` stores the arrays and typed random keys in a checksummed Flax message. The checkpoint records the JAX x64 mode. Restoring with a different mode fails before any silent conversion to FP32. Include the model architecture, forward modes, ordered terms, optimizer settings, schedules and relevant dataset identifiers in a nonempty JSON recipe. Construct an initialized template with the same recipe before restoring.

```python
from pathlib import Path
from tempfile import TemporaryDirectory
import jax
import jax.numpy as jnp
import opttx as tx

recipe = {"model": "scale", "term": "fit", "optimizer": "Adam", "lr": 0.01}
obj = tx.Objective([tx.TermSpec("fit", "x", lambda y, _: jnp.mean(y**2))])
opt = tx.Adam(obj, learning_rate=recipe["lr"])


def initial():
    return tx.TrainState.create(
        apply_fn=lambda v, x: v["params"] * x, params=jnp.ones(2, jnp.bfloat16), optimizer=opt
    )


batch = {"x": jnp.ones(2)}
state, _ = opt.step(initial(), batch)
with TemporaryDirectory() as directory:
    file = Path(directory) / "state.msgpack"
    file.write_bytes(tx.checkpoint_bytes(state, config=recipe))
    restored = tx.restore_checkpoint(initial(), file.read_bytes(), config=recipe)

expected, _ = opt.step(state, batch)
actual, _ = opt.step(restored, batch)
assert int(actual.step) == 2
assert all(
    bool(jnp.array_equal(a, b))
    for a, b in zip(jax.tree.leaves(expected), jax.tree.leaves(actual), strict=True)
)
```

The restore path checks package and format versions, manager name, recipe, raw shapes, dtypes, step and checksum. The recipe describes code supplied by the caller. OptTx cannot check whether two Python functions implement the same behavior. Load trusted checkpoints only. Save the sampler cursor, host RNG and any external scheduler state alongside the checkpoint. Use a temporary file and atomic rename for long-running jobs.

To check a restart, save the state before a step. In a fresh process, reconstruct the training setup and restore the state. Run both paths on the same next batch and compare the returned parameters, optimizer buffers, step and metrics.
