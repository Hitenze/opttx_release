# MUON

MUON applies a Newton–Schulz polynomial to the momentum of each rank-two leaf. `ns_steps` sets the number of matrix iterations and `ns_coeffs` sets the polynomial.

Other ranks use Adam moments. Weight decay defaults to zero. With `wd_on_2d_only=True`, a nonzero decay applies only to matrices.

```python
import jax
import jax.numpy as jnp
import opttx as tx

obj = tx.Objective([tx.TermSpec("fit", "x", lambda y, _: jnp.mean(y**2))])
opt = tx.MUON(obj, learning_rate=0.01, ns_steps=5)
params = {"kernel": jnp.eye(3), "bias": jnp.ones(3)}
s = tx.TrainState.create(
    apply_fn=lambda v, x: x @ v["params"]["kernel"] + v["params"]["bias"],
    params=params,
    optimizer=opt,
)
routes = tx.estimate_state_bytes(opt, params).routes
assert routes["['kernel']"] == "newton-schulz"
assert routes["['bias']"] == "adamw"
after, m = jax.jit(opt.step)(s, {"x": jnp.eye(3)})
assert m["accepted"]
assert jnp.linalg.norm(after.params["kernel"] - params["kernel"]) > 0
```

[Constructor and defaults](../reference/index.md#txmuon)
