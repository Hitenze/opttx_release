# Shampoo

Shampoo preconditions a gradient with damped inverse fourth roots of its row and column Gram averages. `max_precond_dim` limits each axis independently. Leaves without an eligible axis use momentum. With `weight_decay`, both the update and the Gram averages use `gradient + weight_decay * parameter`. An axis with a zero Gram matrix keeps the identity transform.

When the gradient scale jumps between refreshes, a cached inverse root can amplify the next update. With `grafting="none"`, OptTx caps the direction's Frobenius norm before momentum. For a gradient `G` with two preconditioned axes, the cap is `B = sqrt(min(G.shape) / (1 - precond_beta))`. With one preconditioned axis, it is `sqrt(B * norm(G))`.

Refreshes fall on multiples of `precond_frequency`, starting with the first one at or after `start_preconditioning_step`. With a frequency of 10 and a start of 11, the first refresh occurs on update 20.

Here the first refresh occurs on update two. `grafting="adam"` matches the preconditioned direction’s norm to an Adam update and adds two moment buffers on eligible leaves. Other choices are `"sgd"` and `"none"`.

```python
import jax
import jax.numpy as jnp
import opttx as tx

obj = tx.Objective([tx.TermSpec("fit", "x", lambda y, _: jnp.mean(y**2))])
opt = tx.Shampoo(
    obj, learning_rate=0.001, grafting="adam", precond_frequency=2, start_preconditioning_step=2
)
s = tx.TrainState.create(
    apply_fn=lambda v, x: x @ v["params"], params=jnp.ones((2, 2)), optimizer=opt
)
batch = {"x": jnp.eye(2)}
step = jax.jit(opt.step)
one, m = step(s, batch)
two, n = step(one, batch)
assert m["accepted"] and n["accepted"]
assert not m["preconditioner/refreshed"] and n["preconditioner/refreshed"]
assert jnp.isfinite(n["preconditioner/update_norm"])
```

Monitor `preconditioner/update_norm` when the batch distribution changes. Shorter refresh intervals track the new gradient scale sooner and require more eigendecompositions.

[Constructor and defaults](../reference/index.md#txshampoo)
