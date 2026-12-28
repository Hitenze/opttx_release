# Graph models

`opttx.models` includes small dense Flax GCN and GAT models. Inputs are a feature matrix of shape `(nodes, features)` and a square adjacency matrix. Row $i$ aggregates messages from columns $j$. Keep labels and train, validation and test masks separate. Optimize only the training loss on the intended nodes.

## Run one graph

```python
import jax
import jax.numpy as jnp
from opttx.models import GAT, GCN, attention_bytes

x = jnp.eye(4)
adj = jnp.array(
    [[0.0, 1.0, 0.0, 0.0], [1.0, 0.0, 1.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0]]
)
models = [GCN(hidden_features=(8,), out_features=2), GAT(hidden_features=((4, 2),), out_features=2)]
for model in models:
    variables = model.init(jax.random.key(0), x, adj)
    output = model.apply(variables, x, adj)
    assert output.shape == (4, 2) and jnp.isfinite(output).all()
assert attention_bytes(4, 2, jnp.float32) == 128
```

A GCN can add self-loops and apply symmetric degree normalization. Disable normalization and self-loop insertion if the adjacency is already prepared. GAT treats nonzero entries as edges and learns separate source and destination vectors for each head. Self-loops are added to the edge mask regardless of the diagonal of the adjacency. Without self-loops an isolated row has zero attention. Hidden GAT layers concatenate heads and the output averages them.

Set `param_dtype` for storage and `dtype` for the computation. During training pass `training=True` and supply a dropout key. An application adapter can unpack a tuple from a single batch key and forward `rngs` to `model.apply`.

## Estimate attention cost

A single dense attention tensor needs $N^2 H$ elements. `attention_bytes(nodes, heads, dtype)` reports that one allocation. Logits, masks, gradients and temporary storage can raise peak memory substantially. Use small graphs or an external sparse model for larger workloads.

Check the terms of use for any graph dataset. Record its source, preprocessing, split and checksum with each experiment.
