# Precision and memory

## Choose the parameter dtype

All 15 managers accept nonempty real parameter trees. With Flax, `param_dtype` sets stored parameter precision. `dtype` controls computation inside a layer. Input dtypes, JAX promotion rules and the loss function also influence precision.

| Stored leaf | Optimization leaf | Additional parameter storage |
| --- | --- | --- |
| FP16 or BF16 | FP32 | 4 bytes per element |
| FP32 | FP32 | None |
| FP64 | FP64 | None |

In mixed trees only low-precision leaves have shadows. The model receives the original parameter dtypes on every evaluation. FP32 masters accumulate small increments. They cannot repair overflow in the forward pass or recover gradients already rounded to zero. Accumulate losses in at least FP32. Inspect `status` and lower the learning rate or increase compute precision on failures. No automatic loss scaling is performed.

For FP64, enable `JAX_ENABLE_X64=1` before creating arrays. An x64-enabled process can still train FP32 Flax models. Changing the global mode can change default scalar dtypes and checkpoint layout. The checkpoint verifier requires the same mode at restore. For high-accuracy comparisons on NVIDIA hardware, compare default matmul precision with `JAX_DEFAULT_MATMUL_PRECISION=highest`. Floating-point trajectories can differ across devices.

## Budget before allocating

```python
import jax
import jax.numpy as jnp
import opttx as tx

obj = tx.Objective([tx.TermSpec("fit", "x", lambda y, _: jnp.mean(y**2))])
params = {"weights": jax.ShapeDtypeStruct((4096, 4096), jnp.bfloat16)}
cost = tx.estimate_state_bytes(tx.Shampoo(obj), params)
assert cost.master_bytes == 64 * 2**20
assert cost.parameter_bytes == 32 * 2**20
assert cost.routes["['weights']"] == "both"
print(cost.total_bytes / 2**20, "MiB", cost.largest_buffer)
```

`total_bytes` adds model parameters, FP32 shadows and optimizer buffers. `history_bytes` is included in `optimizer_bytes`. Batch data, statistics, random keys, the global step, compiled code and temporary workspaces are outside the estimate. Compare with compiler memory analysis and measured device peaks on a representative step, including a refresh. Driver preallocation can dominate external GPU readings.

- **Adam** stores two moment trees. Vanilla SGD uses no momentum buffer.
- **SOAP and Shampoo** can allocate square matrices on each eligible axis. Limit `max_precond_dim`, inspect `routes` and budget for decomposition temporaries. A 4096 by 4096 FP32 Shampoo leaf with both axes and no grafting uses about 320 MiB of optimizer state alone.
- **QN-CG** reserves two parameter-sized trees per inner iteration per retained outer step. Lower `cg_iters` or `qn_window` before increasing model width.
- **Subspace methods** store stacked vectors. Tune `mem_size` alongside peak memory and wall time. [Graph attention](./graphs.md) also consumes quadratic activation memory.
