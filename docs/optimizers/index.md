# Choose an optimizer

For a PINN, start with [Adam](./adam.md) and record the equation loss, boundary loss and error on a held-out grid. Once the loss weights settle, try a damped [CG](./cg.md) step on the same batch. The [training guide](../guide/steps.md) explains how to measure the change in loss.

| Training problem | Method | Main cost or constraint |
| --- | --- | --- |
| Noisy gradients | [Adam](./adam.md) | Two moment buffers |
| Decoupled weight decay | [AdamW](./adamw.md) | Decays every parameter |
| Tight memory budget | [SGD](./sgd.md) | One extra buffer with momentum |
| Clipping, masks or an existing transformation | [Optax adapter](./optax.md) | Overrides require explicit registration |
| Matrix momentum | [MUON](./muon.md) | Newton–Schulz products |
| Correlated rows and columns | [Shampoo](./shampoo.md) | Inverse fourth roots on selected axes |
| Adam in a rotating basis | [SOAP](./soap.md) | Basis refreshes and moment rotation |
| Smooth full-batch refinement | [L-BFGS](./lbfgs.md) | Trial evaluations during line search |
| Positive definite curvature system | [CG](./cg.md) | One product per iteration, optional recycled pairs |
| Symmetric indefinite system | [CR](./cr.md) | Residual reduction may leave the loss higher |
| Nonlinear iterations on one batch | [NL-TGCR](./nltgcr.md) | Repeated gradient and curvature products |
| Related consecutive batches | [Cross-batch NL-TGCR](./cross-batch.md) | Retained directions can become stale |
| Gradient differences within a step | [TGS](./tgs.md) | A new subspace on every call |
| Mix a base optimizer's recent proposals | [Anderson acceleration](./aa.md) | A small least-squares solve |
| Orthogonalize corrections across calls | [TGS accelerator](./tgs-accelerator.md) | Persistent differences and restarts |

Use [`estimate_state_bytes`](../guide/precision.md) to check memory before allocating history.
