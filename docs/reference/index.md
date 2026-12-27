# Public API

OptTx `0.1.0b1`. Examples use `import opttx as tx`. Signatures omit Flax’s internal `parent` argument.

## Training

[Read the guide](../guide/steps.md)

### tx.TermSpec

```text
tx.TermSpec(name, batch_key, loss_fn, method=None, reduction='scalar')
```

Bind a named loss to a batch key and an optional Flax method.

### tx.Objective

```text
tx.Objective(
    terms,
    loss_weights=None,
    *,
    skip_zero_weight=False,
    batch_stats_mode='frozen',
)
```

A nonempty collection of named loss terms.

```text
bind(apply_fn, variables, batch, step, *, rngs=None, loss_weights=None, storage=None)
```

Resolve one outer step, with a repeatable draw for every term.

```text
evaluate(apply_fn, variables, batch, step, *, rngs=None, loss_weights=None)
```

Evaluate without committing model statistics.

```text
evaluate_state(state, batch, *, loss_weights=None)
```

Evaluate the current weights at the state's global step.

```text
evaluate_after(before, after, batch, *, loss_weights=None)
```

Re-evaluate new parameters with the previous weights, statistics and draws.

### tx.TrainState

```text
tx.TrainState(
    step,
    params,
    opt_state,
    apply_fn,
    batch_stats=None,
    rngs=None,
    master_params=None,
    history_signature=None,
    optimizer_name=None,
)
```

Training state for a single model.

```text
create(
    *,
    apply_fn,
    params,
    optimizer=None,
    opt_state=None,
    step=0,
    batch_stats=None,
    rngs=None,
)
```

Construct the model state and optionally initialize an optimizer.

```text
with_params(params)
```

Replace weights and clear incompatible optimizer history and shadows.

```text
working_params()
```

Return FP32 master leaves in place of FP16 and BF16 parameters.

```text
switch_optimizer(optimizer, *, example_batch=None, validate=False)
```

Start a fresh optimization phase while preserving the global clock.

### tx.Optimizer

Structural protocol with objective, DYNAMIC_HPARAMS, init and step.

```text
init(state, *, example_batch=None, validate=False)
```

```text
step(state, batch, hparams=None, loss_weights=None)
```

All 15 built-in managers also provide block execution.

```text
scan(state, batch, *, length=None, hparams=None, loss_weights=None)
```

### tx.StepStatus

`OK = 0` · `INACTIVE = 1` · `INVALID_INPUT = 2` · `NONFINITE = 3` · `REJECTED = 4`

### tx.checkpoint_bytes

```text
tx.checkpoint_bytes(state, *, config)
```

Serialize state and a JSON training recipe. Functions stay in the template.

### tx.restore_checkpoint

```text
tx.restore_checkpoint(template, data, *, config)
```

Restore an initialized template, validating the raw layout before casting.

## Schedules

[Read the guide](../guide/schedules.md)

### tx.ScalarOrSchedule

float | int | Callable[[step], scalar]

### tx.resolve_hparam

```text
tx.resolve_hparam(name, spec, step, overrides=None)
```

Use a one-step override, then a schedule or constant. Require a real scalar.

### tx.constant_schedule

```text
tx.constant_schedule(value)
```

A schedule that always returns ``value`` (as a scalar array).

### tx.warmup_schedule

```text
tx.warmup_schedule(base_value, warmup_steps)
```

Ramp linearly from zero to base_value over warmup_steps, then hold.

## Memory

[Read the guide](../guide/precision.md)

### tx.StateEstimate

```text
tx.StateEstimate(
    parameter_bytes,
    master_bytes,
    optimizer_bytes,
    history_bytes,
    largest_buffer,
    largest_buffer_bytes,
    routes,
)
```

Byte counts for parameters, master copies and optimizer buffers.

`total_bytes` adds parameter, master and optimizer bytes.

### tx.estimate_state_bytes

```text
tx.estimate_state_bytes(optimizer, params)
```

Trace initialization without allocating any model-sized buffers.

## Curvature

[Read the guide](../guide/curvature.md)

### tx.build_ggn_matvec

```text
tx.build_ggn_matvec(
    objective,
    apply_fn,
    variables,
    batch,
    step,
    *,
    rngs=None,
    loss_weights=None,
)
```

Build sum(w J.T H_output J) for generalized Gauss–Newton products.

### tx.build_hessian_matvec

```text
tx.build_hessian_matvec(
    objective,
    apply_fn,
    variables,
    batch,
    step,
    *,
    rngs=None,
    loss_weights=None,
)
```

Linearize the gradient of the full weighted loss, including model curvature.

### tx.build_efisher_matvec

```text
tx.build_efisher_matvec(
    objective,
    apply_fn,
    variables,
    batch,
    step,
    *,
    rngs=None,
    loss_weights=None,
)
```

Build sum(w G.T G / n), with per-example loss gradients as rows of G.

### tx.build_damped_matvec

```text
tx.build_damped_matvec(base_matvec, damping)
```

Add a nonnegative Tikhonov shift to a matrix-free operator.

## Solvers

[Read the guide](../guide/solvers.md)

### tx.cg_solve

```text
tx.cg_solve(matvec, b, x0=None, maxiter=10, *, rtol=1e-05, atol=0.0)
```

Solve Ax=b until ||b-Ax|| <= max(atol, rtol*||b||) or the iteration budget.

### tx.pcg_solve

```text
tx.pcg_solve(matvec, b, Minv=None, x0=None, maxiter=10, *, rtol=1e-05, atol=0.0)
```

Solve a positive definite system with an optional SPD inverse preconditioner.

### tx.cr_solve

```text
tx.cr_solve(matvec, b, x0=None, maxiter=10, *, rtol=1e-05, atol=0.0)
```

Solve Ax=b with a norm tolerance and one look-ahead step at orthogonality.

### tx.SolveResult

```text
tx.SolveResult(solution, info, history=None)
```

A Krylov solution, scalar diagnostics and optional PCG history.

### tx.SolverInfo

```text
tx.SolverInfo(iterations, initial_residual, residual, converged, reason, matvecs)
```

Norms are those of the initial and final recursive residuals.

### tx.SolverStatus

`CONVERGED = 0` · `INITIAL_RESIDUAL = 1` · `ITERATION_LIMIT = 2` · `NONPOSITIVE_CURVATURE = 3` · `BREAKDOWN = 4` · `NONFINITE = 5` · `INVALID_INPUT = 6`

### tx.nltgcr_solve_fori

```text
tx.nltgcr_solve_fori(
    matvec,
    grad_fn,
    x0,
    maxiter=10,
    mem_size=5,
    learning_rate=1.0,
    safeguard=1000.0,
)
```

Return (parameters, update count) after maxiter NLTGCR updates.

### tx.tgs_solve_fori

```text
tx.tgs_solve_fori(
    grad_fn,
    x0,
    maxiter=10,
    mem_size=5,
    learning_rate=1.0,
    safeguard=1000.0,
    reversed=False,
)
```

Return (parameters, update count) after exactly maxiter TGS updates.

## Optimizers

[Read the guide](../optimizers/index.md)

### tx.SGD

[Usage and diagnostics](../optimizers/sgd.md)

```text
tx.SGD(objective, learning_rate=0.01, momentum=0.0, nesterov=False)
```

SGD with classical or Nesterov momentum.

### tx.Adam

[Usage and diagnostics](../optimizers/adam.md)

```text
tx.Adam(objective, learning_rate=0.001, beta1=0.9, beta2=0.999, eps=1e-08)
```

Adam with bias correction on the local update count.

### tx.AdamW

[Usage and diagnostics](../optimizers/adamw.md)

```text
tx.AdamW(
    objective,
    learning_rate=0.001,
    beta1=0.9,
    beta2=0.999,
    eps=1e-08,
    weight_decay=0.01,
)
```

Decay each parameter by 1 - learning_rate * weight_decay before applying Adam.

### tx.OptaxOptimizer

[Usage and diagnostics](../optimizers/optax.md)

```text
tx.OptaxOptimizer(objective, optax_optimizer, allowed_hparams=())
```

Adapt an Optax gradient transformation.

```text
from_factory(objective, factory, *, hparams)
```

Build a top-level injected transform with OptTx-managed schedules.

### tx.MUON

[Usage and diagnostics](../optimizers/muon.md)

```text
tx.MUON(
    objective,
    learning_rate=0.02,
    beta=0.95,
    beta1_1d=0.9,
    beta2_1d=0.999,
    ns_steps=5,
    nesterov=True,
    eps=1e-07,
    weight_decay=0.0,
    wd_on_2d_only=True,
    ns_coeffs=None,
)
```

Orthogonalize matrix momentum with Newton–Schulz iterations.

### tx.Shampoo

[Usage and diagnostics](../optimizers/shampoo.md)

```text
tx.Shampoo(
    objective,
    learning_rate=0.001,
    momentum=0.9,
    precond_beta=0.9,
    eps=0.0001,
    precond_frequency=10,
    weight_decay=0.0,
    grafting='none',
    grafting_beta1=0.9,
    grafting_beta2=0.999,
    max_precond_dim=8192,
    start_preconditioning_step=10,
)
```

Precondition matrix gradients and apply momentum to every leaf.

### tx.SOAP

[Usage and diagnostics](../optimizers/soap.md)

```text
tx.SOAP(
    objective,
    learning_rate=0.01,
    beta1=0.95,
    beta2=0.95,
    precond_beta=0.95,
    eps=1e-08,
    jitter=1e-06,
    precond_frequency=10,
    power_iter_steps=1,
    weight_decay=0.0,
    wd_on_2d_only=True,
    max_precond_dim=10000,
)
```

Run Adam in a periodically refreshed basis on eligible matrix axes.

### tx.LBFGSOptimizer

[Usage and diagnostics](../optimizers/lbfgs.md)

```text
tx.LBFGSOptimizer(
    objective,
    learning_rate=None,
    memory_size=10,
    scale_init_precond=True,
    max_linesearch_steps=20,
)
```

Run a line search with a fixed batch and random draw.

### tx.CGOptimizer

[Usage and diagnostics](../optimizers/cg.md)

`curvature_type` accepts `ggn`, `hessian` and `efisher`. Empirical Fisher requires `reduction='mean'` on all terms. Use `precond='qn'` with `ggn` or `efisher`.

```text
tx.CGOptimizer(
    objective,
    learning_rate=1.0,
    damping=0.001,
    cg_iters=10,
    rtol=1e-05,
    atol=0.0,
    curvature_type='ggn',
    precond=None,
    qn_window=1,
    qn_reset_tau=None,
)
```

Solve (A + damping I) p = grad, then subtract learning_rate * p.

### tx.CROptimizer

[Usage and diagnostics](../optimizers/cr.md)

```text
tx.CROptimizer(
    objective,
    learning_rate=1.0,
    damping=0.001,
    cr_iters=10,
    rtol=1e-05,
    atol=0.0,
    curvature_type='hessian',
)
```

Solve (A + damping I) p = grad and subtract learning_rate * p.

### tx.NLTGCROptimizer

[Usage and diagnostics](../optimizers/nltgcr.md)

```text
tx.NLTGCROptimizer(
    objective,
    learning_rate=0.01,
    damping=0.001,
    nltgcr_iters=5,
    mem_size=5,
    curvature_type='ggn',
    safeguard=1000.0,
)
```

Start a fresh search basis on each batch.

### tx.CrossBatchNLTGCROptimizer

[Usage and diagnostics](../optimizers/cross-batch.md)

```text
tx.CrossBatchNLTGCROptimizer(
    objective,
    learning_rate=0.01,
    damping=0.001,
    iters_per_batch=1,
    mem_size=5,
    curvature_type='ggn',
    safeguard=1000.0,
)
```

Reuse up to mem_size pairs of directions and curvature images.

### tx.TGSOptimizer

[Usage and diagnostics](../optimizers/tgs.md)

```text
tx.TGSOptimizer(
    objective,
    learning_rate=0.1,
    tgs_iters=5,
    mem_size=5,
    safeguard=1000.0,
    reversed=False,
    *,
    ensure_descent=False,
)
```

Take tgs_iters updates, starting with one gradient step.

### tx.AAAccelerator

[Usage and diagnostics](../optimizers/aa.md)

```text
tx.AAAccelerator(
    base_optimizer,
    learning_rate=1.0,
    beta=1.0,
    mem_size=5,
    regularization=1e-10,
    *,
    ensure_descent=False,
)
```

Mix base updates using regularized least squares on residual differences.

### tx.TGSAccelerator

[Usage and diagnostics](../optimizers/tgs-accelerator.md)

```text
tx.TGSAccelerator(
    base_optimizer,
    learning_rate,
    mem_size=5,
    safeguard=1000.0,
    reversed=False,
    *,
    ensure_descent=False,
)
```

Mix successive base proposals using their negative gradients.

## Additional solver functions

Use `from opttx import solvers`.

### opttx.solvers.cg_solve_fori

```text
opttx.solvers.cg_solve_fori(matvec, b, x0=None, maxiter=10)
```

Use a static loop with inactive steps masked after exact convergence.

### opttx.solvers.make_lbfgs_preconditioner

```text
opttx.solvers.make_lbfgs_preconditioner(P, AP)
```

Build a matrix-free L-BFGS inverse, ignoring invalid or non-positive pairs.

### opttx.solvers.pcg_solve_fori

```text
opttx.solvers.pcg_solve_fori(matvec, b, Minv=None, x0=None, maxiter=10)
```

Use fixed loop bounds and report the actual number of effective iterations.

### opttx.solvers.cr_solve_fori

```text
opttx.solvers.cr_solve_fori(matvec, b, x0=None, maxiter=10)
```

Execute fixed loop bounds, masking completed and broken recurrences.

## Graph models

[Read the guide](../guide/graphs.md)

### opttx.models.GCN

```text
opttx.models.GCN(
    hidden_features,
    out_features,
    dropout_rate=0.5,
    add_self_loops=True,
    normalize=True,
    dtype=None,
    param_dtype=float32,
    name=None,
)
```

Stack graph convolutions and return one row of logits per node.

### opttx.models.GCNLayer

```text
opttx.models.GCNLayer(
    features,
    use_bias=True,
    activation=relu,
    add_self_loops=True,
    normalize=True,
    dtype=None,
    param_dtype=float32,
    name=None,
)
```

Project node features, aggregate neighbors and apply an optional activation.

### opttx.models.GAT

```text
opttx.models.GAT(
    hidden_features,
    out_features,
    out_heads=1,
    dropout_rate=0.6,
    add_self_loops=True,
    dtype=None,
    param_dtype=float32,
    name=None,
)
```

Concatenate hidden attention heads and average output heads for node logits.

### opttx.models.GATLayer

```text
opttx.models.GATLayer(
    features,
    num_heads=1,
    concat_heads=True,
    dropout_rate=0.0,
    negative_slope=0.2,
    add_self_loops=True,
    dtype=None,
    param_dtype=float32,
    name=None,
)
```

Attend over nonzero entries of a dense adjacency matrix.

### opttx.models.normalize_adjacency

```text
opttx.models.normalize_adjacency(adj, add_self_loops=True)
```

Return D^(-1/2) A D^(-1/2), optionally adding self-loops before normalization.

### opttx.models.attention_bytes

```text
opttx.models.attention_bytes(nodes, heads, dtype=float32)
```

Bytes in a single dense (nodes, nodes, heads) tensor, excluding temporaries.
