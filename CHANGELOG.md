# Changelog

## 0.1.0b1 (Candidate)

### Training API

- The beta starts a new API and checkpoint format. Initialize a fresh optimizer.
  Every manager now returns a new state and scalar diagnostics, including
  `accepted`, `status` and the input-parameter `loss`. Use
  `Objective.evaluate_after` for a paired post-update comparison.
- Create and switch phases with `TrainState.create` and `switch_optimizer`.
  Global schedules and base random keys survive phase changes. Checkpoints
  require an explicit training recipe, the same JAX x64 mode and an
  initialized restore template.
- Per-sample losses use `TermSpec(reduction="mean")`. The curvature choices are
  `ggn`, `efisher` and `hessian`. CG, PCG and CR use residual-norm tolerances
  `rtol` and `atol` and return `SolveResult` with work and termination details.
- Optax runtime overrides require registered top-level injections. Use
  `OptaxOptimizer.from_factory` for schedules on the global step.

### Numerical and performance changes

- All 15 managers handle mixed precision with FP32 masters for FP16 and BF16
  parameters. Failed steps preserve optimizer buffers and model statistics.
  The block scan for first-order updates replays invalid or inactive steps.
- SOAP uses per-leaf correction counts and preserves the decay mask above
  dimension limits. MUON normalizes matrix updates and handles empty matrices.
  Shampoo accumulates the coupled decay term in both Gram matrices and
  allocates Adam grafting buffers only on eligible leaves.
  Inspect matrix routes and persistent storage with `estimate_state_bytes`.
- Anderson fits past gradients at the current learning rate. QN-CG clears
  pairs when term weights or damping change. TGS and both
  accelerators offer a descent guard. Graph attention supports independent
  heads and isolated nodes.

### Fixes since 0.1.0a6

- L-BFGS tries the full quasi-Newton step first. The previous initial guess reused
  the last step size and could keep every later step short. Trial points are
  rounded to the parameter dtype, so an accepted step has the loss that the line
  search saw.
- CR no longer stalls on symmetric indefinite systems with matching positive and
  negative eigenvalues. It stops near the least-squares point of a singular
  system. The solver stores two more vectors.
- NL-TGCR restarts no longer depend on the scale of the loss. Cross-batch NL-TGCR
  keeps its basis when a batch repeats and adds a pair for a residual outside the
  basis. Nonfinite curvature rejects the step.
- Anderson `regularization` is relative to the squared size of the stored
  differences and defaults to 1e-6. The absolute ridge disabled the acceleration
  for small steps.
- Updated batch statistics keep their stored container and dtypes. Weakly typed
  scalars become strongly typed when a state is created.
- GGN products skip integer and boolean model outputs. Empirical Fisher products
  divide by the batch size before the reverse pass to avoid FP16 overflow.
- Shampoo grafting, the SOAP eigenbasis and MUON updates behave the same for
  small and large gradients. An FP16 or BF16 learning rate keeps weight decay.
  Adam corrects its bias when `beta2` is close to one.
- The Optax adapter supports donated states and schedules that are undefined
  before their phase. It rejects negative values from registered native schedules.
- GAT keeps a self-loop when the diagonal entry of the adjacency is −1.
- Subspace solvers reject integer starting points. `build_damped_matvec` rejects a
  negative array. Accelerators check the curvature type of the wrapped optimizer.

### Distribution and verification

- OptTx requires Python 3.11 or later. The development extra includes SciPy.
- Added installed-wheel checks, isolated examples, API docs, paired benchmarks
  and a release workflow that requires independent NVIDIA validation.
  Datasets and generated research outputs stay outside the distribution.
- The tests, examples, benchmarks and release workflow live in the development
  repository. The public repository carries the package and its documentation. The
  `dev`, `examples` and `bench` extras serve the development repository.

## 0.1.0a6 (2026-12-02)

- Added `skip_zero_weight` for inactive loss terms and reused random draws within a step.
- Improved scaling and complex Hermitian support in CG and PCG.
- Increased precision for Adam moments and L-BFGS history on half-precision models.

## 0.1.0a5 (2026-11-29)

- Switched Anderson mixing to a thin SVD and preserved mixed-precision leaves under JIT and scan.
- Fixed small-curvature and early-exit handling in Krylov methods, including CR look-ahead.
- Fixed zero directions in TGS and NL-TGCR, reset L-BFGS history on weight changes and passed per-step RNG keys through SGD.
- Rejected duplicate objective terms and returned zero attention for isolated nodes without self-loops.

## 0.1.0a4 (2026-08-23)

- Added preconditioned CG with recycled directions, a configurable history window and an optional reset threshold.
- Reused the forward linearization across curvature products.

## 0.1.0a3 (2026-08-21)

- Added empirical Fisher products and preserved cross-sample dependencies in generalized Gauss–Newton products.
- Corrected CR stopping criteria and TGS restart estimates. Removed the initial product with zero for CG and CR.
- Updated scalar and low-precision handling in TGS and NL-TGCR.

## 0.1.0a2 (2026-07-03)

- Added schedules, runtime overrides and effective hyperparameter metrics.
- Validated scalar controls, updated the Optax requirement and packaged `py.typed`.

## 0.1.0a1 (2025-12-29)

- Introduced multi-term objectives, first-order and matrix-free optimizers and a shared JAX training interface.
