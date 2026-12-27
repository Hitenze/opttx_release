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

### Distribution and verification

- OptTx requires Python 3.11 or later. The development extra includes SciPy.
- Added installed-wheel checks, isolated examples, API docs, paired benchmarks
  and a release workflow that requires independent NVIDIA validation.
  Datasets and generated research outputs stay outside the distribution.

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
