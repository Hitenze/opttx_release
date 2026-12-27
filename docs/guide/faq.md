# Troubleshooting

## Why did a reported loss increase after a successful step?

`metrics["loss"]` describes the parameters before the update. Compare `objective.evaluate_after(before, after, batch)["loss"]` with that value to hold random draws, weights and statistics fixed. Pass matching weight overrides. The training loss may increase even for a finite, accepted update. Inspect term weights and held-out errors separately.

## Why is the counter unchanged?

Inspect [step status](./steps.md). Invalid traced inputs, numerical failures and rejected trials leave all state unchanged. Retrying the same operation with the same state can reproduce the same failure indefinitely. Bound your retries and change the offending controls. All-zero loss weights advance only the global schedule. A zero learning rate can still change local moments.

## Why is an inactive term NaN?

An inactive loss remains available as a diagnostic by default. Use `skip_zero_weight=True` to skip its forward execution and return zero diagnostics. Its batch and model still need valid shapes for tracing. For active terms, avoid divisions by an empty mask, define stable transforms and check inputs before JIT.

## Why did a learning-rate override fail?

Check `DYNAMIC_HPARAMS` and the [Optax bridge](../optimizers/optax.md). A prebuilt Optax schedule owns its key. For per-step control, register a top-level numeric injection or use `OptaxOptimizer.from_factory`. On an accelerator, `learning_rate` scales the correction and `base/learning_rate` controls the wrapped update.

## Why is JAX compiling again?

Keep jitted callables, parameter and batch structures, override keys, array shapes and scalar dtypes stable. Set global precision options once at process startup. Run `JAX_LOG_COMPILES=1` on a short reproducer. Separate lowering, compilation, first execution and warmed runs. Synchronize every timed result with `jax.block_until_ready`.

## Why did CG stop early?

Read `solver/reason`, `solver/iterations` and `solver/residual`. Recompute the residual on a small system. Check whether the loss is convex in output for GGN. A full Hessian can be indefinite. See the [solver guide](./solvers.md).

## Why did memory or latency jump?

Compare [persistent buffer estimates](./precision.md) with actual device peaks. Matrix factorizations can cause periodic spikes. Try a smaller preconditioner dimension, shorter subspace window or fewer inner steps. Record how those changes affect errors and failures.

## Why does a checkpoint fail to restore?

Rebuild the exact version, architecture, ordered terms and optimizer settings. Match the recipe, random key types, parameter tree and x64 mode. A checksum failure indicates altered or incomplete bytes. Use the last verified checkpoint. Alpha optimizer states do not load in this beta.

## How do I report a problem?

Follow the [support guide](https://github.com/Hitenze/opttx_release/blob/main/SUPPORT.md). Include a synthetic reproducer, environment, seed, input dtypes, JAX configuration and status. Keep private data, credentials and checkpoints out of issues.
