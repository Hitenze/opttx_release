"""Portable Flax checkpoints with explicit model and optimizer configuration."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
from flax import serialization

from .state import TrainState


def _is_key(leaf: Any) -> bool:
    return hasattr(leaf, "dtype") and jax.dtypes.issubdtype(leaf.dtype, jax.dtypes.prng_key)


def _manifest(state: TrainState, config: Mapping[str, Any]) -> str:
    from . import __version__

    if state.optimizer_name is None or not config:
        raise ValueError("An initialized optimizer and its explicit configuration are required")
    if not isinstance(config, Mapping):
        raise TypeError("Checkpoint config must be a JSON mapping")

    def validate_keys(value: Any) -> None:
        if isinstance(value, Mapping):
            for name, v in value.items():
                if not isinstance(name, str):
                    raise TypeError("Checkpoint configuration keys must be strings")
                validate_keys(v)
        elif isinstance(value, (tuple, list)):
            for v in value:
                validate_keys(v)

    validate_keys(config)
    leaves = []
    for path, x in jax.tree_util.tree_leaves_with_path(state):
        if jax.dtypes.canonicalize_dtype(x.dtype, allow_extended_dtype=True) != x.dtype:
            raise ValueError(
                f"Checkpoint leaf {jax.tree_util.keystr(path)} of dtype {x.dtype} "
                "is incompatible with the active JAX x64 mode"
            )
        leaves.append((jax.tree_util.keystr(path), x.shape, str(x.dtype)))
    return json.dumps(
        {
            "format": 1,
            "x64": jax.config.x64_enabled,
            "version": __version__,
            "optimizer": state.optimizer_name,
            "config": dict(config),
            "leaves": leaves,
        },
        allow_nan=False,
        sort_keys=True,
    )


def _payload(state: TrainState) -> Any:
    raw = jax.tree.map(lambda x: jax.random.key_data(x) if _is_key(x) else x, state)
    return serialization.to_state_dict(raw)


def _checksum(manifest: str, payload: Any) -> str:
    # Detect an accidentally altered payload even if every shape still matches.
    digest = hashlib.sha256(manifest.encode())
    for x in jax.tree.leaves(payload):
        digest.update(np.ascontiguousarray(x).view(np.uint8))
    return digest.hexdigest()


def checkpoint_bytes(state: TrainState, *, config: Mapping[str, Any]) -> bytes:
    """Serialize state and a JSON training recipe. Functions stay in the template."""
    manifest = _manifest(state, config)
    if int(state.step) < 0:
        raise ValueError("Invalid training progress in checkpoint")
    payload = jax.device_get(_payload(state))
    return serialization.msgpack_serialize(
        {
            "manifest": manifest,
            "step": int(state.step),
            "state": payload,
            "sha256": _checksum(manifest, payload),
        }
    )


def restore_checkpoint(
    template: TrainState, data: bytes, *, config: Mapping[str, Any]
) -> TrainState:
    """Restore an initialized template, validating the raw layout before casting."""
    record = serialization.msgpack_restore(data)
    expected = _manifest(template, config)
    if not isinstance(record, dict) or record.get("manifest") != expected:
        raise ValueError(
            "Checkpoint version, configuration, x64 mode, optimizer or array layout mismatch"
        )
    payload = record.get("state")
    if not isinstance(payload, dict):
        raise ValueError("Missing checkpoint state")
    target = _payload(template)
    layout: Any = jax.tree.structure(payload)
    if layout != jax.tree.structure(target) or any(
        not hasattr(x, "dtype") or a.shape != x.shape or a.dtype != x.dtype
        for a, x in zip(jax.tree.leaves(target), jax.tree.leaves(payload), strict=True)
    ):
        raise ValueError("Checkpoint array shape or dtype mismatch")
    if (
        type(record.get("step")) is not int
        or int(payload["step"]) != record["step"]
        or record["step"] < 0
    ):
        raise ValueError("Invalid training progress in checkpoint")
    if record.get("sha256") != _checksum(expected, payload):
        raise ValueError("Checkpoint checksum mismatch")
    restored = serialization.from_state_dict(template, payload)

    def restore(x: Any, ref: Any) -> jax.Array:
        if _is_key(ref):
            return jax.random.wrap_key_data(jnp.asarray(x), impl=jax.random.key_impl(ref))
        return jnp.asarray(x)

    return jax.tree.map(restore, restored, template)
