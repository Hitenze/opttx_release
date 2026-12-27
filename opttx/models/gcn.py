"""Graph convolutions. Kipf & Welling (2017), https://arxiv.org/abs/1609.02907."""

from __future__ import annotations

from typing import Any, Callable, Optional

import jax.numpy as jnp
from flax import linen as nn


def normalize_adjacency(adj: jnp.ndarray, add_self_loops: bool = True) -> jnp.ndarray:
    """Return D^(-1/2) A D^(-1/2), optionally adding self-loops before normalization."""
    if adj.ndim != 2 or adj.shape[0] != adj.shape[1]:
        raise ValueError("Expected a square adjacency matrix")
    adj = jnp.asarray(adj, dtype=jnp.result_type(adj, jnp.float32))
    if add_self_loops:
        adj = adj + jnp.eye(adj.shape[0], dtype=adj.dtype)

    deg = adj.sum(axis=1)
    # Keep the inverse square root finite even on the masked branch.
    deg_inv_sqrt = jnp.where(deg > 0, jnp.where(deg > 0, deg, 1.0) ** -0.5, 0.0)

    return deg_inv_sqrt[:, None] * adj * deg_inv_sqrt[None, :]


class GCNLayer(nn.Module):
    """Project node features, aggregate neighbors and apply an optional activation."""

    features: int
    use_bias: bool = True
    activation: Optional[Callable] = nn.relu
    add_self_loops: bool = True
    normalize: bool = True
    dtype: Any = None
    param_dtype: Any = jnp.float32

    @nn.compact
    def __call__(self, x: jnp.ndarray, adj: jnp.ndarray) -> jnp.ndarray:
        if x.ndim != 2 or adj.shape != (x.shape[0], x.shape[0]):
            raise ValueError(
                "Expected features (nodes, features) and square adjacency on the same nodes"
            )
        if self.normalize:
            adj_norm = normalize_adjacency(adj, add_self_loops=self.add_self_loops)
        elif self.add_self_loops:
            adj_norm = adj + jnp.eye(adj.shape[0], dtype=adj.dtype)
        else:
            adj_norm = adj

        x = nn.Dense(
            self.features, use_bias=self.use_bias, dtype=self.dtype, param_dtype=self.param_dtype
        )(x)

        x = adj_norm.astype(x.dtype) @ x

        if self.activation is not None:
            x = self.activation(x)

        return x


class GCN(nn.Module):
    """Stack graph convolutions and return one row of logits per node."""

    hidden_features: tuple[int, ...]
    out_features: int
    dropout_rate: float = 0.5
    add_self_loops: bool = True
    normalize: bool = True
    dtype: Any = None
    param_dtype: Any = jnp.float32

    @nn.compact
    def __call__(self, x: jnp.ndarray, adj: jnp.ndarray, training: bool = False) -> jnp.ndarray:
        for features in self.hidden_features:
            x = GCNLayer(
                features=features,
                add_self_loops=self.add_self_loops,
                normalize=self.normalize,
                dtype=self.dtype,
                param_dtype=self.param_dtype,
            )(x, adj)
            if training and self.dropout_rate > 0:
                x = nn.Dropout(rate=self.dropout_rate, deterministic=not training)(x)

        x = GCNLayer(
            features=self.out_features,
            activation=None,
            add_self_loops=self.add_self_loops,
            normalize=self.normalize,
            dtype=self.dtype,
            param_dtype=self.param_dtype,
        )(x, adj)

        return x
