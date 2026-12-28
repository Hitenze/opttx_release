"""Graph attention. Veličković et al. (2018), https://arxiv.org/abs/1710.10903."""

from __future__ import annotations

import math
from typing import Any

import jax.numpy as jnp
from flax import linen as nn


def attention_bytes(nodes: int, heads: int, dtype: Any = jnp.float32) -> int:
    """Bytes in a single dense (nodes, nodes, heads) tensor, excluding temporaries."""
    if type(nodes) is not int or type(heads) is not int or min(nodes, heads) < 1:
        raise ValueError("nodes and heads must be positive integers")
    return math.prod((nodes, nodes, heads)) * jnp.dtype(dtype).itemsize


class GATLayer(nn.Module):
    """Attend over nonzero entries of a dense adjacency matrix.

    Concatenation produces num_heads * features channels per node.
    Averaging produces features channels.
    """

    features: int
    num_heads: int = 1
    concat_heads: bool = True
    dropout_rate: float = 0.0
    negative_slope: float = 0.2
    add_self_loops: bool = True
    dtype: Any = None
    param_dtype: Any = jnp.float32

    @nn.compact
    def __call__(self, x: jnp.ndarray, adj: jnp.ndarray, training: bool = False) -> jnp.ndarray:
        if x.ndim != 2 or adj.shape != (x.shape[0], x.shape[0]):
            raise ValueError(
                "Expected features (nodes, features) and square adjacency on the same nodes"
            )
        N = x.shape[0]

        h = nn.Dense(
            self.features * self.num_heads,
            use_bias=False,
            dtype=self.dtype,
            param_dtype=self.param_dtype,
        )(x)
        h = h.reshape(N, self.num_heads, self.features)

        def scores(name):
            vector = self.param(
                name,
                nn.initializers.xavier_uniform(),
                (self.num_heads, self.features),
                self.param_dtype,
            )
            return jnp.sum(h * vector.astype(h.dtype), axis=-1)

        e = scores("attn_src")[:, None, :] + scores("attn_dst")[None, :, :]
        e = nn.leaky_relu(e, negative_slope=self.negative_slope)

        edges = adj != 0
        if self.add_self_loops:
            # A signed diagonal entry must not cancel the added loop.
            edges = edges | jnp.eye(N, dtype=bool)
        edges = edges[:, :, None]
        logits = jnp.where(edges, e, -jnp.inf)
        # Avoid softmax over an all-masked row at an isolated node.
        logits = jnp.where(jnp.any(edges, axis=1, keepdims=True), logits, 0)
        alpha = jnp.where(edges, nn.softmax(logits, axis=1), 0)

        if training and self.dropout_rate > 0:
            alpha = nn.Dropout(rate=self.dropout_rate, deterministic=not training)(alpha)

        out = jnp.einsum("ijh,jhf->ihf", alpha, h)

        if self.concat_heads:
            return out.reshape(N, -1)
        else:
            return out.mean(axis=1)


class GAT(nn.Module):
    """Concatenate hidden attention heads and average output heads for node logits."""

    hidden_features: tuple[tuple[int, int], ...]
    out_features: int
    out_heads: int = 1
    dropout_rate: float = 0.6
    add_self_loops: bool = True
    dtype: Any = None
    param_dtype: Any = jnp.float32

    @nn.compact
    def __call__(self, x: jnp.ndarray, adj: jnp.ndarray, training: bool = False) -> jnp.ndarray:
        if training and self.dropout_rate > 0:
            x = nn.Dropout(rate=self.dropout_rate, deterministic=not training)(x)

        for features, num_heads in self.hidden_features:
            x = GATLayer(
                features=features,
                num_heads=num_heads,
                concat_heads=True,
                dropout_rate=self.dropout_rate if training else 0.0,
                add_self_loops=self.add_self_loops,
                dtype=self.dtype,
                param_dtype=self.param_dtype,
            )(x, adj, training=training)
            x = nn.elu(x)

            if training and self.dropout_rate > 0:
                x = nn.Dropout(rate=self.dropout_rate, deterministic=not training)(x)

        x = GATLayer(
            features=self.out_features,
            num_heads=self.out_heads,
            concat_heads=False,
            dropout_rate=0.0,
            add_self_loops=self.add_self_loops,
            dtype=self.dtype,
            param_dtype=self.param_dtype,
        )(x, adj, training=training)

        return x
