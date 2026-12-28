"""Working vectors and bounded histories for subspace methods."""

from typing import NamedTuple

import jax
import jax.numpy as jnp
from jax.flatten_util import ravel_pytree

from ._linear import _scaled_dot


def vector_norm(x):
    return _scaled_dot(x, x).norm()


def inexact_tree(params):
    """Convert leaves to arrays. Integers would truncate every update."""
    params = jax.tree.map(jnp.asarray, params)
    if not all(jnp.issubdtype(p.dtype, jnp.inexact) for p in jax.tree.leaves(params)):
        raise TypeError("Subspace solvers require inexact leaf dtypes")
    return params


def subspace_layout(params):
    """Pack history in at least float32 and restore the parameter leaf dtypes."""
    flat, unravel = ravel_pytree(params)
    param_dtype = flat.dtype
    dtype = jnp.result_type(param_dtype, jnp.float32)

    def pack(tree):
        return ravel_pytree(tree)[0].astype(dtype)

    def unpack(vector):
        return unravel(vector.astype(param_dtype))

    return flat.astype(dtype), pack, unpack


def push_row(rows, count, value):
    """Append in chronological order, dropping the oldest row when full."""
    capacity = rows.shape[0]
    shifted = jnp.where(count >= capacity, jnp.roll(rows, -1, axis=0), rows)
    return shifted.at[jnp.minimum(count, capacity - 1)].set(value)


class Basis(NamedTuple):
    """Directions paired with orthonormal images and bounds on their growth."""

    directions: jax.Array
    images: jax.Array
    bounds: jax.Array
    valid: jax.Array
    used: jax.Array

    @classmethod
    def empty(cls, vector, capacity):
        shape = (capacity, vector.size)
        return cls(
            jnp.zeros(shape, vector.dtype),
            jnp.zeros(shape, vector.dtype),
            jnp.zeros(capacity, vector.dtype),
            jnp.zeros(capacity, bool),
            jnp.int32(0),
        )

    @property
    def capacity(self) -> int:
        return self.valid.size

    @property
    def eps(self) -> float:
        return 1e-20 if self.images.dtype == jnp.float32 else 1e-30

    def coefficients(self, residual):
        dots = jnp.sum(self.images * residual[None, :], axis=1)
        return jnp.where(self.valid, dots, 0.0)

    def orthogonalize(self, direction, image, *, skip_oldest=False):
        """Apply each Gram–Schmidt coefficient to both vectors and the growth bound."""
        mask = self.valid
        if skip_oldest:
            mask = mask.at[0].set(mask[0] & (self.used < self.capacity))

        def subtract(i, carry):
            p, ap, bound = carry
            coeff = jnp.where(mask[i], jnp.dot(ap, self.images[i]), 0.0)
            return (
                p - coeff * self.directions[i],
                ap - coeff * self.images[i],
                bound + jnp.abs(coeff) * self.bounds[i],
            )

        initial = (direction, image, jnp.max(jnp.abs(direction)))
        return jax.lax.fori_loop(0, self.capacity, subtract, initial)

    def append(self, direction, image, bound):
        return Basis(
            push_row(self.directions, self.used, direction),
            push_row(self.images, self.used, image),
            push_row(self.bounds, self.used, bound),
            push_row(self.valid, self.used, True),
            jnp.minimum(self.used + 1, self.capacity),
        )
