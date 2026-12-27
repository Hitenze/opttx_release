"""Truncated Gram–Schmidt mixing for base optimizer proposals."""

from __future__ import annotations

import jax
import jax.numpy as jnp

from ..hparams import ScalarOrSchedule, positive_int, static_bool, static_real
from ..solvers._subspace import Basis
from ..solvers.tgs import tgs_correction, tgs_pair
from .base import Accelerator, BaseOptimizer


class TGSAccelerator(Accelerator):
    """Mix successive base proposals using their negative gradients.

    The first proposal seeds the history. On later steps, learning_rate
    scales the residual after projection. With ensure_descent, an uphill
    correction triggers a retry of the base proposal and a history reset.
    """

    _history_key = "accelerator"

    def __init__(
        self,
        base_optimizer: BaseOptimizer,
        learning_rate: ScalarOrSchedule,
        mem_size: int = 5,
        safeguard: float = 1e3,
        reversed: bool = False,
        *,
        ensure_descent: bool = False,
    ):
        self._configure(base_optimizer, learning_rate, ensure_descent)
        self.mem_size = positive_int("mem_size", mem_size)
        self.safeguard = static_real("safeguard", safeguard, positive=True)
        self.reversed = static_bool("reversed", reversed)

    def _empty_history(self, params):
        history = super()._empty_history(params)
        history["xrec"] = jnp.zeros(self.mem_size, history["DX_flat"].dtype)
        return history

    def _mix(self, x, residual, learning_rate, history):
        basis = Basis(
            history["DX_flat"],
            history["DF_flat"],
            history["xrec"],
            history["valid_mask"],
            history["m"],
        )
        pair = tgs_pair(
            basis,
            x - history["x_old_vec"],
            residual - history["f_old_vec"],
            safeguard=self.safeguard,
            reversed=self.reversed,
        )
        updated = jax.lax.cond(
            pair.restart,
            lambda _: Basis.empty(x, self.mem_size),
            lambda _: pair.append_to(basis, self.reversed),
            None,
        )
        correction, remainder = tgs_correction(updated, residual)
        return x + correction + learning_rate * remainder, dict(
            history,
            DX_flat=updated.directions,
            DF_flat=updated.images,
            xrec=updated.bounds,
            valid_mask=updated.valid,
            m=updated.used,
        )
