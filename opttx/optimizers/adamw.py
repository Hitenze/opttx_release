"""Adam with decoupled weight decay."""

from __future__ import annotations

from ..hparams import ScalarOrSchedule, reject_negative
from ..objective import Objective
from .adam import _AdamBase


class AdamW(_AdamBase):
    """Decay each parameter by 1 - learning_rate * weight_decay before applying Adam.

    Loshchilov & Hutter (2017), https://arxiv.org/abs/1711.05101.
    """

    DYNAMIC_HPARAMS = frozenset({"learning_rate", "weight_decay"})

    def __init__(
        self,
        objective: Objective,
        learning_rate: ScalarOrSchedule = 1e-3,
        beta1: float = 0.9,
        beta2: float = 0.999,
        eps: float = 1e-8,
        weight_decay: ScalarOrSchedule = 1e-2,
    ):
        super().__init__(objective, learning_rate, beta1, beta2, eps)
        self.weight_decay = reject_negative("weight_decay", weight_decay)
