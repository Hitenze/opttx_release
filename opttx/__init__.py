"""Multi-term objectives and matrix-free optimizers for JAX."""

from importlib.metadata import PackageNotFoundError
from importlib.metadata import version as _pkg_version

from .checkpoint import checkpoint_bytes, restore_checkpoint
from .curvature import (
    build_damped_matvec,
    build_efisher_matvec,
    build_ggn_matvec,
    build_hessian_matvec,
)
from .hparams import ScalarOrSchedule, resolve_hparam
from .memory import StateEstimate, estimate_state_bytes
from .objective import Objective
from .optimizers import (
    MUON,
    SGD,
    SOAP,
    AAAccelerator,
    Adam,
    AdamW,
    CGOptimizer,
    CROptimizer,
    CrossBatchNLTGCROptimizer,
    LBFGSOptimizer,
    NLTGCROptimizer,
    OptaxOptimizer,
    Optimizer,
    Shampoo,
    StepStatus,
    TGSAccelerator,
    TGSOptimizer,
)
from .schedules import constant_schedule, warmup_schedule
from .solvers._linear import SolveResult, SolverInfo, SolverStatus
from .solvers.cg import cg_solve
from .solvers.cr import cr_solve
from .solvers.nltgcr import nltgcr_solve_fori
from .solvers.pcg import pcg_solve
from .solvers.tgs import tgs_solve_fori
from .state import TrainState
from .terms import TermSpec

try:
    __version__ = _pkg_version("opttx")
except PackageNotFoundError:  # pragma: no cover - uninstalled source checkout
    __version__ = "0.0.0+unknown"

__all__ = [
    "SolverStatus",
    "SolverInfo",
    "SolveResult",
    # First-order optimizers
    "OptaxOptimizer",
    "Adam",
    "SGD",
    "AdamW",
    "SOAP",
    "Shampoo",
    "MUON",
    # Quasi-Newton optimizers
    "LBFGSOptimizer",
    # Second-order optimizers
    "CGOptimizer",
    "CROptimizer",
    "NLTGCROptimizer",
    "CrossBatchNLTGCROptimizer",
    # First-order accelerated
    "TGSOptimizer",
    "TGSAccelerator",
    "AAAccelerator",
    # Curvature matvecs
    "build_hessian_matvec",
    "build_ggn_matvec",
    "build_efisher_matvec",
    "build_damped_matvec",
    # Solvers
    "cg_solve",
    "pcg_solve",
    "cr_solve",
    "tgs_solve_fori",
    "nltgcr_solve_fori",
    "StateEstimate",
    "estimate_state_bytes",
    "Optimizer",
    "StepStatus",
    "checkpoint_bytes",
    "restore_checkpoint",
    # Core
    "Objective",
    "TermSpec",
    "TrainState",
    # Dynamic hyperparameters
    "ScalarOrSchedule",
    "resolve_hparam",
    "constant_schedule",
    "warmup_schedule",
    "__version__",
]
