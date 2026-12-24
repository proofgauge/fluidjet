"""fluidjet: CPU-only vectorized D2Q9 Lattice-Boltzmann wind-tunnel CFD simulator."""

from fluidjet.lbm import LBMConfig, LBMSolver
from fluidjet.presets import (
    PRESET_ORDER,
    PRESETS,
    Preset,
    build_config,
    get_preset,
    list_presets,
)
from fluidjet.sim import SimResult, simulate

__version__ = "1.0.0"

__all__ = [
    "PRESETS",
    "PRESET_ORDER",
    "LBMConfig",
    "LBMSolver",
    "Preset",
    "SimResult",
    "__version__",
    "build_config",
    "get_preset",
    "list_presets",
    "simulate",
]
