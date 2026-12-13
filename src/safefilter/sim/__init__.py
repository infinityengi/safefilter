"""Ground-truth racing simulation without an environment dependency."""

from __future__ import annotations

from typing import TYPE_CHECKING

from safefilter.sim.plant import PlantParams, RacingPlant, fiala_lateral_force
from safefilter.sim.sensors import DelayFIFO, RacingSensors

if TYPE_CHECKING:
    from safefilter.sim.racing_env import DynamicFialaVehicleEnv

__all__ = [
    "DelayFIFO",
    "DynamicFialaVehicleEnv",
    "PlantParams",
    "RacingPlant",
    "RacingSensors",
    "fiala_lateral_force",
]


def __getattr__(name: str) -> type[DynamicFialaVehicleEnv]:
    """Load the optional Gymnasium environment only when requested."""
    if name == "DynamicFialaVehicleEnv":
        from safefilter.sim.racing_env import DynamicFialaVehicleEnv

        return DynamicFialaVehicleEnv
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
