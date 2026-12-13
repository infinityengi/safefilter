"""Constraint sets: box/half-space/track-corridor/obstacle constraints and terminal sets.

Planned modules
---------------
- halfspace.py: generic constraints with gradients for tightening
- terminal.py: steady-cornering terminal sets
"""

from safefilter.constraints.box import BoxConstraints
from safefilter.constraints.corridor import LowSpeedTerminalSet, TrackCorridor
from safefilter.constraints.terminal import BoxTerminalSet, StandstillTerminalSet

__all__ = [
    "BoxConstraints",
    "BoxTerminalSet",
    "LowSpeedTerminalSet",
    "StandstillTerminalSet",
    "TrackCorridor",
]
