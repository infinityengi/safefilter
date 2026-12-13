"""Constraint sets: box/half-space/track-corridor/obstacle constraints and terminal sets.

Planned modules
---------------
- halfspace.py: generic constraints with gradients for tightening
- track.py: Frenet corridor |n| <= w(s) - margin (M2)
- terminal.py: cornering-corridor terminal sets (M3)
"""

from safefilter.constraints.box import BoxConstraints
from safefilter.constraints.terminal import StandstillTerminalSet

__all__ = ["BoxConstraints", "StandstillTerminalSet"]
