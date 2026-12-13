"""Constraint sets: box/half-space/track-corridor/obstacle constraints and terminal sets.

Planned modules
---------------
- box.py, halfspace.py: generic constraints with gradients for tightening (M1)
- track.py: Frenet corridor |n| <= w(s) - margin (M2)
- terminal.py: standstill / cornering-corridor terminal sets + sampled invariance check (M1, M3)
"""
