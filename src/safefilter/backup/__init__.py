"""Backup supervisor: NOMINAL -> BACKUP_TAIL -> TERMINAL -> STOP state machine.

Planned modules
---------------
- controllers.py: shifted-plan + feedback and e-stop (M1/M3)
"""

from safefilter.backup.centreline_brake import CentrelineBrake
from safefilter.backup.pendulum_lqr import PENDULUM_TERMINAL_SET, PendulumLQR
from safefilter.backup.supervisor import BackupSupervisor

__all__ = ["PENDULUM_TERMINAL_SET", "BackupSupervisor", "CentrelineBrake", "PendulumLQR"]
