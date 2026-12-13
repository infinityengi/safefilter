"""Backup supervisor: NOMINAL -> BACKUP_TAIL -> TERMINAL -> STOP state machine.

Planned modules
---------------
- controllers.py: shifted-plan + feedback, centreline LQR brake, e-stop (M1/M3)
"""

from safefilter.backup.supervisor import BackupSupervisor

__all__ = ["BackupSupervisor"]
