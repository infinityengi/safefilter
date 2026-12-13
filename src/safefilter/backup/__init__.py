"""Backup supervisor: NOMINAL -> BACKUP_TAIL -> TERMINAL -> STOP state machine.

Planned modules
---------------
- supervisor.py: mode transitions with reason codes and K-solve recovery (M1)
- controllers.py: shifted-plan + feedback, centreline LQR brake, e-stop (M1/M3)
"""
