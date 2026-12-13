"""Uncertainty models evaluated at runtime with NumPy only (no torch in the control loop).

Planned modules
---------------
- ensemble.py: stacked-weight NumPy inference of the residual PE (M6)
- upsi.py: precision averaging, Kalman-gain certainty tr(G)/n (M6, M7)
- calibration.py: split-conformal scaling, isotonic, coverage/ECE metrics (M6)
"""
