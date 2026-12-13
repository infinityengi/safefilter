"""Constraint tightening: per-stage margins from each uncertainty source.

Planned modules
---------------
- schedule.py: L0 constant + L1 geometric epsilon_i schedule (M1/M7)
- covariance.py: linearised covariance propagation along the previous plan (L2) (M7)
- latency.py, estimator.py: latency and estimator-covariance margins (M8)
- engine.py: combine sources (quadrature | minkowski) and the certainty gate (L3) (M7)
"""
