"""Uncertainty models evaluated at runtime with NumPy only (no torch in the control loop).

Modules
-------
- ensemble_numpy.py: stacked-weight NumPy inference of the residual PE (M6)
- certainty.py: precision averaging, Kalman-gain certainty tr(G)/n (M6, M7)
- calibration.py: split-conformal scaling, isotonic, coverage/ECE metrics (M6)
"""

from safefilter.uncertainty.calibration import (
    IsotonicCalibration,
    conformal_scale,
    expected_calibration_error,
    interval_coverage,
)
from safefilter.uncertainty.certainty import UPSiResult, upsi_certainty
from safefilter.uncertainty.ensemble_numpy import NumpyEnsemble

__all__ = [
    "IsotonicCalibration",
    "NumpyEnsemble",
    "UPSiResult",
    "conformal_scale",
    "expected_calibration_error",
    "interval_coverage",
    "upsi_certainty",
]
