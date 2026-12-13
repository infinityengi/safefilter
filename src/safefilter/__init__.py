"""safefilter: uncertainty-aware predictive safety filter.

Wraps any planner and minimally modifies its proposed input so that hard state and
input constraints hold despite model error, loop latency and state-estimation
uncertainty.
"""

from safefilter.config import FilterConfig
from safefilter.filter import SafetyFilter
from safefilter.types import FilterMode, FilterResult, ReasonCode

__version__ = "0.0.1"

__all__ = [
    "FilterConfig",
    "FilterMode",
    "FilterResult",
    "ReasonCode",
    "SafetyFilter",
    "__version__",
]
