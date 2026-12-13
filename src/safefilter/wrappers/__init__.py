"""Adapters to external interfaces (optional dependencies imported lazily)."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from safefilter.wrappers.safe_gym import SafeGymWrapper

__all__ = ["SafeGymWrapper"]


def __getattr__(name: str) -> type[SafeGymWrapper]:
    """Load the Gymnasium wrapper only when requested."""
    if name == "SafeGymWrapper":
        from safefilter.wrappers.safe_gym import SafeGymWrapper

        return SafeGymWrapper
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
