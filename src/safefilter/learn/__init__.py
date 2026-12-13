"""Offline training utilities; dataset loading and splitting do not need torch."""

from typing import TYPE_CHECKING

from safefilter.learn.dataset import ResidualDataset, load_dataset, split_episodes

if TYPE_CHECKING:
    from safefilter.learn.train import TrainConfig, TrainingResult, train_ensemble

__all__ = [
    "ResidualDataset",
    "TrainConfig",
    "TrainingResult",
    "load_dataset",
    "split_episodes",
    "train_ensemble",
]


def __getattr__(name: str) -> object:
    if name in {"TrainConfig", "TrainingResult", "train_ensemble"}:
        from safefilter.learn import train

        return getattr(train, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
