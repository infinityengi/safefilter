"""Train, calibrate and export the offline residual ensemble."""

import logging
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import torch
from torch import Tensor
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR

from safefilter.learn.dataset import ResidualDataset
from safefilter.learn.ensemble import _MAX_LOGVAR, _MIN_LOGVAR, _ResidualMember
from safefilter.types import FloatArray
from safefilter.uncertainty.calibration import conformal_scale

_N_MEMBERS = 5
_LOGGER = logging.getLogger(__name__)


@dataclass(frozen=True)
class TrainConfig:
    """CPU training settings; set beta to 0.5 for the beta-NLL ablation."""

    epochs: int = 80
    batch_size: int = 256
    learning_rate: float = 1e-3
    weight_decay: float = 1e-4
    beta: float = 0.0
    seed: int = 0
    joint_coverage: float = 0.95

    def __post_init__(self) -> None:
        if self.epochs < 1 or self.batch_size < 1 or self.seed < 0:
            raise ValueError("epochs and batch_size must be positive, and seed must be nonnegative")
        if not np.isfinite(self.learning_rate) or self.learning_rate <= 0:
            raise ValueError("learning_rate must be finite and positive")
        if not np.isfinite(self.weight_decay) or self.weight_decay < 0:
            raise ValueError("weight_decay must be finite and nonnegative")
        if not 0 <= self.beta <= 1 or not 0 < self.joint_coverage < 1:
            raise ValueError("beta must be in [0, 1] and joint_coverage must be in (0, 1)")


@dataclass(frozen=True)
class TrainingResult:
    """Fitted CPU members, training-only normalization, calibration and epoch losses."""

    _members: tuple[_ResidualMember, ...]
    input_mean: FloatArray
    input_std: FloatArray
    output_mean: FloatArray
    output_std: FloatArray
    calibration_scale: FloatArray
    train_loss: tuple[float, ...]
    member_seeds: tuple[int, ...]

    def predict(
        self, inputs: FloatArray, *, calibrated: bool = True
    ) -> tuple[FloatArray, FloatArray]:
        """Return Torch member means and variances (5, N, 3) in physical units."""
        x = _tensor((inputs - self.input_mean) / self.input_std)
        with torch.no_grad():
            predictions = [member(x) for member in self._members]
            means, logvars = zip(*predictions, strict=True)
            mean = np.asarray(torch.stack(means).numpy(), dtype=np.float64)
            variance = np.asarray(torch.stack(logvars).exp().numpy(), dtype=np.float64)
        std = self.output_std * self.calibration_scale if calibrated else self.output_std
        return mean * self.output_std + self.output_mean, variance * np.square(std)

    def export(self, path: str | Path) -> None:
        """Write the stacked, calibrated M6 NumPy runtime checkpoint without pickle."""
        weights = [
            np.stack([member.layers[i].weight.detach().numpy().T for member in self._members])
            for i in range(3)
        ]
        biases = [
            np.stack([member.layers[i].bias.detach().numpy() for member in self._members])
            for i in range(3)
        ]
        np.savez(
            path,
            input_mean=self.input_mean,
            input_std=self.input_std,
            output_mean=self.output_mean,
            output_std=self.output_std,
            min_logvar=np.full(3, _MIN_LOGVAR),
            max_logvar=np.full(3, _MAX_LOGVAR),
            calibration_scale=self.calibration_scale,
            weight_0=weights[0],
            weight_1=weights[1],
            weight_2=weights[2],
            bias_0=biases[0],
            bias_1=biases[1],
            bias_2=biases[2],
        )


def _tensor(values: FloatArray) -> Tensor:
    return torch.as_tensor(values, dtype=torch.float64, device="cpu")


def _check_split(split: ResidualDataset, name: str) -> None:
    n = len(split.inputs)
    if not n or (
        split.inputs.shape != (n, 5)
        or split.targets.shape != (n, 3)
        or split.episode_ids.shape != (n,)
    ):
        raise ValueError(f"{name} must contain nonempty inputs (N, 5), targets (N, 3) and IDs (N,)")
    if not np.all(np.isfinite(split.inputs)) or not np.all(np.isfinite(split.targets)):
        raise ValueError(f"{name} inputs and targets must be finite")


def _fit(
    members: tuple[_ResidualMember, ...],
    member_seeds: tuple[int, ...],
    inputs: Tensor,
    targets: Tensor,
    config: TrainConfig,
) -> tuple[float, ...]:
    generators = [torch.Generator(device="cpu").manual_seed(seed) for seed in member_seeds]
    optimizers = [
        AdamW(
            member.network.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay
        )
        for member in members
    ]
    schedulers = [CosineAnnealingLR(optimizer, T_max=config.epochs) for optimizer in optimizers]
    losses: list[float] = []
    n = len(inputs)
    for epoch in range(1, config.epochs + 1):
        total = 0.0
        for member, generator, optimizer, scheduler in zip(
            members, generators, optimizers, schedulers, strict=True
        ):
            order = torch.randperm(n, generator=generator, device="cpu")
            for batch in torch.split(order, config.batch_size):
                optimizer.zero_grad(set_to_none=True)
                mean, logvar = member(inputs[batch])
                nll = 0.5 * ((mean - targets[batch]).square() * (-logvar).exp() + logvar)
                if config.beta:
                    nll = nll * (config.beta * logvar.detach()).exp()
                loss = nll.mean()
                torch.autograd.backward(loss)
                optimizer.step()
                total += float(loss.item()) * len(batch)
            scheduler.step()
        epoch_loss = total / (len(members) * n)
        if not np.isfinite(epoch_loss):
            raise FloatingPointError(f"training loss must be finite (epoch {epoch})")
        losses.append(epoch_loss)
        if epoch == 1 or epoch == config.epochs or epoch % 10 == 0:
            _LOGGER.info("Epoch %d/%d: training loss %.6f", epoch, config.epochs, epoch_loss)
    return tuple(losses)


def train_ensemble(
    train: ResidualDataset, calibration: ResidualDataset, config: TrainConfig = TrainConfig()
) -> TrainingResult:
    """Train on all training rows per member and calibrate on disjoint episodes."""
    _check_split(train, "train")
    _check_split(calibration, "calibration")
    if np.intersect1d(train.episode_ids, calibration.episode_ids).size:
        raise ValueError("train and calibration episodes must be disjoint")
    torch.set_num_threads(1)
    seed_sequence = np.random.SeedSequence(config.seed)
    seeds = tuple(map(int, seed_sequence.generate_state(_N_MEMBERS, np.uint64)))
    members = tuple(_ResidualMember(seed) for seed in seeds)
    input_mean, input_std = train.inputs.mean(axis=0), train.inputs.std(axis=0)
    output_mean, output_std = train.targets.mean(axis=0), train.targets.std(axis=0)
    # A constant column is centered but not rescaled.
    input_std[input_std == 0] = 1.0
    output_std[output_std == 0] = 1.0
    losses = _fit(
        members,
        seeds,
        _tensor((train.inputs - input_mean) / input_std),
        _tensor((train.targets - output_mean) / output_std),
        config,
    )
    result = TrainingResult(
        members, input_mean, input_std, output_mean, output_std, np.ones(3), losses, seeds
    )
    means, variances = result.predict(calibration.inputs, calibrated=False)
    # Match the runtime precision average without including member disagreement.
    minimum = variances.min(axis=0)
    std = np.sqrt(minimum / (minimum / variances).mean(axis=0))
    scale = conformal_scale(
        calibration.targets - means.mean(axis=0), std, joint_coverage=config.joint_coverage
    )
    # A positive floor keeps a zero-score interval compatible with runtime variances.
    return replace(result, calibration_scale=np.maximum(scale, np.finfo(np.float64).eps))
