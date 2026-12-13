"""Torch residual member and the shared PETS log-variance bounds."""

import torch
from torch import Tensor, nn
from torch.nn.functional import softplus

_MIN_LOGVAR = -10.0
_MAX_LOGVAR = 0.5


class _ResidualMember:
    def __init__(self, seed: int) -> None:
        with torch.random.fork_rng(devices=[]):
            torch.set_rng_state(torch.Generator(device="cpu").manual_seed(seed).get_state())
            self.layers = (
                nn.Linear(5, 64, device="cpu", dtype=torch.float64),
                nn.Linear(64, 64, device="cpu", dtype=torch.float64),
                nn.Linear(64, 6, device="cpu", dtype=torch.float64),
            )
        first, second, head = self.layers
        self.network = nn.Sequential(first, nn.SiLU(), second, nn.SiLU(), head)

    def __call__(self, inputs: Tensor) -> tuple[Tensor, Tensor]:
        head: Tensor = self.network(inputs)
        mean = head[:, :3]
        upper = _MAX_LOGVAR - softplus(_MAX_LOGVAR - head[:, 3:])
        logvar = _MIN_LOGVAR + softplus(upper - _MIN_LOGVAR)
        return mean, logvar
