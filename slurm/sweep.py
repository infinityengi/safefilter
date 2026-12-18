"""Adapt the serial benchmark to a deterministic variant-by-seed-block array."""

import argparse
import math
import re
import shutil
import sys
from dataclasses import dataclass
from pathlib import Path
from tempfile import mkdtemp
from unittest.mock import patch
from uuid import NAMESPACE_OID, UUID, uuid4, uuid5

import numpy as np
from hydra import compose, initialize_config_dir
from omegaconf import DictConfig, OmegaConf

_ROOT = Path(__file__).resolve().parents[1]
_SAFE_NAME = re.compile(r"[A-Za-z0-9_-]+")


@dataclass(frozen=True)
class SeedBlock:
    """The runner's master seed and the exact episodes expected from it."""

    master: int
    seeds: tuple[int, ...]


def _resolve_suite(cfg: DictConfig) -> tuple[DictConfig, int]:
    """Select one suite from a multi-suite experiment and validate shock config."""
    base_name = cfg.experiment.name
    if not isinstance(base_name, str) or not _SAFE_NAME.fullmatch(base_name):
        raise ValueError("experiment name must be a safe path component")
    suites = cfg.experiment.get("suites")
    if suites is None:
        seed_offset = cfg.experiment.get("seed_offset", 0)
        if type(seed_offset) is not int or seed_offset < 0:
            raise ValueError("seed_offset must be a nonnegative integer")
        return cfg, seed_offset

    selected = cfg.experiment.get("suite")
    if (
        not isinstance(selected, str)
        or selected not in suites
        or not _SAFE_NAME.fullmatch(selected)
    ):
        raise ValueError(
            f"multi-suite experiment {base_name!r} requires experiment.suite=<key>; "
            f"choose from {list(suites)}"
        )
    resolved = OmegaConf.to_container(cfg, resolve=True, throw_on_missing=True)
    assert isinstance(resolved, dict)
    suite = resolved["experiment"]["suites"][selected]
    merged = OmegaConf.merge(
        resolved,
        {"experiment": suite, "env": {"track_csv": suite["track_csv"]}},
        {"experiment": {"name": f"{base_name}/{selected}", "suite": selected}},
    )
    assert isinstance(merged, DictConfig)
    shock = merged.experiment.get("shock")
    if shock is not None and (
        shock.apex_s_m is None
        or not math.isfinite(shock.apex_s_m)
        or shock.apex_s_m < 0
        or shock.patch_length_m is None
        or not math.isfinite(shock.patch_length_m)
        or shock.patch_length_m <= 0
        or shock.friction_ratio is None
        or not 0 < shock.friction_ratio < 1
        or not math.isfinite(shock.gnss_tunnel_s)
        or shock.gnss_tunnel_s <= 0
    ):
        raise ValueError(
            f"experiment.suites.{selected}.shock must specify T3 apex_s_m >= 0, "
            "patch_length_m > 0, 0 < friction_ratio < 1, and positive gnss_tunnel_s"
        )
    seed_offset = merged.experiment.get("seed_offset", 0)
    if type(seed_offset) is not int or seed_offset < 0:
        raise ValueError("seed_offset must be a nonnegative integer")
    OmegaConf.set_struct(merged, False)
    del merged.experiment["suites"]
    merged.experiment.seed_offset = 0
    return merged, seed_offset


def load_sweep(
    experiment: str, block_size: int, overrides: list[str]
) -> tuple[DictConfig, list[str], list[SeedBlock]]:
    """Compose the experiment, retaining its variant order for zero-based task IDs."""
    with initialize_config_dir(config_dir=str(_ROOT / "configs"), version_base="1.3"):
        cfg = compose(config_name="config", overrides=[f"experiment={experiment}", *overrides])
    cfg, seed_offset = _resolve_suite(cfg)
    total = cfg.experiment.episodes
    master = cfg.experiment.master_seed
    variants = list(cfg.experiment.variants)
    if type(total) is not int or total < 1 or block_size < 1:
        raise ValueError("episodes and block size must be positive integers")
    if type(master) is not int or master < 0:
        raise ValueError("master seed must be a nonnegative integer")
    if not all(isinstance(name, str) and _SAFE_NAME.fullmatch(name) for name in variants):
        raise ValueError("experiment variants must be safe path components")
    if not variants or len(set(variants)) != len(variants):
        raise ValueError("experiment variants must be nonempty and unique")

    blocks = []
    for index, start in enumerate(range(0, total, block_size)):
        # run_mc takes an integer master, not a seed list or offset.
        spawn_key = (index,) if seed_offset == 0 else (seed_offset, index)
        seq = np.random.SeedSequence(master, spawn_key=spawn_key)
        block_master = int(seq.generate_state(1, dtype=np.uint64)[0])
        children = np.random.SeedSequence(block_master).spawn(min(block_size, total - start))
        seeds = tuple(int(child.generate_state(1, dtype=np.uint64)[0]) for child in children)
        blocks.append(SeedBlock(block_master, seeds))
    return cfg, variants, blocks


def _run(task: str, cfg: DictConfig, variants: list[str], blocks: list[SeedBlock]) -> None:
    if re.fullmatch(r"[0-9]+_[0-9]+", task) is None:
        raise ValueError("task must have the form ARRAY_JOB_ID_ARRAY_TASK_ID")
    variant_index, block_index = divmod(int(task.split("_")[1]), len(blocks))
    if variant_index >= len(variants):
        raise ValueError(f"array task index must be below {len(variants) * len(blocks)}")
    variant, block = variants[variant_index], blocks[block_index]
    experiment = cfg.experiment.name
    target = Path(cfg.output_root) / experiment / variant / f"block_{block_index}"
    if target.exists():
        raise FileExistsError(f"block output must not already exist: {target}")
    target.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(mkdtemp(prefix=f".{target.name}_{task}_", dir=target.parent))

    sys.path.insert(0, str(_ROOT / "benchmarks"))
    import run_mc

    from safefilter.solvers import acados_racing_backend

    def solver_uuid() -> UUID:
        return uuid5(NAMESPACE_OID, f"slurm_{task}_{uuid4()}")

    cfg.output_root = str(staging.resolve())
    cfg.experiment.variants = [variant]
    cfg.experiment.episodes = len(block.seeds)
    cfg.experiment.master_seed = block.master
    with patch.object(acados_racing_backend, "uuid4", solver_uuid):
        run_mc.main(cfg)

    (staging / experiment / variant).rename(target)
    shutil.rmtree(staging)


def main() -> None:
    """Print the array size or run one task from the same experiment arguments."""
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for command in ("count", "run"):
        sub = commands.add_parser(command)
        if command == "run":
            sub.add_argument("task")
        sub.add_argument("experiment")
        sub.add_argument("block_size", type=int)
        sub.add_argument("overrides", nargs="*")
    args = parser.parse_args()
    cfg, variants, blocks = load_sweep(args.experiment, args.block_size, args.overrides)
    if args.command == "count":
        print(len(variants) * len(blocks))
    else:
        _run(args.task, cfg, variants, blocks)


if __name__ == "__main__":
    main()
