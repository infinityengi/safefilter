"""Assemble complete Slurm blocks into the standard benchmark run layout."""

import argparse
import json
import shutil
from collections.abc import Sequence
from pathlib import Path
from tempfile import TemporaryDirectory

from slurm.sweep import load_sweep


def _episode_groups(source: Path, expected: Sequence[int]) -> list[tuple[Path, ...]]:
    wanted = set(expected)
    if not wanted or len(wanted) != len(expected):
        raise ValueError("expected seeds must be nonempty and unique")
    groups: dict[int, tuple[Path, ...]] = {}
    for parquet in sorted(source.glob("block_*/episode_*.parquet")):
        if parquet.name.endswith(".timing.parquet"):
            continue
        manifest = parquet.with_suffix(".manifest.json")
        timing = parquet.with_suffix(".timing.parquet")
        timing_manifest = timing.with_suffix(".manifest.json")
        files = (parquet, manifest, timing, timing_manifest)
        for path in files:
            if not path.is_file():
                raise ValueError(f"episode must have all data and timing artifacts: {path}")
        provenance = json.loads(manifest.read_text(encoding="utf-8"))
        seeds = provenance.get("seeds") if isinstance(provenance, dict) else None
        seed = seeds.get("episode") if isinstance(seeds, dict) else None
        if type(seed) is not int or seed not in wanted:
            raise ValueError(f"episode seed must be in the expected set: {manifest} ({seed})")
        if seed in groups:
            raise ValueError(f"episode seeds must be unique; duplicate seed {seed}: {manifest}")
        if json.loads(timing_manifest.read_text(encoding="utf-8")) != provenance:
            raise ValueError(f"timing and data manifests must match: {parquet}")
        groups[seed] = files
    missing = wanted - groups.keys()
    if missing:
        raise ValueError(
            f"all expected seeds must be present in {source}; missing {sorted(missing)}"
        )
    return [groups[seed] for seed in expected]


def merge_blocks(
    source: Path, destination: Path, variants: Sequence[str], expected_seeds: Sequence[int]
) -> None:
    """Verify every variant before copying episodes and sidecars in sweep seed order."""
    if destination.exists():
        raise FileExistsError(f"merged output must not already exist: {destination}")
    groups = {variant: _episode_groups(source / variant, expected_seeds) for variant in variants}
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".merge_", dir=destination.parent) as tmp:
        staging = Path(tmp) / "merged"
        staging.mkdir()
        for variant, episodes in groups.items():
            path = staging / variant
            path.mkdir()
            suffixes = (".parquet", ".manifest.json", ".timing.parquet", ".timing.manifest.json")
            for index, files in enumerate(episodes):
                for src, suffix in zip(files, suffixes, strict=True):
                    shutil.copyfile(src, path / f"episode_{index:04d}{suffix}")
        staging.rename(destination)


def main() -> None:
    """Merge a completed sweep using the same arguments passed at submission."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path)
    parser.add_argument("experiment")
    parser.add_argument("block_size", type=int)
    parser.add_argument("overrides", nargs="*")
    args = parser.parse_args()
    cfg, variants, blocks = load_sweep(args.experiment, args.block_size, args.overrides)
    seeds = [seed for block in blocks for seed in block.seeds]
    merge_blocks(Path(cfg.output_root) / cfg.experiment.name, args.destination, variants, seeds)


if __name__ == "__main__":
    main()
