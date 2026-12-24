"""Replay an episode seed and resolved configuration with current code.

Trace rows describe the pre-step Frenet state, that step's filter decision,
the final applied input and generated velocity noise at 500 Hz, and the
post-step progress and boundary outcome. Unavailable diagnostics are null.
"""

import argparse
import hashlib
import json
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
from omegaconf import OmegaConf
from run_mc import _run_suite


def _steps(value: str) -> tuple[int, int]:
    try:
        start, stop = map(int, value.split(":"))
        if 0 <= start < stop:
            return start, stop
    except ValueError:
        pass
    raise argparse.ArgumentTypeError("expected START:STOP with 0 <= START < STOP")


def main() -> None:
    """Run the full episode and write the selected zero-based trace rows."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--steps", type=_steps, help="Trace slice START:STOP (exclusive)")
    args = parser.parse_args()
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    seed = manifest.get("seeds", {}).get("episode")
    if type(seed) is not int or seed < 0:
        parser.error("manifest must record a nonnegative integer episode seed")
    resolved = manifest.get("resolved_config")
    if not isinstance(resolved, dict):
        parser.error("manifest must contain a resolved_config object")
    variant = resolved.get("variant")
    track = resolved.get("track_source")
    if not isinstance(variant, str) or not isinstance(track, str) or not track:
        parser.error("manifest must identify the variant and track_source")

    cfg = OmegaConf.create(resolved)
    exp_name = Path(cfg.experiment.name)
    if (
        not exp_name.parts
        or exp_name.is_absolute()
        or ".." in exp_name.parts
        or not variant
        or variant in {".", ".."}
        or Path(variant).name != variant
    ):
        parser.error("experiment name and variant must stay within the output directory")
    if args.out.exists() and (not args.out.is_dir() or any(args.out.iterdir())):
        parser.error("output directory must be new or empty")
    cfg.output_root = str(args.out.resolve())
    cfg.experiment.variants = [variant]
    cfg.experiment.episodes = 1
    if track != "synthetic_circle" and "track_sha256" in resolved:
        with Path(cfg.env.track_csv).open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != resolved["track_sha256"]:
                parser.error("track CSV does not match the recorded SHA-256 digest")
    start, stop = args.steps or (0, cfg.experiment.max_steps)
    if start >= cfg.experiment.max_steps:
        parser.error("trace starts beyond the configured episode budget")

    rows = []

    def capture(row: dict) -> None:
        if start <= row["step"] < stop:
            rows.append(row)

    _run_suite(
        cfg,
        replay_seed=seed,
        replay_track=track,
        # Manifests written before the digest field existed cannot be checked here.
        expected_ensemble_hashes=resolved.get("ensemble_artifacts_sha256"),
        trace_step=capture,
    )
    if not rows:
        parser.error("no steps in the requested slice; the replay ended before START")
    trace = args.out / "replay.parquet"
    table = pa.Table.from_pylist(rows).replace_schema_metadata(
        {b"source_git_sha": str(manifest.get("git_sha", "unknown")).encode()}
    )
    pq.write_table(table, trace, compression="zstd")
    source = manifest.get("git_sha")
    print(f"Wrote {len(rows)} trace steps to {trace} (seed {seed}, source {source})")


if __name__ == "__main__":
    main()
