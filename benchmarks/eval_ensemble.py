"""Evaluate a trained residual ensemble without Torch.

Run ``uv run --extra bench --extra viz python benchmarks/eval_ensemble.py ENSEMBLE_DIR``.
The training manifest locates the original train/calibration Parquet files and
records their hashes. In that data directory, supply a separate in-distribution
``heldout.parquet`` and the collector's three ``ood_*.parquet`` files, all with
episode IDs disjoint across splits. Use ``--held-out`` to select another file or
``--dataset-dir`` to locate moved data. The collector does not create the held-out split.
Wet data must include ``regime`` and ``friction`` metadata, labelled ``wet`` with
positive friction below the default nominal plant friction. This checks labels,
not independent provenance or correctness of the underlying trajectories.

Output in ENSEMBLE_DIR:

- ``eval.json`` uses fractions, not percentages. ``coverage`` contains ``samples``,
  ``nominal_joint``, ``nominal_marginal``, observed ``joint``, ``target_range``
  (inclusive marginal bounds), and ``by_dimension`` (each with ``observed`` and
  ``within_target``). ``ood_auroc`` maps ``hockenheim``, ``nuerburgring``, and ``wet``
  to AUROC against held-out ID data, using 1 - certainty as the score.
  ``wet_certainty`` contains ``id_mean``, ``wet_mean``, ``relative_drop`` (null if
  the ID mean is zero), and ``passes_target`` (drop strictly over 0.4).
  ``warnings`` lists messages for OOD results below the 0.7 heuristic.
- ``reliability.png`` and ``reliability.svg``: held-out empirical versus nominal
  coverage for a grid of Bonferroni intervals fitted on the original calibration split.

The checkpoint's 95% nominal joint intervals have nominal marginal coverage of
98.33%; the 93.5-96.5% marginal band is the separate milestone evidence target.
"""

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

from safefilter.learn.dataset import ResidualDataset, load_dataset
from safefilter.sim.plant import PlantParams
from safefilter.types import FloatArray
from safefilter.uncertainty import NumpyEnsemble, conformal_scale, interval_coverage, upsi_certainty

_DIMENSIONS = ("v_x", "v_y", "omega")
_OOD_NAMES = ("hockenheim", "nuerburgring", "wet")
_JOINT_LEVEL = 0.95
_MARGINAL_TARGET = (0.935, 0.965)
_BATCH_SIZE = 512


def _validate_wet_metadata(path: Path) -> None:
    import pyarrow.parquet as pq

    required = ("regime", "friction")
    if not set(required).issubset(pq.read_schema(path).names):
        raise ValueError(f"wet data {path} must contain regime and friction metadata")
    table = pq.read_table(path, columns=list(required))
    if any(table[column].null_count for column in required):
        raise ValueError(f"wet data {path} must not contain null metadata")
    try:
        friction = np.asarray(table["friction"].to_numpy(), dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"wet data {path} must have numeric friction") from exc
    if (
        any(label != "wet" for label in table["regime"].to_pylist())
        or not np.isfinite(friction).all()
        or np.any((friction <= 0) | (friction >= PlantParams().friction))
    ):
        raise ValueError(f"wet data {path} must be labelled wet with positive sub-nominal friction")


def auroc(in_distribution: FloatArray, out_of_distribution: FloatArray) -> float:
    """Return the rank AUROC with higher scores indicating OOD and half credit for ties."""
    for scores in (in_distribution, out_of_distribution):
        if scores.ndim != 1 or not scores.size or not np.isfinite(scores).all():
            raise ValueError("each score set must be a nonempty finite vector")
    ordered = np.sort(in_distribution)
    below = np.searchsorted(ordered, out_of_distribution, side="left")
    at_or_below = np.searchsorted(ordered, out_of_distribution, side="right")
    return float((below + at_or_below).mean() / (2 * ordered.size))


def _predict(
    ensemble: NumpyEnsemble, dataset: ResidualDataset
) -> tuple[FloatArray, FloatArray, FloatArray]:
    n = len(dataset.inputs)
    errors, widths, certainty = np.empty((n, 3)), np.empty((n, 3)), np.empty(n)
    for start in range(0, n, _BATCH_SIZE):
        batch = slice(start, start + _BATCH_SIZE)
        inputs = dataset.inputs[batch]
        count = len(inputs)
        if count < _BATCH_SIZE:
            inputs = np.pad(inputs, ((0, _BATCH_SIZE - count), (0, 0)), mode="edge")
        mean, var = ensemble.predict(inputs)
        mean, var = mean[:, :count, :], var[:, :count, :]
        upsi = upsi_certainty(mean, var)
        errors[batch] = dataset.targets[batch] - mean.mean(axis=0)
        # Training fits the exported scale on precision-averaged aleatoric std.
        widths[batch] = np.sqrt(np.diagonal(upsi.aleatoric, axis1=1, axis2=2))
        certainty[batch] = upsi.certainty
    return errors, widths, certainty


def _reliability_plot(
    output: Path,
    calibration_error: FloatArray,
    calibration_width: FloatArray,
    error: FloatArray,
    width: FloatArray,
) -> None:
    from matplotlib.figure import Figure

    levels = np.array([0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.85, 0.9, _JOINT_LEVEL])
    marginal = []
    joint = []
    for level in levels:
        # The checkpoint scale cancels when refitting each interval's multiplier.
        scale = conformal_scale(calibration_error, calibration_width, joint_coverage=float(level))
        hits = np.abs(error) <= width * scale
        marginal.append(hits.mean(axis=0))
        joint.append(hits.all(axis=1).mean())

    figure = Figure(figsize=(6, 4), layout="constrained")
    ax = figure.subplots()
    ax.plot([0, 1], [0, 1], color="0.5", linestyle=":", label="Ideal")
    marginal_levels = 1 - (1 - levels) / len(_DIMENSIONS)
    for name, values, marker in zip(_DIMENSIONS, np.asarray(marginal).T, "os^", strict=True):
        ax.plot(marginal_levels, values, marker=marker, markersize=4, label=name)
    ax.plot(levels, joint, marker="D", markersize=4, linestyle="--", label="Joint")
    ax.set(
        xlabel="Nominal coverage",
        ylabel="Held-out empirical coverage",
        title="Residual ensemble reliability (Bonferroni)",
        xlim=(0, 1.02),
        ylim=(0, 1.02),
    )
    ax.legend(loc="upper left")
    for suffix in ("png", "svg"):
        figure.savefig(output / f"reliability.{suffix}", dpi=180)


def _load_splits(
    ensemble_dir: Path, dataset_dir: Path | None, held_out: Path | None
) -> dict[str, ResidualDataset]:
    manifest = json.loads((ensemble_dir / "manifest.json").read_text(encoding="utf-8"))
    config = manifest["resolved_config"]
    if config["joint_coverage"] != _JOINT_LEVEL:
        raise ValueError("checkpoint must be calibrated at 95% nominal joint coverage")
    data = dataset_dir if dataset_dir is not None else Path(config["dataset_dir"])
    paths = {
        "train": data / "train.parquet",
        "calibration": data / "calibration.parquet",
        "held-out": held_out if held_out is not None else data / "heldout.parquet",
        **{name: data / f"ood_{name}.parquet" for name in _OOD_NAMES},
    }
    datasets: dict[str, ResidualDataset] = {}
    seen: set[int] = set()
    for name, path in paths.items():
        if name in {"train", "calibration"}:
            with path.open("rb") as source:
                digest = hashlib.file_digest(source, "sha256").hexdigest()
            if digest != config["dataset_sha256"][path.name]:
                raise ValueError(f"{path} does not match the training manifest SHA-256")
        dataset = load_dataset(path)
        if name == "wet":
            _validate_wet_metadata(path)
        episodes = set(dataset.episode_ids.tolist())
        if (
            not episodes
            or not np.isfinite(dataset.inputs).all()
            or not np.isfinite(dataset.targets).all()
        ):
            raise ValueError(f"{path} must contain at least one row of finite inputs and targets")
        if not seen.isdisjoint(episodes):
            raise ValueError(f"{name} episodes in {path} must be disjoint from all other splits")
        seen.update(episodes)
        datasets[name] = dataset
    return datasets


def _evaluate(ensemble_dir: Path, dataset_dir: Path | None, held_out: Path | None) -> None:
    splits = _load_splits(ensemble_dir, dataset_dir, held_out)
    ensemble = NumpyEnsemble.from_npz(ensemble_dir / "weights.npz", n_nodes=_BATCH_SIZE)
    error, width, certainty = _predict(ensemble, splits["held-out"])
    calibration_error, calibration_width, _ = _predict(ensemble, splits["calibration"])
    nominal_marginal = 1 - (1 - _JOINT_LEVEL) / len(_DIMENSIONS)
    by_dimension: dict[str, dict[str, float | bool]] = {}
    print(
        f"Bonferroni coverage (nominal: {_JOINT_LEVEL:.1%} joint, {nominal_marginal:.2%} marginal)"
    )
    print("Dimension  Observed  Within 93.5-96.5% target")
    for name, observed in zip(_DIMENSIONS, interval_coverage(error, width), strict=True):
        within_target = bool(_MARGINAL_TARGET[0] <= observed <= _MARGINAL_TARGET[1])
        by_dimension[name] = {"observed": float(observed), "within_target": within_target}
        print(f"{name:<9}  {observed:>8.1%}  {'yes' if within_target else 'no'}")

    ood_auc: dict[str, float] = {}
    ood_mean: dict[str, float] = {}
    warnings = []
    for name in _OOD_NAMES:
        _, _, outside = _predict(ensemble, splits[name])
        ood_mean[name] = float(outside.mean())
        auc = auroc(1 - certainty, 1 - outside)
        ood_auc[name] = auc
        print(f"OOD AUROC ({name}): {auc:.4f}")
        if auc < 0.7:
            warning = f"{name} AUROC {auc:.4f} < 0.7; the spread must not relax constraints."
            warnings.append(warning)
            print(f"WARNING: {warning}", file=sys.stderr)

    id_mean = float(certainty.mean())
    wet_mean = ood_mean["wet"]
    drop = (id_mean - wet_mean) / id_mean if id_mean > 0 else None
    print("Wet certainty drop: " + (f"{drop:.1%}" if drop is not None else "undefined (ID mean 0)"))
    report = {
        "coverage": {
            "samples": len(error),
            "nominal_joint": _JOINT_LEVEL,
            "nominal_marginal": nominal_marginal,
            "joint": float((np.abs(error) <= width).all(axis=1).mean()),
            "target_range": _MARGINAL_TARGET,
            "by_dimension": by_dimension,
        },
        "ood_auroc": ood_auc,
        "wet_certainty": {
            "id_mean": id_mean,
            "wet_mean": wet_mean,
            "relative_drop": drop,
            "passes_target": drop is not None and drop > 0.4,
        },
        "warnings": warnings,
    }
    _reliability_plot(ensemble_dir, calibration_error, calibration_width, error, width)
    (ensemble_dir / "eval.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )


def main() -> None:
    """Parse command-line paths and evaluate the checkpoint."""
    parser = argparse.ArgumentParser(description="Evaluate a NumPy residual ensemble checkpoint.")
    parser.add_argument("ensemble_dir", type=Path)
    parser.add_argument("--dataset-dir", type=Path, help="override the training manifest data path")
    parser.add_argument("--held-out", type=Path, help="override the heldout.parquet input path")
    args = parser.parse_args()
    try:
        _evaluate(args.ensemble_dir, args.dataset_dir, args.held_out)
    except (ValueError, KeyError, OSError, ImportError) as exc:
        parser.exit(1, f"eval_ensemble: {exc}\n")


if __name__ == "__main__":
    main()
