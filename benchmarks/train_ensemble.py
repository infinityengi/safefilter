"""Fit a residual ensemble from the collected train and calibration Parquet files."""

import csv
import hashlib
from importlib.metadata import version
from pathlib import Path

import hydra
from hydra.utils import to_absolute_path
from omegaconf import DictConfig, OmegaConf

from safefilter.learn import TrainConfig, load_dataset, train_ensemble
from safefilter.logging import RunManifest


def _sha256(path: Path) -> str:
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


@hydra.main(version_base="1.3", config_path="../configs/ensemble", config_name="train")
def main(cfg: DictConfig) -> None:
    """Train and write weights, their hash, provenance and the loss curve."""
    if not cfg.name or cfg.name in {".", ".."} or Path(cfg.name).name != cfg.name:
        raise ValueError("name must be a single run directory name")
    data = Path(to_absolute_path(cfg.dataset_dir))
    train_path, calibration_path = data / "train.parquet", data / "calibration.parquet"
    config = TrainConfig(
        epochs=cfg.epochs,
        batch_size=cfg.batch_size,
        learning_rate=cfg.learning_rate,
        weight_decay=cfg.weight_decay,
        beta=cfg.beta,
        seed=cfg.seed,
        joint_coverage=cfg.joint_coverage,
    )
    dataset_hashes = {path.name: _sha256(path) for path in (train_path, calibration_path)}
    result = train_ensemble(load_dataset(train_path), load_dataset(calibration_path), config)
    output = Path(to_absolute_path(cfg.output_dir)) / cfg.name
    output.mkdir(parents=True, exist_ok=True)
    weights = output / "weights.npz"
    result.export(weights)
    weights.with_suffix(".sha256").write_text(_sha256(weights) + "\n", encoding="utf-8")
    with (output / "curve.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("epoch", "train_loss"))
        writer.writerows(enumerate(result.train_loss, start=1))

    resolved = OmegaConf.to_container(cfg, resolve=True)
    assert isinstance(resolved, dict)
    resolved["dataset_sha256"] = dataset_hashes
    resolved["versions"] = {package: version(package) for package in ("torch", "numpy", "pyarrow")}
    RunManifest.capture(
        Path(__file__).resolve().parents[1],
        resolved,
        {"training": config.seed, "members": result.member_seeds},
    ).write(output / "manifest.json")


if __name__ == "__main__":
    main()
