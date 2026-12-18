import json
from pathlib import Path

import numpy as np
import pytest

pytestmark = pytest.mark.bench


@pytest.fixture
def blocks(tmp_path: Path) -> Path:
    import pyarrow as pa
    import pyarrow.parquet as pq

    source = tmp_path / "final"
    for variant in ("baseline", "filter"):
        for index, seed in enumerate((73, 42)):
            path = source / variant / f"block_{index}"
            path.mkdir(parents=True)
            for name in ("episode_0000", "episode_0000.timing"):
                pq.write_table(pa.table({"step": [index]}), path / f"{name}.parquet")
                (path / f"{name}.manifest.json").write_text(
                    json.dumps({"seeds": {"episode": seed}}), encoding="utf-8"
                )
    return source


@pytest.fixture(autouse=True)
def _slurm_import_path(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2]))


def test_merge_keeps_episode_and_timing_artifacts_in_seed_order(blocks: Path) -> None:
    from slurm.merge_blocks import merge_blocks

    dest = blocks.with_name("merged")
    merge_blocks(blocks, dest, ["baseline", "filter"], [42, 73])
    suffixes = (".parquet", ".manifest.json", ".timing.parquet", ".timing.manifest.json")
    for variant in ("baseline", "filter"):
        for source_index, dest_index in ((1, 0), (0, 1)):
            for suffix in suffixes:
                original = blocks / variant / f"block_{source_index}" / f"episode_0000{suffix}"
                merged = dest / variant / f"episode_{dest_index:04d}{suffix}"
                assert merged.read_bytes() == original.read_bytes()


def test_merge_refuses_missing_seed_without_publishing(blocks: Path) -> None:
    from slurm.merge_blocks import merge_blocks

    dest = blocks.with_name("merged")
    (blocks / "filter/block_1/episode_0000.parquet").unlink()
    with pytest.raises(ValueError, match=r"must.*missing.*42"):
        merge_blocks(blocks, dest, ["baseline", "filter"], [73, 42])
    assert not dest.exists()


def test_merge_refuses_duplicate_seed_without_publishing(blocks: Path) -> None:
    from slurm.merge_blocks import merge_blocks

    dest = blocks.with_name("merged")
    manifest = blocks / "filter/block_1/episode_0000.manifest.json"
    manifest.write_text(json.dumps({"seeds": {"episode": 73}}), encoding="utf-8")
    with pytest.raises(ValueError, match=r"must.*duplicate.*73"):
        merge_blocks(blocks, dest, ["baseline", "filter"], [73, 42])
    assert not dest.exists()


def test_sweep_seed_blocks_are_repeatable_and_keep_partial_tail() -> None:
    from slurm.sweep import load_sweep

    _, variants, blocks = load_sweep("smoke", 2, ["experiment.episodes=5"])
    _, _, repeated = load_sweep("smoke", 2, ["experiment.episodes=5"])
    assert len(variants) == 2
    assert blocks == repeated
    assert [len(block.seeds) for block in blocks] == [2, 2, 1]
    assert len({seed for block in blocks for seed in block.seeds}) == 5
    for block in blocks:
        children = np.random.SeedSequence(block.master).spawn(len(block.seeds))
        assert block.seeds == tuple(
            int(child.generate_state(1, dtype=np.uint64)[0]) for child in children
        )


def test_sweep_requires_suite_selection_for_multisuites() -> None:
    from slurm.sweep import load_sweep

    with pytest.raises(ValueError, match=r"experiment\.suite"):
        load_sweep("final", 10, [])


def test_sweep_resolves_final_suites_with_expected_seed_streams() -> None:
    from slurm.sweep import load_sweep

    cfg, variants, sp_blocks = load_sweep("final", 10, ["experiment.suite=spielberg"])
    assert cfg.experiment.name == "final/spielberg"
    assert len(variants) == 13
    assert len(sp_blocks) == 5
    assert "suites" not in cfg.experiment
    assert cfg.experiment.seed_offset == 0
    assert cfg.env.track_csv == "data/tracks/Spielberg.csv"

    _, _, hock_blocks = load_sweep("final", 10, ["experiment.suite=hockenheim"])
    _, _, shock_blocks = load_sweep("final", 10, ["experiment.suite=shock"])
    _, cov_variants, cov_blocks = load_sweep(
        "final", 10, ["experiment.suite=covariance_misscaling"]
    )

    sp_seeds = [seed for block in sp_blocks for seed in block.seeds]
    hock_seeds = [seed for block in hock_blocks for seed in block.seeds]
    shock_seeds = [seed for block in shock_blocks for seed in block.seeds]
    cov_seeds = [seed for block in cov_blocks for seed in block.seeds]

    assert len(sp_seeds) == 50
    assert len(hock_seeds) == 50
    assert len(shock_seeds) == 30
    assert set(sp_seeds).isdisjoint(hock_seeds)
    assert set(sp_seeds).isdisjoint(shock_seeds)
    assert set(hock_seeds).isdisjoint(shock_seeds)
    assert cov_variants == ["M_full_quad_cov_half", "M_full_quad", "M_full_quad_cov_double"]
    assert cov_seeds == sp_seeds


def test_sweep_run_publishes_nested_suite_blocks_cleanly(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import sys

    from slurm.sweep import _run, load_sweep

    cfg, variants, blocks = load_sweep(
        "final", 10, ["experiment.suite=spielberg", f"output_root={tmp_path}"]
    )

    class _FakeRunMc:
        @staticmethod
        def main(run_cfg: object) -> None:
            from omegaconf import DictConfig

            assert isinstance(run_cfg, DictConfig)
            out = (
                Path(run_cfg.output_root) / run_cfg.experiment.name / run_cfg.experiment.variants[0]
            )
            out.mkdir(parents=True, exist_ok=True)
            (out / "episode_0000.parquet").write_bytes(b"ok")

    monkeypatch.setitem(sys.modules, "run_mc", _FakeRunMc)
    _run("999_0", cfg, variants, blocks)
    variant_dir = tmp_path / "final/spielberg" / variants[0]
    assert (variant_dir / "block_0/episode_0000.parquet").is_file()
    leftover = [p for p in variant_dir.iterdir() if p.name.startswith(".")]
    assert leftover == []
