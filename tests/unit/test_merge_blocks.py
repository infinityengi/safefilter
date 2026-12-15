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
