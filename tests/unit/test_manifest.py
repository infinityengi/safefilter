import hashlib
import json
import platform
import subprocess
from importlib.metadata import PackageNotFoundError
from pathlib import Path

import pytest

from safefilter import RunManifest, logging


@pytest.mark.parametrize(("status", "acados"), [("", None), ("?? notes.txt\n", "0.6.1")])
def test_manifest_captures_run_provenance(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, status: str, acados: str | None
) -> None:
    lock_contents = b"version = 1\n"
    (tmp_path / "uv.lock").write_bytes(lock_contents)
    sha = "ab" * 20
    git_results = {
        ("rev-parse", "HEAD"): sha + "\n",
        ("status", "--porcelain", "--untracked-files=normal"): status,
    }

    def run(
        args: list[str], *, cwd: Path, check: bool, capture_output: bool, text: bool
    ) -> subprocess.CompletedProcess[str]:
        assert cwd == tmp_path
        assert args[0] == "git"
        assert check
        assert capture_output
        assert text
        return subprocess.CompletedProcess(args, 0, stdout=git_results[tuple(args[1:])])

    def version(package: str) -> str:
        assert package == "acados_template"
        if acados is None:
            raise PackageNotFoundError(package)
        return acados

    monkeypatch.setattr(logging.subprocess, "run", run)
    monkeypatch.setattr(logging, "version", version)
    config = {"experiment": {"episodes": 2}}
    manifest = RunManifest.capture(tmp_path, config, {"master": 31, "episodes": (17, 23)})
    path = tmp_path / "run.manifest.json"
    manifest.write(path)

    assert json.loads(path.read_text(encoding="utf-8")) == {
        "git_sha": sha,
        "dirty": bool(status),
        "resolved_config": config,
        "uv_lock_sha256": hashlib.sha256(lock_contents).hexdigest(),
        "seeds": {"master": 31, "episodes": [17, 23]},
        "acados_version": acados or "absent",
        "host": {
            "node": platform.node(),
            "system": platform.system(),
            "machine": platform.machine(),
            "python": platform.python_version(),
        },
    }
