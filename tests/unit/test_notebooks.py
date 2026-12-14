import subprocess
import sys
from pathlib import Path

import pytest


def test_safety_filter_notebook_runs_without_jupyter() -> None:
    pytest.importorskip("matplotlib")
    notebook = (
        Path(__file__).resolve().parents[2] / "notebooks" / "01_safety_filter_from_scratch.ipynb"
    )
    subprocess.run(
        [
            sys.executable,
            "-c",
            """
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
from matplotlib import pyplot as plt

path = Path(sys.argv[1])
notebook = json.loads(path.read_text(encoding="utf-8"))
namespace = {"__name__": "__main__"}
for index, cell in enumerate(notebook["cells"], start=1):
    if cell["cell_type"] == "code":
        assert cell["execution_count"] is None
        assert cell["outputs"] == []
        exec(compile("".join(cell["source"]), f"{path.name}:cell-{index}", "exec"), namespace)

assert plt.get_fignums(), "The notebook did not produce any plots"
for number in plt.get_fignums():
    plt.figure(number).canvas.draw()
""",
            str(notebook),
        ],
        check=True,
        timeout=60,
    )
