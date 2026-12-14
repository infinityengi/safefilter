# notebooks

Colab-ready tutorials (M10). They use the CasADi backend so they run without acados.
Keep outputs cleared; every notebook seeded and runnable top to bottom.

[01 — A predictive safety filter from scratch](01_safety_filter_from_scratch.ipynb)
uses a double integrator to show when a proposed acceleration passes through and
when the filter brakes near a wall.

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/infinityengi/safefilter/blob/main/notebooks/01_safety_filter_from_scratch.ipynb)

In Colab, run all cells; the first code cell installs `safefilter[viz]`. For a
local kernel, install `safefilter[viz]` from the repository root with
`python -m pip install -e ".[viz]"`. To run the notebook smoke test without
Jupyter, use `uv run --extra viz pytest -q tests/unit/test_notebooks.py`.
