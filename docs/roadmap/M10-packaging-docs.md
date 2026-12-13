# M10 — Packaging and documentation

**Goal:** an installable wheel, a docs site, and tutorial notebooks.

**Prerequisites:** M1 (start early); finish after M8.
**Context:** spec §13; `mkdocs.yml`; guide §9–10.

## Files
`mkdocs.yml`, `docs/` pages (API reference via mkdocstrings, tutorials), `notebooks/`
(Colab-ready, CasADi backend so they run without acados), `.github/workflows/docs.yml`,
`CHANGELOG.md`, `CITATION.cff`. The headline notebook is
`notebooks/01_safety_filter_from_scratch.ipynb` (spec §16.5): double integrator → PSF on the
CasADi backend → pass-through and intervention plots, with an "Open in Colab" badge.

## Agent gate
```bash
uv build                                                    # sdist + wheel
docker run --rm -v "$PWD/dist":/dist python:3.12-slim \
  bash -c "pip install /dist/*.whl && python -c 'import safefilter; print(safefilter.__version__)'"
uv run --extra docs zensical build                          # no warnings
```

## Evidence gate
Colab notebooks run top to bottom (user); docs deployed to GitHub Pages after the push.

## Pitfalls
The wheel must not require acados to import. Keep notebooks small and seeded.
