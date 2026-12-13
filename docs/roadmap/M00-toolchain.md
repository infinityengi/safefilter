# M0 — Toolchain (Docker + acados)

**Goal:** a reproducible environment where acados v0.6.1 builds, its Python interface
works, and the repo's lint/type/test gate runs.

**Prerequisites:** none.
**Context:** spec §13 (engineering rules), decisions D6–D8.

## Files
`docker/Dockerfile`, `Makefile`, `pyproject.toml`, `uv.lock`, `tests/conftest.py`,
`tests/unit/test_smoke.py`, `tests/integration/test_acados_minimal.py`, `.github/workflows/*`.

## Steps (done during bootstrap)
1. Dockerfile stage `toolchain`: Ubuntu 24.04, build acados `v0.6.1` with qpOASES, install
   `acados_template` into `/opt/venv`, run `minimal_example_ocp.py` at build time
   (also downloads `t_renderer`).
2. Stage `dev`: install `safefilter[dev]` editable, run as uid 1000.
3. `tests/integration/test_acados_minimal.py`: double-integrator PSF brakes near the wall
   and passes a safe input through.
4. CI workflows: host matrix (no acados) + Docker image job (acados tests).

## Agent gate
```bash
make docker-build && make m0-check && make verify   # all exit 0
make verify-host                                    # host: acados tests skipped
```

## Evidence gate
After the first push to GitHub: `ci.yml` and `docker.yml` both green.

## Done when
- [x] `minimal_example_ocp.py` exits 0 in the image
- [x] `make verify` passes in Docker (includes `@pytest.mark.acados`)
- [x] `make verify-host` passes on the host
- [ ] CI green on GitHub (user, after push)

## Pitfalls
- `minimal_example_ocp.py` imports `pendulum_model` and plots: run it from its own folder
  with `MPLBACKEND=Agg`.
- `acados_template` is not on PyPI; it comes from the acados checkout. It pins `casadi<=3.8.1`.
- Codegen writes `c_generated_code/` and `acados_ocp.json` into the cwd. Always set
  `ocp.code_export_directory` and `json_file` into `build/` or `tmp_path`.
