# M12 — Final experiments, figures, video, release

**Goal:** the full evaluation (13 variants), statistics, figures, video, report and v1.0.0.

**Prerequisites:** M8, M9, M10, M11.
**Context:** spec §11 (protocol, statistics), §1.2 (claims), §16 (figures, video
storyboard, report, slides, README, project page), build-plan Phase 6.

## Files
`benchmarks/make_figures.py`, `benchmarks/make_media.py`, `benchmarks/stats.py`,
`configs/experiment/final.yaml`, `safefilter_style.mplstyle`, `docs/results.md` (generated
table), `paper/` (IEEEtran report), `slides/`, slurm/Apptainer scripts, README rewrite
(hero GIF first), project-page assets in `docs/assets/` (SVG / HTML, no Mermaid).

## Agent gate
```bash
uv run --extra bench python benchmarks/run_mc.py experiment=final_smoke   # 2 episodes × 13 variants
uv run --extra bench --extra viz python benchmarks/make_figures.py runs/final_smoke
```
Results table and every figure in spec §16.2 are **generated from logs** (no hand-typed numbers).

## Evidence gate (CLAIX)
13 variants × 130 episodes (1,690) + extensions to ≥ 299 for headline claims; Clopper–Pearson,
McNemar, Wilcoxon, bootstrap CIs, Holm; failure taxonomy. Targets (build plan, estimates):
unfiltered > 80 % violations; full safefilter < 2 % with < 6 % lap-time loss and < 0.5 % hard
infeasibility; each tightening term significant. Video ≤ 90 s. Fresh-clone one-command demo.

## Pitfalls
Never discard failed seeds. Claims stay inside spec §1.2.
