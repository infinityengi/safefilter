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
make bench ARGS='benchmarks/run_mc.py experiment=final_smoke' &&
make bench ARGS='benchmarks/stats.py runs/final_smoke' &&
make bench ARGS='benchmarks/make_figures.py runs/final_smoke --out runs/final_smoke/figures' &&
make verify
```
The job must exit 0 and complete 2 episodes for each of the 13 variants. For every
filtered variant except B0, `solver_failures`, `nonzero_status_steps`, and
`non_nominal_steps` must all be zero. Results table and every figure in spec §16.2
are **generated from logs** (no hand-typed numbers).

## Evidence gate (CLAIX)
13 variants × 130 episodes (1,690) + extensions to ≥ 299 for headline claims; Clopper–Pearson,
McNemar, Wilcoxon, bootstrap CIs, Holm; failure taxonomy. Targets (build plan, estimates):
unfiltered > 80 % violations; full safefilter < 2 % with < 6 % lap-time loss and < 0.5 % hard
infeasibility; each tightening term significant. Video ≤ 90 s. Fresh-clone one-command demo.

For new runs with a lap target, episode manifests record completion, stop reason,
and simulated elapsed time at the end of the finishing 20 ms driver step. This
is the total time for the configured laps, not an interpolated crossing time.
`summarize_runs.py` carries these values into `summary.json`; `stats.py` reports
completion and paired median percentage time loss relative to `--reference`
(use `B4_oracle_mpc` for the B4 comparison). Compare only matching tracks, lap
targets and conditions. The time comparison includes only pairs with two
recorded finish times and does not exclude constraint violations; read it with
the completion and violation results. Missing seeds and old logs without an
outcome are unknown for completion, not assumed timeouts. The reported lower
bound treats unknowns as non-completions; the denominator is the union of
comparison seeds, and the exact rate is omitted until all outcomes are known.
Keep the historical 15,000-step results as fixed-duration progress evidence,
not lap-loss evidence: two laps in 300 s would require roughly 28.77 m/s at
Spielberg and 30.47 m/s at Hockenheim, versus the 9.2 m/s soft target. Predeclare
a distinct lap suite and its timeout before collecting evidence for the 6% gate.
The Pareto figure includes completion counts and unknowns. Intervention cost
is the time integral of the pre-delay command difference's Euclidean norm after
dividing drive force and steering by their respective action scales. Its units are seconds;
this is an arbitrary normalized comparison metric, not a physical energy or
safety measure. Paired cost deltas include nonfinishers and can be biased by
different episode lengths; inspect duration and completion alongside them.
Neither nonzero solver statuses nor generic solver failures establish the
hard-infeasibility rate.

## Pitfalls
Never discard failed seeds. Claims stay inside spec §1.2.
