# SafeFilter handoff
Updated: 2026-12-20 22:30 CET | HEAD: 0f36abe | Tree: handoff-only
Plan: `docs/roadmap/EXECUTION_PLAN.md` (ledger is the state)

## Last session
- Done: checked owner-reported CLAIX results; no ledger row changed.
- Blocked: G1 waits for O1 (no CLAIX archive is local yet).

## Next
- First eligible row: none until CLAIX data is returned with checksums.
- Owner-reported schedule (22:18 CET): Spielberg A6 (6766100_60..64) finishes
  about 00:00–01:00 Dec 21. Hockenheim's other 12 variants (6785912) finish
  about 02:00–12:00 Dec 21. B4_oracle_mpc (Spielberg 6785911_20..24, 60 h limit;
  Hockenheim 6785912_20..24, 72 h limit) finishes about 15:00–23:00 Dec 22.
  B4 takes about 2h07m per two-lap episode.
- Optional early start: after Monday's 12 variants finish, merge those variants
  only into a **separate** destination. Verified locally:
  `load_sweep` keeps the requested 12-variant order with identical
  seeds. Add `"experiment.variants=[B0_no_filter,B1_ecbf_qp,B2_nominal_psf,B3_tube_mpc,M_full_quad,M_full_mink,A1_no_ens,A2_no_lat,A3_no_est,A4_no_cert,A5_uncal,A6_sqp_full]"`
  to the RUNBOOK §3 merge arguments. Completion, violations, infeasibility,
  intervention cost and M_full vs A4_no_cert need no B4. Predeclared
  lap-time loss vs B4 waits for the full merge.
- Optional: transfer completed M8/M7/C4 outputs now under a separate partial
  checksum list stored outside `$RUN_ROOT`. Use a separate local archive, then
  root-cause C4 replays: mode, margins, solver status and backup action in the
  last ~2 s before each violation, starting with M8 seed 0166, which fails in
  all 7 variants.
- After all jobs finish: RUNBOOK §4 full archive → `sha256sum -c` → G1.

## Gates at HEAD
- Full gates unchanged since E6 (ledger). Focused Docker regression
  `tests/unit/test_run_mc_config.py`: 1 passed.

## Notes the next session must know
- **Results (owner-reported, not yet verified):**
  - M8 6753168: 3/368 = 0.82%, CI [0.17%, 2.36%]; MISSED (gate needs 0/≥299).
  - M7 held-out 6772825 (ξ=0.9): B2 3/30 vs L2L3 0/30, exact McNemar
    p=0.25; MISSED. L2L3 was in STOP 99.6% of ticks (0.048 m/s), so its
    0/30 shows stopping, not better driving. With 3 B2 failures in 30, p<0.05
    was unreachable (needs ≥6 one-sided discordant pairs). Do not retune on these
    held-out seeds.
  - C4: 14/14 failures recur and 3/3 controls are clean. That is outcome
    reproducibility; exact historical reproduction needs provenance match.
- **C3 task map** (both tracks): 20–24 = `B4_oracle_mpc`, 60–64 =
  `A6_sqp_full`. The 19:52 report had these swapped. The original
  6766100_20..24 B4 tasks appear superseded by 6785911 because they could not
  finish within 24 h. Keep their logs; merge ignores `.block_*` staging dirs.
- **Mixed revisions are behaviour-equivalent for C3:**
  `941bd5e..8c661bf` only changes `_mpc_config`'s `certainty_threshold`
  (`benchmarks/run_mc.py:85`), and those configs disable the certainty
  constraint (line 84). Manifest `git_sha` and `dirty` come from the live
  checkout at write time (`src/safefilter/logging.py:98-99`). Expect mixed SHAs
  in one suite; reconcile them in G1 and do not treat them as corruption.
- C3 is the only valid lap-time/completion evidence: old 15,000-step runs can't
  finish two laps (M12 doc). It feeds spec figure 2 (Pareto: lap loss ×
  violations) and the M12 targets <2% violations, <6% lap loss, <0.5% hard infeasibility.
- Never push, tag, publish, set STATUS `done`, rerun M8 to chase a pass, or
  claim hardware validation.
