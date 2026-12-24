# SafeFilter handoff
Updated: 2026-12-24 13:55 CET | HEAD: see git log | Tree: handoff-only
Plan: `docs/roadmap/EXECUTION_PLAN.md` (ledger is the state)

## Last session
- Done: wrote owner instructions for the CLAIX return bundle; no ledger row changed.
- Blocked: G1 waits for O1 (no CLAIX archive is local yet).

## Next
- Owner reports (unverified) that all merges, including C3 on both tracks, are
  finished. Essentials ~9.5 GB; full archive ~33 GB, retained on CLAIX.
- Expected bundle: `claix-essentials-2026-12-19.tar*` plus outer `.sha256`.
  Verify the outer checksum, extract into new `runs/_archive/claix-2026-12-19/`,
  then run `sha256sum -c SHA256SUMS.essentials` there. The full `SHA256SUMS`
  also lists files left on CLAIX, so checking it reports those as missing.
- The bundle should also hold the 17 historical C4 baselines (`c4_baselines/`);
  without them, call C4 a diagnostic, not a reproduction.
- Then start G1. Keep the omitted `results/`, `original/` and `logs/` listed as
  not locally verified until the full archive arrives.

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
