# SafeFilter handoff
Updated: 2026-12-24 15:50 CET | HEAD: see git log | Tree: handoff-only
Plan: `docs/roadmap/EXECUTION_PLAN.md` (ledger is the state)

## Last session
- Received the CLAIX bundle, moved from `slurm/safefilter/` to `runs/_archive/`.
  **Outer SHA-256 FAILED** (got `dced2452…`, expected `28f25bdf…`): the copy
  stopped at byte 9830572032; the last 288565248 bytes are zeros.
- Blocked: G1/O1 wait for that tail (or a full recopy). No ledger row changed.

## Next
- Owner supplies `claix-tail.bin` (exactly 288565248 bytes) in `runs/_archive/`.
  Build a **new** tar from the first 9830572032 bytes + tail; its SHA-256 must be
  `28f25bdfa862a82835f097085a101b9067582839d10f39a6f2e6d63a554f4f56`.
  If not, the prefix is damaged too: ask for a full recopy.
- Then extract to new `runs/_archive/claix-2026-12-19/`, run
  `sha256sum -c SHA256SUMS.essentials` (expect 14,373 OK), start G1.
- `runs/_archive/claix-2026-12-19.QUARANTINE/` is the unverified partial extract.
  Missing: rest of Hockenheim B2, all of M8, replays, summaries, checksums.
- Provisional dry run: `runs/g1-provisional-2026-12-24/` (`run.py`, JSON). It
  matches the reported M7 held-out and Spielberg counts. Never cite it; rerun
  on verified data. `summarize_runs.py`/`stats.py` CLIs write into the run
  directory: call `stats.compare` or use a copy, so the archive stays unchanged.
- Lap loss must be reported with completion: filtered variants look ~12% faster
  than B4, but only on the 80-85/100 episodes they finish (B4: 100/100).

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
