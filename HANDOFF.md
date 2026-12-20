# SafeFilter handoff
Updated: 2026-12-20 19:48 CET | HEAD before handoff: 8c661bf | Tree: handoff-only
Plan: docs/roadmap/EXECUTION_PLAN.md (ledger is the project state)

## Goal
Finish owner-run CLAIX validation and verify returned checksums before updating
release evidence; do not overstate simulation findings.

## Current State
**Working (owner-reported; not yet locally ingested):**
- M8 job 6753168 at 941bd5e: 3/368 violating episodes; predeclared gate MISSED.
- C4 jobs 6766888, 6766917–6766937 at 8c661bf: 17/17 completed; 14 failures
  reproduced, 3 controls with zero off-track steps; original failed logs retained.
- M7 Dev-R2 jobs 6771178–1181 completed 24/24; intended ξ recorded; rule froze ξ=0.9.
- M7 held-out 6772825 at ξ=0.9 completed/merged 6/6: B2 violations 3/30,
  L2L3 0/30 but LOW_CERTAINTY/STOP on 99.6%; McNemar/Holm p=0.25, gate MISSED.
- C3 Spielberg job 6766100: latest report says 55/65 complete, 10 running,
  zero failures. Earlier report had fewer completed; request fresh status.

**Pending:**
- C3 Spielberg must finish and be merged/summarized before C3 Hockenheim.
- Hockenheim is the second C3 track in `slurm/RUNBOOK.md`; 65 tasks,
  one CPU each, 24-hour walltime (maximum 1,560 core-hours). Confirm current
  remaining allocation before submission.
- Returned CLAIX archive is not present locally. All above results remain
  owner-reported until checksums and provenance are verified.

## Files in Play
| File | Why It Matters |
|---|---|
| `docs/roadmap/EXECUTION_PLAN.md` | Ledger; C3 and G1 |
| `slurm/RUNBOOK.md` | C3 sequence and archive transfer |
| Pendrive `E:\safefilter-claix-2026-12-19\to-claix-2026-12-20\` | Fix bundle, preflight and agent note |

## What Has Been Tried (and Why It Failed)
### M7 Dev-R2
- **What:** Reran four ξ values after fixing the dropped override.
- **Why no held-out superiority:** Frozen ξ=0.9 missed p<0.05 and caused 99.6%
  LOW_CERTAINTY/STOP. Do not retune on held-out data.

## Current Best Theory
The C3 plan intends both tracks: run Hockenheim after Spielberg merge, if quota
allows. M8/M7 are final as reported, pending local archive verification.

## Next Steps
1. Get fresh `sacct` for 6766100; wait for completion, then merge/summarize Spielberg.
2. Check available core-hours; if sufficient, submit Hockenheim per RUNBOOK §3
   (65 tasks; max 1,560 core-hours), then merge/summarize.
3. After jobs/merges, checksum and copy archive to `runs/_archive/claix-<date>/`;
   verify with `sha256sum -c SHA256SUMS`.
4. Perform ledger G1 only from the verified local archive; preserve failed logs.
5. Never rerun M8 to chase a pass, reselect ξ using held-out data, push, publish,
   tag, or mark STATUS `done` on the owner's behalf.

## Key Constraints
- CLAIX results remain owner-reported pending transfer/checksum; Hockenheim is
  owner-run. No remote submission here, hardware claims, or G1 without provenance.
- Never rerun M8 to chase a pass, reselect ξ using held-out data, push, publish,
  tag, or mark STATUS `done` on the owner's behalf.
