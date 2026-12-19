# Repository working policy

## Start here (every session)

1. Read [`docs/roadmap/EXECUTION_PLAN.md`](docs/roadmap/EXECUTION_PLAN.md):
   its **Ledger** is the project state and its **Anti-stall operating rules**
   say how to proceed. Do not re-audit the repository.
2. Read `HANDOFF.md` (ignored, short) for the last session's notes.
3. Work the first eligible `todo` ledger row. A blocked row is marked and
   skipped, not a reason to stop. Commit after each verified task, and overwrite
   `HANDOFF.md` from the plan's template before ending a session.
4. `docs/roadmap/STATUS.md` is the only milestone board (never set `done`);
   `docs/roadmap/RELEASE_PLAN.md` holds rationale and evidence.

## Policy

- For commits, use author and committer name `Om Prakash Sahu` and email
  `op.rksahu@gmail.com` (GitHub: `infinityengi`). Preserve any required
  co-author trailers.
- Never push without the owner's explicit approval.
- Prefer local, low-cost work. Use `ssh workstaton_bipc393` only when downloads
  are slow or additional compute is needed.
- Pause and provide transfer instructions before work requiring CLAIX on a
  separate computer. Do not claim simulation results as hardware validation.
