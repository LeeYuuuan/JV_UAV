# Parallel V10 safety diagnostics

The original V10 actual-death versus unsafe-check definitions are unchanged. Immediate train events add worker_id, unique episode ID, exact global transition counter and physical episode step. Actual deaths count STOPPED transitions independent of penalty de-duplication; unsafe checks remain alive events.

Eval stays serial mean-actor and retains full event maps, trajectories, reward/backlog/loss curves. See README.md for launch/resume/pack commands. No worker performs a network update.

Backfill uses row-level global transition metadata rather than assuming one global step per local step. Saved legacy worker0 partial-episode rows are annotated with their original pre-import global step. Missing old episodes remain gaps.
