# V10 beta: timing-only diagnostic experiment

Independent directory copied from the safety-instrumented V10. Original experiments/lower_reward_targets_v10 remains untouched. No parallel collectors or learners yet. Agent, reward, environment, seeds, reset/dispatch cadence, replay/update ratio and existing safety diagnostics are unchanged.

Runtime version `v10_beta_timing_v1` is recorded in resolved config, checkpoints, policy snapshots and source provenance. Mathematical training config and V10 checkpoint format remain compatible. Beta accepts old V10 full checkpoints, but requires a NEW beta output directory so original result files/checkpoints are not overwritten. Resume beta into its own existing output directory as usual. Runtime/profiling state is separate from policy/optimizer/replay RNG state.

## Recommended server timing run

From repository root, after commit/push/server pull, use the checkpoint from your original shared run. The30000 steps are ADDITIONAL (100 episodes). Change GPU/path if needed:

```bash
CUDA_VISIBLE_DEVICES=1 python3 -u experiments/lower_reward_targets_v10_beta/train.py --resume runs/reward_v10_shared_beta05_seed43/checkpoint.pt --device cuda --steps 30000 --output runs/reward_v10_beta_timing_seed43
```

This continues learning in a separate branch; it never saves into the original run directory. The old checkpoint may be at840k or1680k; its actual step counter is preserved. First logs include checkpoint loading/provenance/startup. For bottleneck decisions, use at least1000 new updates and preferably several thousand. CUDA initialization/first plot caches can dominate very short runs. Profiler marks whether1000updates were observed.

Fresh comparison (same shared settings/seed) is also available:

```bash
CUDA_VISIBLE_DEVICES=1 python3 -u experiments/lower_reward_targets_v10_beta/train.py --target-mode shared_oldest --device cuda --seed 43 --steps 30000 --output runs/reward_v10_beta_timing_fresh_seed43
```

## Measurements

Exclusive wall-clock categories (not nested):

- Training observation/reset; actor action selection INCLUDING observation packing, distribution sampling and original random/greedy mixture; environment physical step INCLUDING its ordinary diagnostics.
- Replay insertion and mini-batch sampling separately; whole SAC gradient update, including critic/actor/alpha/target updates. No agent code changed for sub-loss timing.
- Training summaries, progress/event logging and compressed traces; checkpoint loading/saving and source provenance.
- Evaluation initialization/observation, actor inference, first80-step action diagnostics, environment steps, summaries, JSON/gzip writing, actual scientific plotting and policy snapshot writing.
- Training/safety/evaluation-history plot generation (combined existing plotting function); profiler reporting and pre-sync wait; remaining wall time is explicitly unattributed.

`mean_ms`, max, recent mean and recent p95 (last1024calls), count, total seconds and wall-share percentages are recorded. Mean is over all current-invocation calls; recent statistics help separate warmup. Counts/intervals use total physical training steps; no learner scheduling change.

## CUDA timing

Host `perf_counter` around all blocks. Actor inference and SAC updates already perform CPU transfers/scalar reads; additionally every100th call of EACH GPU stage explicitly synchronizes before and after. Synchronization samples and their means are logged; pre-sync waiting is recorded separately. This avoids confusing asynchronous kernel submission with execution time without synchronizing EVERY step. Instrumentation still adds some overhead; measurements are profiled end-to-end time, not an uninstrumented-speed claim.

Options: `--timing-sync-every 100` (default),1 for fully synchronized investigation,0 to disable explicit synchronization; `--timing-every 300` prints/writes summary everyepisode; `--timing-plot-every 3000` updates the timing chart every10episodes. Final normal/interrupt exit saves a summary/chart. Report generation is measured in the next snapshot; final summary's own last write is not recursively included.

## Output

- `timing_summary.json`: current invocation plus aggregated earlier beta sessions in the SAME output directory. Original V10 history has no invented timing values.
- `timing.jsonl`: compact periodic snapshots, append-only.
- `timing_sessions/UTC_SESSION_ID.json`: latest snapshot per invocation, retained across resume.
- `timing_breakdown.png`: largest wall-time stages and per-call sampling/learning cost.
- Original training/eval/safety plots, event files and checkpoints remain available.

The summary reports learner share of collection+learning hot path and optimistic2/4environment speedup bounds. Bounds assume PERFECT parallel collection, unchanged learner and no IPC cost; actor GPU work/replay insertion cannot necessarily parallelize perfectly. They exclude eval/IO and are NOT measured speedups. If learning dominates, more collectors alone cannot provide large acceleration; if plotting dominates wall time, investigate plot frequency first.

## Continue beta / package

```bash
CUDA_VISIBLE_DEVICES=1 python3 -u experiments/lower_reward_targets_v10_beta/train.py --resume runs/reward_v10_beta_timing_seed43/checkpoint.pt --device cuda --steps 30000 --output runs/reward_v10_beta_timing_seed43
python3 experiments/lower_reward_targets_v10_beta/pack_results.py runs/reward_v10_beta_timing_seed43
python3 experiments/lower_reward_targets_v10_beta/pack_critic.py runs/reward_v10_beta_timing_seed43
```

Normal result ZIP includes timing JSON/JSONL/PNG and session summaries; no full replay/checkpoint. Original V10 still runs with its original commands. This profiling branch can be stopped withCtrl-C and resumed; abrupt kill loses work since last ordinary checkpoint as before.
