# V10 parallel collectors, one serial SAC learner

Independent experiment directory. Original V10 and V10 beta are preserved. Environment, shared/unique target choices, age input, reward, safety checks and SAC agent/optimizers are copied unchanged. This changes the sampling schedule, not the reward/network.

## Design

- Default4 independent CPU simulator processes, spawned on Windows/Linux. Workers run ONLY environment dynamics and diagnostics, never actor/critic/optimizer code.
- Main process batches observations for one actor inference on the chosen GPU. Variable serving-UAV counts use the original masks. Random/greedy exploration mixture is preserved, with independent per-worker RNGs.
- Collect1 vector step by default:4 transitions with4workers, then execute4 SERIAL SAC updates after warmup. The serial baseline collects1 transition then updates once; vectorization groups only the simultaneously collected transitions. Update/data ratio stays1. Each worker episode remains300 physical steps;300 is not the collection horizon. No concurrent parameter writes.
- Root training seed stays43. Worker0 restores the original checkpoint simulator/RNG; additional workers start independent streams seeds44/45/46 on the same fixed map. These are sampler seeds, not independent model-seed experiments.
- Keep the physical successor BEFORE each worker's external episode reset in replay.300-step resets are truncations, not terminal death masks; 20-step physical resets remain ordinary nonterminal transitions.
- Global `--steps` is SUM of all workers' transitions.30000 with4workers means7500steps/worker,25episodes/worker,100newepisodes total. It is not30000steps perworker.

Sampling is intentionally different from stepwise serial training. `--num-envs1 --rollout-steps1` is the equivalence control; regression tests compare identical actions/rewards and SAC weights with serial V10. With multiple environments, actor batching/padding changes random draw ordering and data distribution; identical trajectories are not expected.

## Server trial: match previous30000-step budget

After user push and server pull, run from JV_UAV repository root:

```bash
CUDA_VISIBLE_DEVICES=1 python3 -u experiments/lower_reward_targets_v10_parallel/train.py --resume runs/reward_v10_shared_beta05_seed43/checkpoint.pt --num-envs 4 --rollout-steps 1 --device cuda --steps 30000 --output runs/reward_v10_parallel4_seed43
```

This uses the SAME original source checkpoint used by the serial comparison, writes a NEW run, and restores actor/critic/target/alpha, optimizers and replay. New workers add independent simulator streams. Default root seed and all mathematical config remain the saved values. `--seed` on resume is a consistency check only.

Fresh parallel run is supported without `--resume`, with default shared config. Use `--config config.yaml` for unique targets. Normal controls are1/2/4workers; at most16allowed. Additional step count must be divisible byworker count; no budget overshoot. Collection stops early if needed for the final exact budget.

## Timing and IO controls

Beta timing output and safety files are retained. `train_action_selection` now means one BATCHED inference call; `train_environment` means one full vector-step dispatch/wait/IPC. Compare total seconds per new transition and overall throughput, not raw per-call mean with a single simulator. Eval remains one actor-only evaluation at a time, so evaluation results retain their original meaning.

Prior serial profile: SAC60.7%, checkpoints14.0%, training+eval plotting16.7%, environment1.1%; parallel collection alone has a small theoretical ceiling (about6.6% hot-path speedup for4workers, assuming ideal collection). IPC/process overhead can erase it. This branch is a measured experiment, not a promise of4x speedup.

Defaults keep plot cadence300global transitions and checkpoint cadence30000, eval cadence saved config3000. Eval/log/save triggers occur at the next completed collection+learning block (up to num_envs*rollout_steps-1 transitions late). Event logs retain exact worker/global/local steps. No eval overlaps training parameter updates.

Separate OPTIONAL IO-only control (do not confuse with pure parallel effect):

```
--plot-every 3000 --checkpoint-every 60000
```

These reduce repeated plotting and full-replay saves without changing update/data ratio. Eval cadence remains unchanged. The default checkpoint interval is30000 aggregate transitions (100 completed300-step episode equivalents), including when importing an old serial checkpoint whose config records3000. Explicit --checkpoint-every overrides it. Normal completion and graceful Ctrl-C also save a full checkpoint; best-policy snapshots remain available at evaluations. Plot/eval cadence is unchanged.

## Resume / interruption

Ctrl-C/SIGTERM requests a stop at a safe vector-step/update boundary. Workers ignore terminalCtrl-C; main process finishes receiving the whole vector step, saves worker states/RNGs and remaining update debt. On resume, pending updates are completed before more collection. Worker count and collection horizon cannot change on parallel resume. Hard kill can still lose work since the last ordinary checkpoint.

```bash
CUDA_VISIBLE_DEVICES=1 python3 -u experiments/lower_reward_targets_v10_parallel/train.py --resume runs/reward_v10_parallel4_seed43/checkpoint.pt --device cuda --steps 30000 --output runs/reward_v10_parallel4_seed43
```

Checkpoint includes all worker simulators, each private exploration RNG, actor/critics/optimizers/alpha, global replay and RNG, episode IDs, and pending updates. It also provides worker0 as the anchor for compact critic review. Do not resume a parallel checkpoint using original serial V10 code.

## Diagnostics / package

```
python3 experiments/lower_reward_targets_v10_parallel/pack_results.py runs/reward_v10_parallel4_seed43
python3 experiments/lower_reward_targets_v10_parallel/pack_critic.py runs/reward_v10_parallel4_seed43
```

Results include normal eval trajectories/backlog/reward/loss/safety curves, immediate per-worker death/unsafe event logs, timing JSON/PNG/session summaries, exact global transition counts and worker episode IDs. Legacy history remains in continued curves. Full replay is excluded from the ordinary result ZIP. Source/config/parallel settings are stored in provenance.

## Stepwise schedule revision (2026-12-11)

New runs and serial imports now default to rollout_steps=1; runtime metadata records schedule_revision=stepwise_v2. An existing parallel checkpoint retains its recorded rollout horizon for exact resume; old16-step parallel checkpoints do not silently switch schedule. Use a serial source checkpoint for the new stepwise comparison. Reward, model, optimizer, episode length300, evaluation and mathematical training parameters are unchanged.
