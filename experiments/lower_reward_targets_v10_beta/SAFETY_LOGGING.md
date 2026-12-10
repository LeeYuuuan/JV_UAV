# V10 safety diagnostics v1

Logging-only patch, compatible with existing V10 checkpoints/replay. Reward, observations, physics, dispatch, random state, SAC updates and training seed are unchanged. Stop/restart Python to load the new source; pulling code does not modify an already-running process.

## Definitions

- Actual death: a physical UAV changes from a non-STOPPED state into STOPPED. `serving_depletion` and `return_depletion` separate the stages. Count every actual depletion even if a previous unsafe check already charged the one-time reward penalty. These events do not end this simplified300-step episode; home/full reset20 can revive a UAV, so counts are death events, not just distinct IDs.
- `unsafe_return_check`: the UAV is still serving after a20-step mission but its SOC is below its modeled return requirement. This is NOT actual death. Log the check regardless of whether its reward penalty was already charged.
- Event position/SOC/status are the realized physical endpoint BEFORE home/full reset and dispatch. Timestamp resolution is the physical step interval; no fabricated substep time.

## Outputs

- `train_safety_events.jsonl`: event-only records flushed immediately, including global training step, episode/local step, UAV ID, type, coordinates, SOC before/after, return requirement/shortfall and penalty flag.
- `eval_safety_events.jsonl`: same, with model training step and evaluation seed.
- `episodes.jsonl`, `eval.jsonl`: per-episode death_count, serving_death_count, return_death_count, unsafe_check_count, first_death_step and unique_dead_uavs. Existing depletion_count now counts actual status transitions, fixing previously missed return deaths after prior penalties.
- `safety_curves.png`: four panels: training actual deaths/unsafe checks, eval actual deaths/unsafe checks. Episode values and training trailing10 mean are shown; old missing fields remain gaps.
- Each eval seed folder: `safety_events.json` and `safety_events.png`, covering the ENTIRE evaluation, not just first80steps. Actual deaths use filled X, unsafe checks use open diamonds; labels `U{id}@{step}`. Existing20-step and100-step trajectory panels also show these markers.
- Console now reports `dead=... unsafe=...` separately. Resolved configs/provenance/checkpoints carry the diagnostics version, preserving V10 checkpoint format.

## Resume without changing the experiment

After user commit/push and server pull, stop the running process withCtrl-C if needed (it saves checkpoint). Then resume using the existing command and desired ADDITIONAL step count. This patch does not require retraining or changing seed/parameters:

```bash
CUDA_VISIBLE_DEVICES=1 python3 -u experiments/lower_reward_targets_v10_beta/train.py --resume runs/reward_v10_shared_beta05_seed43/checkpoint.pt --device cuda --steps 840000 --output runs/reward_v10_shared_beta05_seed43
```

## Recover older saved data

```bash
python3 experiments/lower_reward_targets_v10_beta/backfill_safety.py runs/reward_v10_shared_beta05_seed43
```

Writes `RUN/safety_backfill/` only. Reconstructs every available eval trace and retained training trace. Old training traces were saved only periodically; missing episode event positions cannot be invented. Curves explicitly leave gaps. Original logs, checkpoints and plots remain untouched. Latest completed eval maps are drawn; `--plot-recent-evals 3` draws the last3eval directories. Incomplete in-progress trace files are skipped and reported.

Existing pack_results.py includes event JSONLs and new PNG/JSON files automatically, and now includes safety_backfill outputs. No optimizer/full replay added to normal result ZIPs.

## Parallelization scope

No parallel training implemented by this patch. A future synchronous collector can run independent simulators, batch actor inference, pool transitions in one replay and keep a single serial learner. Preserve update-to-data ratio and per-environment pre-reset successor/termination semantics; compare performance before changing collection batch sizes.
