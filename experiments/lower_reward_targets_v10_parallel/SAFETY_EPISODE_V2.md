# Safety episode plots and return penalty control (2026-12-16)

Plots now use training episode coordinates. Each completed training episode (including a300-step time-limit truncation) has three recorded counts: actual depletion deaths, unsafe-return checks while alive, their sum. Time-limit truncation is not itself a death. Each eval seed has its own panel with three lines and actual evaluation markers; no measurements are added between eval nodes. Missing legacy counts remain gaps. In a multi-worker run, eval x is total transitions/episode_steps: aggregate episode equivalents.

safety_by_step.png sums recorded events separately for training/eval at physical steps1-300. safety_statistics.json preserves every measured episode/seed plus per-step arrays. Total means event count, not unique UAVs: an unsafe event and later actual depletion of the same UAV can both count. Event logs can include a currently unfinished episode; the episode-series plot only includes completed summaries. Old missing event logs are not backfilled with zeros.

Existing config.yaml and config_shared_oldest.yaml remain the old reward for comparison. New explicit config_shared_return_fixed_v2.yaml changes only one-time failure cost from7.5+3.75*d/1800 to15+1.875*d/1800 and adds experiment_tag=v10_shared_return_fixed_v2. Distance slope halves; fixed cost doubles; at1800m penalty increases11.25->16.875. Linear deficit cost700*SOCshortfall is unchanged. Use a FRESH run: old replay rewards are incompatible; --resume restores saved config rather than this new config.

Serial timed fresh run from repository root:

```bash
CUDA_VISIBLE_DEVICES=1 python3 -u experiments/lower_reward_targets_v10_beta/train.py --config experiments/lower_reward_targets_v10_beta/config_shared_return_fixed_v2.yaml --seed 43 --steps 840000 --device cuda --output runs/reward_v10_return_fixed_v2_serial_seed43
```

This is from random initialization, no --resume. Episode300, eval3000steps/3seeds, all other learning and environment settings unchanged. Checkpoint cadence follows the serial config3000; checkpoint thinning is a separate IO setting and was not changed here.

To redraw old run logs without rerunning the model:

```bash
python3 experiments/lower_reward_targets_v10_beta/redraw_safety.py runs/reward_v10_beta_timing_gpu1_seed43
```

Writes a safety_episode_v2 subdirectory; original figures/logs preserved. Running processes will not adopt changed plotting/config files until restarted. Existing outputs remain old-penalty results.
