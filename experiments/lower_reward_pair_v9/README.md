# Independent lower-level reward pair V9

Two fresh experiments based on original V5 physics/network/observations/exploration. Existing V5/V7/V8 source and results are not modified. No upper-level training. Defaults: original gamma0.95, real energy, seed43, 300 physical steps per episode, dispatch10, check/full-home reset20, evaluation every3000 steps on seeds1001/1002/1003. SAC/automatic alpha and update frequency remain unchanged. Age remains original linear age/6000; no new age transformation.

## Exact rewards

Let `pre` be backlog after arrivals and before collection. `C` is the UNION of sensors actually cleared by viable serving UAVs. Overlap counted once. Let

```
M = max(post_collection_backlog) / 2000
P = (sum(pre[i]**8 for i in C))**(1/8) / 2000
Phi = mean_serving exp(-max(distance_to_assigned_oldest_target - coverage_radius,0)/1800)
```

Both rewards retain the original boundary, linear energy-deficit and one-time return-failure costs, collected in `safety` below:

```
max_collect_discounted: r = -M + 1*P + 5*(gamma*Phi_next - Phi_before) + safety
collect_difference:    r =      1*P + 5*(      Phi_next - Phi_before) + safety
```

P is a sum p-norm, not a generalized mean or per-UAV sum; it is stable for empty/all-zero coverage. No clipping of M/P. Gamma in the SAC backup is0.95 for BOTH. Variant2 uses1 only for the potential difference, not for learning gamma. It intentionally does not preserve the discounted base objective. Both variants use the real replay successor after dispatch/home reset and before external300-step reset. Potential never receives actual backlog.

Packet scaling divides M/P together by2000 to keep values manageable; c1=1 and c2=5 refer to these normalized terms. P for a single300-packet sensor is0.15; six such sensors give0.188; a single3000-packet sensor gives1.5. M for an untouched queue after100/300steps is roughly1.5/4.5. These are initial experimental coefficients, not guaranteed optimal.

## Server commands (repository root)

Push this new experiment directory with VS Code, then pull on the server. Run in separate tmux terminals:

```bash
CUDA_VISIBLE_DEVICES=0 python3 -u experiments/lower_reward_pair_v9/train.py --variant max_collect_discounted --device cuda --seed 43 --steps 840000 --output runs/reward_v9_max_collect_g095_real_seed43
CUDA_VISIBLE_DEVICES=1 python3 -u experiments/lower_reward_pair_v9/train.py --variant collect_difference --device cuda --seed 43 --steps 840000 --output runs/reward_v9_collect_diff_g095_real_seed43
```

840000 is a step budget (2800 episodes), not a12-hour wall-time limit. Set GPUs as needed. `CUDA_VISIBLE_DEVICES` selects the physical GPU; each process uses its visible `cuda:0`.

Optional fresh-run overrides: `--collection-weight 1 --collection-p 8 --potential-beta 5 --backlog-ref 2000 --gamma 0.95 --energy-mode real`. Both configurations are also supplied as config.yaml and config_collect_difference.yaml. Change one factor at a time.

## Resume

`--steps` means ADDITIONAL steps. Same-variant/config resume restores replay, optimizer/automatic-alpha state, RNGs and physical state. Do not reuse old V5 checkpoints or change reward/gamma/mode while resuming. Use a fresh output directory when changing settings.

```bash
CUDA_VISIBLE_DEVICES=0 python3 -u experiments/lower_reward_pair_v9/train.py --resume runs/reward_v9_max_collect_g095_real_seed43/checkpoint.pt --device cuda --steps 840000 --output runs/reward_v9_max_collect_g095_real_seed43
```

## Logs, evaluation, packaging

resolved_config.json and provenance/source.zip record the actual variant/coefficients/config/source hashes. Progress flushes every100steps; episodes and plots every300; evaluation/checkpoint every3000. Plot outputs include one2x2 trajectory figure for1â€“20/21â€“40/41â€“60/61â€“80, backlog/reward components, actor and critic losses separately, training curves and evaluation curves. Evaluation is mean actor only. No hidden greedy evaluation.

Reward terms are `task`, `collection`, `shaping`, `boundary`, `energy_deficit`, `return_failure`. Traces contain covered sensor IDs/pre-clear backlog values, raw/normalized p-norm, Phi before/after, actual shaping discount and learning gamma. Episode/eval summaries record full-map collection-round completion steps, coverage and safety diagnostics. Variant2 reports the correct discounted difference identity and an undiscounted telescoping identity; it does not falsely claim discounted PBRS cancellation.

```bash
python3 experiments/lower_reward_pair_v9/pack_results.py runs/reward_v9_max_collect_g095_real_seed43
python3 experiments/lower_reward_pair_v9/pack_results.py runs/reward_v9_collect_diff_g095_real_seed43
python3 experiments/lower_reward_pair_v9/pack_critic.py runs/reward_v9_max_collect_g095_real_seed43 runs/reward_v9_collect_diff_g095_real_seed43
python3 experiments/lower_reward_pair_v9/verify.py
```

Packaging can run while training continues; model checkpoints are excluded as before. Best actor is selected by eval mean maximum backlog, not reward. Formal experiments are user-run; development smoke outputs stay outside this directory under the agent's test workspace.
