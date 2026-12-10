# Lower target control V10

Safety logging update: see SAFETY_LOGGING.md. Actual service/return energy deaths and still-alive unsafe return checks are recorded separately, plotted at their physical locations and tracked over training/evaluation. Existing V10 checkpoints can resume unchanged; no reward/physics/learning changes. backfill_safety.py reconstructs old saved traces without overwriting training logs.

Two independent controls; V9 source/results remain unchanged. Shared network architecture and original V5 observations/physics/exploration are retained, except the target-coordinate context described below. Fresh runs required.

## Common reward repair

Default for both controls is the V9 max_collect_discounted base reward:

```
r = -max(B_after)/2000 + ||B_before[covered_union]||_8/2000
    + 0.5*(0.95*Phi(next)-Phi(before))
    - boundary_cost - linear_energy_deficit_cost - one_time_return_failure_cost
```

Potential coefficient changes5→0.5 to reduce the large goal-rebinding penalty observed in V9. Collection p remains8 and coefficient1; no other old bonus is added. Coverage is actual viable service endpoint coverage; duplicated sensors count once. Real energy and all safety coefficients unchanged. Goal rebinding can still reduce Phi, but its reward magnitude is one tenth of V9; this does not remove rebinding or falsely freeze a goal across a PBRS transition.

Gamma0.95, seed43, 300-step true episode reset, dispatch every10, full/home reset and safety check every20, original linear age/6000 and phase input; auto-alpha SAC and original behavior mixture unchanged. Same initial network weights for the two controls. Evaluation every3000 steps with seeds1001/1002/1003, mean actor only.840000 steps=2800 episodes, not a wall-time limit.

## Control A: unique_per_uav (repaired V9)

One distinct oldest target per serving UAV (up to6 shared target tokens), own target relative position, same tie/assignment rule as V9. Phi remains the mean of exp(-coverage_gap/1800) over serving UAVs. Apart from potential coefficient and diagnostics, transitions/reward match V9 at beta0.5.

## Control B: shared_oldest (new proposal)

One global sensor with maximum last-visit age. If ages tie, choose the sensor nearest ANY serving UAV; exact distance ties break by sensor ID. Recompute each step without mutating selection in observation(). All serving UAVs receive this same target coordinate; the attention context contains exactly ONE valid target token, not6 duplicates. Own relative-target coordinates point to the same sensor. All150 sensor ages remain available; no actual backlog enters policy inputs.

```
d_min = min(distance(serving_uav, global_oldest_target))
Phi = exp(-max(d_min-173.2,0)/1800)
```

Only serving, positive-SOC UAVs participate in the minimum. Charging/returning/waiting/idle/stopped UAVs never satisfy this goal. Phi0 with no serving UAV. The nearest UAV can change naturally; no UAV is forced to own the goal. Others can collect any sensor and contribute to the SAME full-union collection reward. This encourages rather than guarantees specialization; it does not mask other UAV movement. Original greedy exploration is retained: its branch also uses the shared target, so several UAVs can pursue it during exploration. Pure actor evaluation has no greedy actions.

## Server (repository root, after push/pull)

```bash
CUDA_VISIBLE_DEVICES=0 python3 -u experiments/lower_reward_targets_v10/train.py --target-mode unique_per_uav --device cuda --seed 43 --steps 840000 --output runs/reward_v10_unique_beta05_seed43
CUDA_VISIBLE_DEVICES=1 python3 -u experiments/lower_reward_targets_v10/train.py --target-mode shared_oldest --device cuda --seed 43 --steps 840000 --output runs/reward_v10_shared_beta05_seed43
```

Use separate tmux terminals. Source configs are config.yaml (A) and config_shared_oldest.yaml (B). Optional `--variant collect_difference` retains V9's no-max/plain-difference alternative with beta0.5; it is NOT either default command above. Both default commands keep the max-backlog base term and discounted shaping.

## Logs / resume / packaging

Each run records target_mode, actual reward parameters, resolved config and provenance/source hashes. Traces include input_target_ids, assigned targets, shared_goal_before/after (goal ID, closest serving UAV, distance), potential before/after, reward components, actual collection and safety events. Summaries add shared_goal_switches, full-map rounds/revisit metrics. Existing losses/training/eval curves and2x2 trajectory panels1–20,21–40,41–60,61–80 retained.

```bash
CUDA_VISIBLE_DEVICES=0 python3 -u experiments/lower_reward_targets_v10/train.py --resume runs/reward_v10_unique_beta05_seed43/checkpoint.pt --device cuda --steps 840000 --output runs/reward_v10_unique_beta05_seed43
python3 experiments/lower_reward_targets_v10/pack_results.py runs/reward_v10_unique_beta05_seed43
python3 experiments/lower_reward_targets_v10/pack_results.py runs/reward_v10_shared_beta05_seed43
python3 experiments/lower_reward_targets_v10/pack_critic.py runs/reward_v10_unique_beta05_seed43 runs/reward_v10_shared_beta05_seed43
python3 experiments/lower_reward_targets_v10/verify.py
python3 experiments/lower_reward_targets_v10/verify_shared.py
```

Resume restores optimizer/replay/RNG/physical state. Target mode, reward settings, gamma and energy mode cannot change on resume. V9 checkpoints are deliberately rejected; these are fresh controlled experiments, not continuations with stale reward replay. Best policy selected by eval mean maximum backlog. Development smoke outputs live in the agent test workspace, separate from user runs.
