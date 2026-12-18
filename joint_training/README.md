# Independent joint training

Latest dual-actor warm start: see DUAL_TRANSFER.md and run_dual_transfer_gpu3.sh.
New full evaluations automatically include upper_soc.png, upper_counts.png,
upper_timeline.png and upper_frame_data.csv directly in each eval/seed folder.

This directory is the merged Paper1 MAPPO + current V10 lower SAC experiment.
All active code/dependencies, configuration, provenance, runs, and results live here.
The earlier standalone experiments remain untouched.

Read SOURCE_MAP.md and MERGE_CONTRACT.md for exact sources and the deliberate changes
needed to replace both standalone surrogates with the actual joint simulation.

## Run on server

From the JV_UAV repository root, after local commit/push and server pull:

```bash
CUDA_VISIBLE_DEVICES=1 python3 -u joint_training/train.py --device cuda --frames 10240 --output joint_training/runs/joint_v1_seed43
```

This is a fresh run of both policies, 10 upper1024-frame updates. --frames always
means ADDITIONAL upper frames; it is not lower steps, episodes or wall hours.
A full default run is409600frames; specify it explicitly when desired. Initial
validation budget10240 is intentional; no12-hour throughput claim is made for
the merged environment. An episode ends on any failure or after100frames.

Optional actor-only warm starts (files copied by the user into pretrained/):

```bash
CUDA_VISIBLE_DEVICES=1 python3 -u joint_training/train.py --device cuda --frames 10240 --upper-pretrained joint_training/pretrained/paper1_upper.pt --lower-pretrained joint_training/pretrained/lower_v10.pt --output joint_training/runs/joint_v1_warmstart_seed43
```

Do not use the old64-action centralized upper checkpoint. Upper expects6UAV,
14feature Paper1 actor;7extra return-SOC feature columns initialize to0. This
preserves logits up to floating point precision. Lower imports only the exact
V10 actor, with150sensor/target/age-normalization checks. Accepted formats:
V10policy snapshot, V10full checkpoint, V10compact critic bundle. Critic,
optimizer, alpha, replay and counters remain fresh for actor-only imports.
No historical checkpoint is silently selected; absent flags means fresh.
Trained model files are not included in Git. Full joint checkpoints are a new
format and cannot be loaded as a standalone checkpoint.

Resume (saved configuration and all optimizers/replay/partial PPO/pending lower
transition/environment/RNG are restored):

```bash
CUDA_VISIBLE_DEVICES=1 python3 -u joint_training/train.py --resume joint_training/runs/joint_v1_seed43/checkpoint.pt --frames 10240 --device cuda --output joint_training/runs/joint_v1_seed43
```

If logs are newer than the checkpoint after a hard kill, choose a NEW output
directory; do not delete or truncate old logs. Graceful Ctrl-C/SIGTERM finishes
the current frame then saves. Budget/counters are recorded in live_status and
final timing_summary. Timing frame_inclusive contains nested action/update
stages: do not sum inclusive and child times.

## Logs and evaluation

- frames.jsonl: every upper frame, charging request probabilities/actions,
  actual roles, request/charge/wait counts, SOC before/after, upper reward terms,
  explicit per-UAV failure responsibility records, termination/truncation.
- lower_steps.jsonl: every10lowsteps plus actual terminal transition, actual
  lower reward components and backlog. Event logs are immediate, not sampled.
- safety_events.jsonl and eval_safety_events.jsonl: actual depletion separated
  from insufficient-return-energy, UAV ID, episode step and event position.
- episodes.jsonl: every completed training episode, both returns, mean maximum
  backlog, actual-depletion/unsafe counts, actual survival length.
- lower_losses.jsonl every100SACupdates; losses.jsonl each upper update; separate
  SACactor/critic/alpha and PPOpolicy/critic/entropy/KL metrics. KL logs only.
- Every200upperframes, one deterministic seed1001eval; every2000frames, all3
  seeds1001/1002/1003, full traces/figures. Initial and final full eval. All eval
  metrics are saved; no training replay/optimizer/RNG updates during evaluation.
- Training/loss/eval-backlog curves overwritten every1000frames. Safety curves
  use episode x with actual eval markers and3lines(dead/unsafe/total); physical
  step histogram uses1-1000 because joint episodes have100x10steps, not300.
- Full eval figures: allUAVs together,2x2panels steps1-20/21-40/41-60/61-80;
  actual return projections dashed, serving paths solid; backlog and actual
  cumulative lower reward terms through the whole episode. Separate upper
  probability/actual-role/SOC heatmaps. Short failed episodes leave later panels empty.
- Full checkpoint every10000frames and graceful exit. Lightweight policy snapshots
  each eval; best policy ranked by fewer failed UAVs, more survived frames, then
  lower time-mean maxbacklog, so early death cannot win by having a short episode.

Package results, then critic diagnostics:

```bash
python3 joint_training/pack_results.py joint_training/runs/joint_v1_seed43
python3 joint_training/pack_results.py joint_training/runs/joint_v1_seed43 --critic
```

## Verification

```bash
python3 joint_training/tests/verify.py
python3 joint_training/tests/upper_parity.py
python3 joint_training/tests/transfer_check.py
```

These are tests; they do not launch a formal experiment. Reports are recorded in
tests/REPORT.json and tests/upper_parity.json. See BUILD_MANIFEST.json for hashes.
