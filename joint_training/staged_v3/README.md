# Joint staged v3: upper first, lower second

Independent new version under joint_training/staged_v3. The parent joint_training
version and every old experiment remain unchanged. All active dependencies/configs
are copied here; no parent training module is imported.

## Server GPU0

After local commit/push and server pull, from ~/Code/JV_UAV in tmux:

```bash
CUDA_VISIBLE_DEVICES=0 python3 -u joint_training/staged_v3/train.py --prepare-pretrained --upper-updates 1000 --lower-steps 4000000 --device cuda --output joint_training/staged_v3/runs/upper_first_seed43
```

This automatically validates and snapshots two source actors:
- Upper: ~/Code/P1_J/runs/fixed_g095_l095_seed46_entropy0.01_u4000/checkpoints/mappo_n6_decay4000.pt.
  Source final100updates300evals:351-352serving,mean351.99,no deaths,100frames.
- Lower: runs/reward_v10_return_fixed_v2_serial_seed43/policy_latest.pt.
  This is the latest complete policy snapshot in that folder, not live in-memory weights.

Override --upper-source-run or --lower-source if your actual source directory differs.
Prepared actor files/verification reports live in pretrained/RUNNAME, fixed for this
experiment; retries reuse prepared files. No random test actor is shipped as a source.
Upper critic and lower critics/alpha/optimizers/replay start fresh. Upper's7newreturn-SOC
columns initialize0; lower actor shapes/normalization remain identical to V10.

## Deterministic stages

1. upper: only upper PPO learns. Lower actor/critics/alpha are frozen; actions use the
   pretrained lower actor MEAN, with no epsilon/random/greedy mixture. Upper accumulates
   1024frames across episode resets,4epochs,128frame minibatches,gamma/lambda.95/.95,
   fixedentropy.01. After1000PPOupdates, finish the current episode with both policies
   fixed, then switch.1000 is a configured budget, NOT an automatic convergence claim.
2. critic_warmup: upper actor/critic frozen; upper uses argmax but still reacts to current
   state, NOT a pre-recorded schedule. Lower actor/alpha also frozen,mean actions.
   Clear replay at this episode boundary; collect fresh experiences under the fixed upper.
   After1024phase samples and256batch availability, update only lower critic/target once
   per lower step for10000critic updates. No lower actor/alpha updates here.
3. lower: upper remains fixed,argmax. Train full SAC once per collected lower step.
   Restore the existing actor sampling plus epsilon.8->.1over100kLOWER-TRAINsteps;
   exploration branches25%uniform/50%greedy/25%actor as before. Warmup did not consume
   this exploration clock. Lower total phase budget4million steps INCLUDES critic warmup;
   finish current upper frame at the boundary, at most9extra steps.

No automatic switch back to simultaneous training. Stage events/counters/frozen behavior
are logged. These are sample/update budgets, not a1-2hour wall-time stop; no duration
guarantee is made. Ctrl-C finishes current frame and saves.

## Charging compatibility fixes

- One assigned viable charger600W;two500W EACH.0chargers0W. Known failed allocated
  returns do not contribute to the power count. Same per-frame selected power drives
  physical charge settlement AND lower observation SOC projection.
- Full threshold1.0. Frame settlement marks full_pending; actor next observes the full
  UAV still CHARGING. Only AFTER its action, release full/leave-intent chargers, remove
  waiting leave requests, promote existing FIFO waiters, then allocate new requests.
- Same-batch new requests default to old Paper1 UAV-ID order; real return arrival time
  still determines available charging time. Old v2 arrival-priority is not silently kept.
- Continue-requesting partial chargers retain docks. Existing FIFO waiting has priority
  over new requests. Rejected charge requests serve, as before.

Real service/return energy and return travel time remain. Two charging/two waiting
places,10lowsteps/frame,100upperframes/episode. NO random service schedule or20-step
teleport/refill. Safety responsibility, rewards,terminal tail and21/38upper inputs remain
the previous joint-v2 design; this version does NOT claim rewards equal standalone ones.

## Evaluation and logs

Every200upperframes: light seed1001 eval. Every2000frames, initially, finally and at
phase boundaries: full3seed eval1001/1002/1003. Same pure actors (upperargmax/lowermean),
isolated RNG/no optimizer/replay mutation. Actual failure ends eval; never pad to300/1000.

Each full eval/seed folder automatically contains:
- upper_soc.png (all6UAVs,initialSOC), serving_count.png (ONLY serving count),
  upper_counts.png, upper_timeline.png,upper_requests.png,upper_frame_data.csv;
- trajectory_001_300.png: allUAVs together,1-100/101-200/201-300; legacy1-80plot retained;
- evaluation_metrics.png: backlog through the entire actual eval and reward components;
- trace.json.gz,summary.json (both returns,serving mean/total,safety/length/backlog).

Training/loss/eval/safety plots remain; frame logs additionally contain selected charging
power,next physical status/full_pending,phase/counters. stage_events.jsonl tracks exact
phase transitions; lower logs distinguish frozen_mean from exploration actions.
Full checkpoint overwritten every10000frames,at stage boundaries,and graceful exit;
only a few named stage checkpoints are retained. The packer includes the latest5full evaluation timepoints, initial eval and stage-boundary evals by default.

## Resume, extend, package

```bash
CUDA_VISIBLE_DEVICES=0 python3 -u joint_training/staged_v3/train.py --resume joint_training/staged_v3/runs/upper_first_seed43/checkpoint.pt --device cuda --output joint_training/staged_v3/runs/upper_first_seed43
```

Resume restores stage,queue/full_pending,selected power,all optimizers/replay/pending
transition/partial PPO and RNG. It completes remaining TOTAL phase budgets. Do not use
--prepare-pretrained on resume. Old joint checkpoints intentionally rejected; use actors
to start this new experiment. Logs newer than checkpoint require NEW output directory.

To add4million MORE lower steps after completion, resume with --add-lower-steps 4000000.
--lower-steps sets a TOTAL phase target;--upper-updates sets a TOTAL upper update target.
--frames is an optional ADDITIONAL upper-frame cap for short tests, absent by default.
No automatic restart of upper phase after lower phase has begun.

```bash
python3 joint_training/staged_v3/pack_results.py joint_training/staged_v3/runs/upper_first_seed43
CUDA_VISIBLE_DEVICES="" python3 joint_training/staged_v3/pack_results.py joint_training/staged_v3/runs/upper_first_seed43 --critic
```

## Validation

tests/verify_staged.py: power/projection,release/queue,100 randomized old-control
equivalence cases (equal service energy and zero return to isolate scheduling),
no20steprefill,frozen parameter checks,critic-only warmup,phase completion,exactresume.
tests/upper_parity.py: full1024-frame historical PPO math/update equality.
tests/transfer_check.py:14->21zero-column logit preservation.
Actual128hidden lower actor imported in CUDA end-to-end smoke; upper smoke source is an
explicitly random fixture, NOT the unavailable local350actor. Server validates real350
weights before launch.300step plotting tested on real archived joint traces.

No formal long training was launched locally; no commit/push is performed automatically.
