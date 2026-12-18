# Joint dual actor transfer v1

From ~/Code/JV_UAV after commit/push/pull, in a NEW tmux session:

```bash
bash joint_training/run_dual_transfer_gpu3.sh
```

GPU3,4096000additional upperframes=4000PPOupdates; not a1-2hour wall-time cutoff.
Output joint_training/runs/joint_v2_dual_transfer_seed43. Existing lowerGPU0run and
previous joint runs are untouched. Do not launch a second process into the same output.

Sources:
- Upper ~/Code/P1_J/runs/fixed_g095_l095_seed46_entropy0.01_u4000/checkpoints/mappo_n6_decay4000.pt.
  Final100updates300archivedevals,100frames/no deaths,351-352serving(mean351.99).
  Server checks actual source metadata/config/plateau and14->21input transfer logits.
- Lower runs/reward_v10_return_fixed_v2_serial_seed43/policy_latest.pt, latest complete
  policy snapshot produced by the continuing standalone lower experiment. It can be
  slightly older than the training process's live step count. prepare_lower_transfer.py
  reads one atomic file version, validates shared-oldest/150sensors/age6000/map4000/
  target count/real energy/reward version/actor architecture, then fixes a small actor
  export in pretrained/dual_v1_lower with source SHA256 and source step report.
  A978000-step real uploaded actor passed local validation. The actual server snapshot
  is validated on server. No random fixture/test model is installed as a training source.

Both actors are trainable. Upper critic, lower twin critics/targets,alpha,optimizers,
replay,rollout and training/exploration counters start fresh. Upper gamma/lambda.95/.95,
fixedentropy.01;lowergamma.95 and originalepsilon.8->.1over100ksteps unchanged.
Only upper's7newreturnSOC columns initialize0; lower actor transfers with no resizing.
Synthetic/real observation packing equality and deterministic mean-action equality
are checked locally. No guarantee of unchanged behavior after fine-tuning in new physics.

Every full eval automatically writes into eval_FRAME/seed_SEED/:
- upper_soc.png, upper_counts.png, upper_timeline.png, upper_frame_data.csv;
- upper_requests.png, trajectory_01_80.png (allUAV2x2), evaluation_metrics.png;
- trace.json.gz and summary.json.
Initial/final full eval and every2000upperframes3seeds; every200frames light seed1001.
Plots stop at actual end rather than padding to100. No manual redraw or watcher needed
for this new process. Prior already-running process does not hot-load this change.

Resume after graceful Ctrl-C (do not rerun the preparation shell for resuming):

```bash
CUDA_VISIBLE_DEVICES=3 python3 -u joint_training/train.py --resume joint_training/runs/joint_v2_dual_transfer_seed43/checkpoint.pt --device cuda --frames 4096000 --output joint_training/runs/joint_v2_dual_transfer_seed43
```

--frames is an ADDITIONAL budget each invocation. Prepared lower source is deliberately
immutable; if you want a later standalone snapshot for another experiment, select a new
pretrained output directory and a new run directory instead of overwriting this source.
