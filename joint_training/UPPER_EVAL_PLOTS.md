# Backfill upper evaluation figures without restarting training

From the JV_UAV repository root:

```bash
python3 joint_training/redraw_upper_eval.py joint_training/runs/joint_v1_seed43
```

For a quick snapshot while training is still running:

```bash
python3 joint_training/redraw_upper_eval.py joint_training/runs/joint_v1_seed43 --latest
```

New full evals generate these figures automatically inside RUN/eval_FRAME/seed_SEED/.
Manual script default is now the SAME eval/seed directory; --output can select a separate root.
- upper_soc.png: all UAVs' actual frame-boundary SOC, including initial state0.
- upper_counts.png: allocated serving/waiting/charging/dead counts, charging requests,
  actual lower-step mean serving count, cumulative service.
- upper_timeline.png: charging probability, allocation status and end-of-frame SOC.
- upper_frame_data.csv: numerical values used in those figures; SOC fractions0-1.
- index.json: source trace paths, evaluation lengths, service totals and skipped incomplete files.

The x axis is upper frame, at most100;10physical lower steps per normal frame.
Failed evaluations stop at their actual length; no padding to100 or interpolated missing frames.
Allocated roles describe the start-of-frame schedule, not the final physical state.
Actual service uses recorded per-low-step action_ids; cumulative service divided by10
accounts for a partially executed final upper frame. All completed full evals are processed;
--latest chooses the most recent complete trace for each seed. No checkpoint, GPU,
optimizer, policy execution or training RNG is accessed. Outputs are separate from the
training process's figures. One postprocessing process per output directory at a time.

Full eval traces were already saved initially, finally and every2000training frames.
Light evals every200frames saved summary metrics only and cannot retrospectively yield
per-frame SOC/action plots. Incomplete gzip files being written are skipped; rerun later.
Fetch this script via git pull while training continues, or run after training finishes.
