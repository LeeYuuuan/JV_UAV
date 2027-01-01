# staged_v5 source map

Baseline: installed joint_training/staged_v4. Separate checkpoint format joint_staged_v5; v4/v3 files are preserved.

New module code/upper_overdue.py computes the upper-only renewal bonus. Changed active files: code/combined.py (capture pre-clear age, actual collected events, add final-unit bonus); code/learner.py (step/frame/episode/update/eval logs and checkpoint format); code/figures.py (component/activity curves); configs/environment.yaml (four new overdue coefficients only); configs/joint.yaml (version label only); train.py (new output/version/banner/calibration provenance and component console output).

Unchanged from v4: all code/vendor files including Scene, scheduler, energy, failure responsibility, original UpperReward, observations, transfer and PPO; code/charging_compat.py, lower_agent.py, lower_reference.py, configs/lower.yaml and lower_standalone_source.yaml. The phase/rollout/SAC algorithms and original reward terms remain unchanged. combined.py changes only recording and final upper reward addition, verified with old/new physical snapshot parity.

Original Paper1 categorical action0=request transfer remains exact at zero-added columns. Actual actor feature dimension35; critic50. Historical PPO numerical update parity is verified at1024/4/128 with extended dimensions. Both original pretrained actor sources remain the same as v4; this is a fresh reward experiment, not an old-checkpoint resume. No formal training was launched locally.
