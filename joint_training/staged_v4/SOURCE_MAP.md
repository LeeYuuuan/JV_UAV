# staged_v4 source map

Baseline: installed joint_training/staged_v3 (matches workspace v3 source byte-for-byte at construction). This version changes upper reward and adds observable local-age summaries; separate checkpoint format joint_staged_v4. Original v3 source remains untouched.

Changed active files: configs/environment.yaml (upper reward/local ages); configs/joint.yaml (version/model input flag); code/vendor/jv_uav/upper_env.py (collection + post-backlog); rl/observations.py (observable local ages); rl/transfer.py (extra zero columns); rl/mappo.py (input dimensions only); code/learner.py (extra logs and format); code/figures.py (upper components/service-window eval); train.py (transfer/version/provenance).

Unchanged physics and lower learning: charging_compat.py, failure_responsibility.py, combined.py, low_env.py, low_runner.py, lower_agent.py, lower_reference.py, lower.yaml and phase/rollout algorithms. The new upper reward reads the existing executed lower collection terms; it does not alter lower rewards or sensor settlement.

Original Paper1 categorical action0=request transfer remains exact at zero-added columns. Actual actor feature dimension35; critic50. Historical PPO numerical update parity verified at1024/4/128 with extended dimensions.
