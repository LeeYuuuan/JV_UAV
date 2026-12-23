# Isolated v3 source map

Baseline copied from D:/VScode/JV_UAV/joint_training; original relative file hashes in
OLD_VERSION_HASHES.json. The original files are not edited by this version.

Upper source remains Paper1 six-UAV independent2-action MAPPO, selected seed46
gamma/lambda.95/.95,entropy.01,update4000. Actor14->21zero-column transfer preserved;
critic32->38fresh. read_paper1_actor and mathematical PPO implementation unchanged.
Historical1024-frame/4epoch/128minibatch CPU numerical parity remains exact.

Lower source remains standalone V10 shared-oldest fixed-return-v2. Same128hidden,
4headattention actor/twincritic;input pack and reward formulas unchanged from previous
joint version. Only SAC.update gained update_actor=False for critic-only warmup.
That path still soft-updates target critics, but never actor/alpha.

Changed active modules:
- charging_compat.py: n=1:600W,n=2:500Weach; full_pending deferred release;
  waiting leave/promotion before new requests,old ID-order for simultaneous new requests.
- combined.py: instantiate compatibility scene/energy/scheduler; reset queue/pending power.
  LowerView's existing charge projection reads the SAME selected frame power.
- learner.py: explicit upper/upper_finish_episode/critic_warmup/lower/complete states;
  actual weight freeze flags; deterministic frozen actors; fresh phase replay; counters/
  checkpoints/resume/event logs. Physical return/failure responsibility/rewards unchanged.
- train.py: long two-phase budgets without default frame cap; optional source preparation;
  stage-boundary fulleval/checkpoints, explicit continuation/extension,phase status.
- eval_extra.py/figures.py: preserve previous plots and add automatic serving-only plot
  and actual300-step trajectories in each full eval seed folder.
- vendor/jv_uav/config.py: accepts the descriptive paper1_fifo_deferred_release mode tag.

Reference charging file under tests is copied from the recorded old source after LF
normalization (SHA25652e20e47cbc827bdcc8a6f170434de76f6fadbc4e1413b0899ce201fb5e62cb2).
Only two low-level import annotations are replaced with object placeholders for portable
fixed-energy tests. It is NOT an active simulator or training dependency.

Preserved deliberate joint differences: actual trajectory energy/return time,100frame
episode,21/38upper interface,real-backlog upper reward and shared failure responsibility,
lowerterminaltail. See parent version's historical MERGE_CONTRACT for rationale; active
v3 code/config is self-contained and does not read any parent configuration at runtime.
