# Source map

Upper reference: D:/VScode/UAV_Joint_Simulation/reference_training/paper1_n6_decay4000/
- train_n6.py explicitly selects512hidden,4epochs,128minibatch,1024rollout,
  LR1e-4, gradient limits.5/2.0. notebook_core.py defines ActorNet/CriticNet/GAE/PPO.
- This is the independent6UAV categorical2action MAPPO, not64action experiment.
- The successful later comparison setting selected here is gamma.95,
  lambda.95, fixed entropy.01; it is not the old gamma.99/decaying-entropy run.
- Active implementation: code/vendor/jv_uav/rl/mappo.py and transfer.py, already
  numerically matched to historical Paper1. tests/reference_ppo.py contains the
  independent historical definitions (original source SHA256
  bfb378656209a9d45ea32f70c9ebab85dd5fd4d4a9355045e86bb2851bbfa5eb).
- code/vendor/paper1_notebook_core.py is an audit-only source snapshot, not the
  active entry point. Its former lower Zoo dependencies are not used.

Lower reference: D:/VScode/JV_UAV/experiments/lower_reward_targets_v10_beta/
- agent.py copied byte-for-byte to code/lower_agent.py: shared variable-serving
  queries, non-serving context, twin central critics, tanhGaussian SAC, alpha.
- config_shared_return_fixed_v2.yaml archived as configs/lower_standalone_source.yaml.
  configs/lower.yaml retains its network/reward/exploration settings, but disables
  cycle_reset, sets the real1000-step upper episode limit and2charging slots, and
  removes inactive random-dispatch controls. This is the
  latest fixed15/distance1.875 version being continued on server, not the old
  lower7.5/distance3.75 version or oldTop-K joint experiment.
- environment.py copied to code/lower_reference.py for observation/assignment/
  potential helpers. Its standalone step/reset/dispatch functions are NEVER
  used to evolve the joint scene. No random2-6dispatch or20-step full reset.

Physical runner: pinned copy of JV_UAV/src/jv_uav in code/vendor/jv_uav.
- Reviewed Scene -> UpperEnv ->10LowEnv steps ->frame-end settlement/release.
- New code/combined.py adapts V10 inputs/reward to that runner, using actual
  charging requests, real trajectory energy and real sensor backlog.
- FIFO replaces prior lowest-arrival-SOC scheduler priority; continuing charger
  retention and frame-end release semantics are retained. It implements the
  user's requested first-arrival rule rather than copying low-SOC sorting.
- FailureResponsibility reference_return_v1 uses the previously agreed inward
  reference, half inward distance and.01SOCmargin, mutually exclusive cost shares.

Root JV_UAV is the Git repository. joint_training/ is the new independent subtree.
No existing standalone, joint_topk, reference Paper1 or standalone output is edited.
