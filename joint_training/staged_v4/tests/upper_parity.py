from pathlib import Path
import sys, copy, json
from types import SimpleNamespace
import numpy as np
import torch
import yaml
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"code/vendor"))
from reference_ppo import ActorNet, CriticNet, compute_gae_and_returns, update_mappo
from jv_uav.rl.mappo import MAPPO, gae

torch.set_num_threads(1)
torch.manual_seed(123)
cfg = yaml.safe_load((Path(__file__).resolve().parents[1]/"configs/joint.yaml").read_text())["upper"]
jv = MAPPO(6, cfg, "cpu")
actor = ActorNet(35, 2, 512)
critic = CriticNet(50, 512)
actor.load_state_dict(jv.actor.state_dict())
critic.net.load_state_dict(jv.critic.state_dict())
opt_a = torch.optim.Adam(actor.parameters(), lr=cfg["actor_lr"])
opt_c = torch.optim.Adam(critic.parameters(), lr=cfg["critic_lr"])
old_cfg = SimpleNamespace(gamma=cfg["gamma"], gae_lambda=cfg["gae_lambda"],
    actor_lr=cfg["actor_lr"], critic_lr=cfg["critic_lr"], clip_range=cfg["clip"],
    value_coef=cfg["value_coef"], max_grad_norm_actor=cfg["max_grad_norm_actor"],
    max_grad_norm_critic=cfg["max_grad_norm_critic"], joint_actions=False,
    ppo_epochs=cfg["epochs"], minibatch_size=cfg["minibatch_frames"])

T=1024
soc = torch.rand(T, 6)*1.1-.1
statuses = torch.randint(0, 3, (T, 6))
status = torch.eye(4)[statuses]
occupancy = torch.rand(T, 2)
actor_obs = torch.cat([soc[:,None,:].expand(-1,6,-1), torch.eye(6)[None].expand(T,-1,-1), status,
                       occupancy[:,None,:].expand(-1,6,-1)], dim=-1)
critic_obs = torch.cat([torch.cat([soc[:,:,None],status],dim=-1).flatten(1),occupancy],dim=-1)
costs=torch.rand(T,6)*.3
actor_obs=torch.cat([actor_obs,costs[:,None,:].expand(-1,6,-1)],dim=-1)
critic_obs=torch.cat([critic_obs,costs],dim=-1)
local=torch.rand(T,12)
actor_obs=torch.cat([actor_obs,local[:,None,:].expand(-1,6,-1)],dim=-1)
critic_obs=torch.cat([critic_obs,local],dim=-1)
old_obs = jv.actor.old_features(actor_obs)
with torch.no_grad():
    old_dist=actor(old_obs)
    new_dist=jv._distribution(actor_obs)
    probabilities_error=float((old_dist.probs-new_dist.probs).abs().max())
    actions=old_dist.sample()
    logp=old_dist.log_prob(actions)
    values=critic(critic_obs)
    assert torch.equal(values,jv.critic(critic_obs).squeeze(-1))
    old_actions_rng=torch.get_rng_state().clone()
    old_actions=old_dist.sample()
    torch.set_rng_state(old_actions_rng)
    new_actions=new_dist.sample()
    assert torch.equal(old_actions,new_actions)
rewards=torch.randn(T)*2
# Multiple resets, including very short episodes; rollout ends in a live episode.
dones=torch.zeros(T)
dones[[2,8,99,156,199,299,399,402,499,599,699,799,899,999]]=1
bootstrap=3.7
old_adv,old_returns=compute_gae_and_returns(rewards,dones,values,cfg["gamma"],cfg["gae_lambda"],bootstrap)
new_adv,new_returns=gae(rewards,values,dones,bootstrap,cfg["gamma"],cfg["gae_lambda"])
assert torch.equal(old_adv,new_adv) and torch.equal(old_returns,new_returns)
old_rollout=[];new_rollout=[]
for t in range(T):
    old_rollout.append((old_obs[t],critic_obs[t],actions[t],logp[t],float(rewards[t]),bool(dones[t]),values[t]))
    new_rollout.append(dict(obs={"actor":actor_obs[t].numpy(),"critic":critic_obs[t].numpy()},
        action=(1-actions[t]).numpy().astype(np.int8),logp=logp[t].numpy(),value=float(values[t]),
        reward=float(rewards[t]),done=bool(dones[t])))
rng=torch.get_rng_state().clone()
old_metrics=update_mappo(actor,critic,opt_a,opt_c,old_cfg,old_rollout,bootstrap,cfg["entropy_coef"])
torch.set_rng_state(rng)
new_metrics=jv.update(new_rollout,bootstrap)
actor_error=max(float((actor.state_dict()[k]-v).abs().max()) for k,v in jv.actor.state_dict().items())
critic_error=max(float((critic.net.state_dict()[k]-v).abs().max()) for k,v in jv.critic.state_dict().items())
report=dict(T=T,epochs=cfg["epochs"],minibatch_frames=cfg["minibatch_frames"],
    gamma=cfg["gamma"],gae_lambda=cfg["gae_lambda"],entropy=cfg["entropy_coef"],
    initial_probability_max_abs_error=probabilities_error,sampled_actions_identical=True,
    gae_max_abs_error=float((old_adv-new_adv).abs().max()),returns_max_abs_error=float((old_returns-new_returns).abs().max()),
    actor_parameters_after_update_max_abs_error=actor_error,critic_parameters_after_update_max_abs_error=critic_error,
    old_metrics=old_metrics,new_metrics=new_metrics)
Path(__file__).with_name("upper_parity.json").write_text(json.dumps(report,indent=2))
print(json.dumps({k:v for k,v in report.items() if not k.endswith("metrics")},indent=2))
assert actor_error==0 and critic_error==0
for old_key,new_key in [("actor_loss","mappo_actor_loss"),("critic_loss","mappo_value_loss"),("policy_loss","mappo_policy_loss"),("entropy","mappo_entropy")]:
    assert np.isclose(old_metrics["ppo"][old_key],new_metrics[new_key],rtol=0,atol=1e-10)
print("PASS: historical PPO and JV PPO have identical CPU parameter updates.")
