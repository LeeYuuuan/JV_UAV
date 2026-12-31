"""Notebook definitions preserved; only episode IO hook added. See README.md."""
from __future__ import annotations
import os, sys, time, math, random
from dataclasses import dataclass
from copy import deepcopy
from typing import Tuple, Dict, List
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from src.env.charging_env import ChargingEnvMultiFIFO, ChargingUAV
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
DEVICE = torch.device("cpu")
EPISODE_CALLBACK = None
ROLLOUT_CALLBACK = None
EVALUATION_CALLBACK = None
# Notebook cell 6

# ============================
# 2) MAPPO networks and config (same as final_one (2).ipynb)
# ============================

@dataclass
class MAPPOConfig:
    gamma: float = 0.99
    gae_lambda: float = 0.95

    actor_lr: float = 3e-4
    critic_lr: float = 3e-4

    clip_range: float = 0.2
    entropy_coef: float = 0.01
    value_coef: float = 0.5
    max_grad_norm_actor: float = 0.5
    max_grad_norm_critic: float = 2.0

    joint_actions: bool = False
    num_updates: int = 350
    actor_hidden_dim: int = 256
    critic_hidden_dim: int = 256

    ppo_epochs: int = 6
    minibatch_size: int = 4096

    log_interval: int = 10
    eval_interval: int = 50

    rollout_len: int = 2048

    save_path: str = "checkpoints/charging/mappo_charging_n6/low_sigma/ckpt.pt"


class ActorNet(nn.Module):
    def __init__(self, obs_dim: int, n_actions: int = 2, hidden_dim: int = 512):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim, hidden_dim), nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim), nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim), nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim), nn.ReLU(),
        )
        self.logits = nn.Linear(hidden_dim, n_actions)

    def forward(self, obs: torch.Tensor) -> torch.distributions.Categorical:
        x = self.net(obs)
        logits = self.logits(x)
        return torch.distributions.Categorical(logits=logits)


class JointActorNet(ActorNet):
    """Choose one fleet-wide charging request mask."""

    def __init__(self, obs_dim: int, n_uav: int, hidden_dim: int):
        super().__init__(obs_dim, 1 << n_uav, hidden_dim)
        masks = (torch.arange(1 << n_uav)[:, None] >> torch.arange(n_uav)) & 1
        self.register_buffer("request_masks", masks, persistent=False)

    def environment_actions(self, action):
        # A set bit requests charge. The environment encodes a request as 0.
        return 1 - self.request_masks[action]

    def request_probabilities(self, dist):
        return dist.probs @ self.request_masks.to(dist.probs.dtype)


class CriticNet(nn.Module):
    def __init__(self, obs_dim: int, hidden_dim: int = 256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim, hidden_dim), nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim), nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim), nn.ReLU(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        return self.net(obs).squeeze(-1)


# Notebook cell 7

# ============================
# 3) GAE + action helpers
# ============================

@torch.no_grad()
def select_actions(actor: ActorNet, actor_obs: np.ndarray, deterministic: bool = False):
    obs_t = torch.as_tensor(actor_obs, dtype=torch.float32, device=DEVICE)  # (n_uav, obs_dim)
    dist = actor(obs_t)
    if deterministic:
        actions = torch.argmax(dist.logits, dim=-1)
    else:
        actions = dist.sample()
    logp = dist.log_prob(actions)
    if isinstance(actor, JointActorNet):
        actions = actor.environment_actions(actions)
    return actions.detach().cpu().numpy().astype(np.int64), logp


def compute_gae_and_returns(
    rewards: torch.Tensor,  # [T]
    dones: torch.Tensor,    # [T]
    values: torch.Tensor,   # [T]
    gamma: float,
    gae_lambda: float,
    bootstrap_value: float = 0.0,
) -> Tuple[torch.Tensor, torch.Tensor]:
    T = rewards.size(0)
    advantages = torch.zeros(T, device=rewards.device)
    last_gae = 0.0
    for t in reversed(range(T)):
        # dones[t] describes the transition from state t to state t+1.
        next_non_terminal = 1.0 - dones[t]
        next_value = bootstrap_value if t == T - 1 else values[t + 1]
        delta = rewards[t] + gamma * next_value * next_non_terminal - values[t]
        last_gae = delta + gamma * gae_lambda * next_non_terminal * last_gae
        advantages[t] = last_gae
    returns = advantages + values
    return advantages, returns


# Notebook cell 8
import numpy as np
import matplotlib.pyplot as plt
import torch

@torch.no_grad()
def eval_and_render(env, actor, *, n_episodes=3, max_steps=400, render=True, title_prefix="EVAL"):
    """
    Evaluate deterministic policy for n_episodes.
    - Returns (eval_ret, eval_buf) as episode-averaged metrics
    - If render=True, render the SAME 4 figures (only for the 1st eval episode):
        1) Buffer Metric
        2) Battery Traces
        3) UAVs Serving Count
        4) Serving count bar + buf_metric line (twin axis)

    Requirements:
      env.reset() -> obs_dict with keys: actor_obs, critic_obs
      env.step(actions_np) -> obs_dict, r, done, info
      env.history contains: buf_metric, battery, status
    """
    eval_rets = []
    eval_bufs = []
    eval_steps = 0
    serving_total = 0
    full_survival_trials = 0

    for k in range(int(n_episodes)):
        obs = env.reset()
        total_r = 0.0
        done = False
        t = 0

        while (not done) and (t < int(max_steps)):
            policy_obs = obs["critic_obs"] if isinstance(actor, JointActorNet) else obs["actor_obs"]
            a_np, _ = select_actions(actor, policy_obs, deterministic=True)
            obs, r, done, info = env.step(a_np)
            total_r += float(r)
            t += 1

        # metrics from env.history (robust)
        buf = np.asarray(env.history.get("buf_metric", []), dtype=np.float32)  # (T,)
        avg_buf = float(buf.mean()) if buf.size > 0 else 0.0

        eval_rets.append(total_r)
        eval_bufs.append(avg_buf)
        batt = np.asarray(env.history.get("battery", []), dtype=np.float32)   # (T+1, n_uav)
        status = np.asarray(env.history.get("status", []), dtype=np.int32)    # (T+1, n_uav)

        n_uav = batt.shape[1] if batt.ndim == 2 else 0
        T = buf.shape[0]

        # align to step-indexed series
        batt_t = batt[1:1+T] if batt.ndim == 2 and batt.shape[0] >= (T+1) else batt[:T]
        status_t = status[1:1+T] if status.ndim == 2 and status.shape[0] >= (T+1) else status[:T]

        serving_cnt = (status_t == 0).sum(axis=1).astype(np.int32) if status_t.ndim == 2 else np.zeros((T,), np.int32)
        trial_serving = int(serving_cnt.sum())
        death = bool((status_t[-1] == 3).any()) if t else False
        eval_steps += t
        serving_total += trial_serving
        full_survival_trials += int(t == max_steps and not death)
        if globals().get("EVAL_DIAGNOSTICS_CALLBACK") is not None:
            EVAL_DIAGNOSTICS_CALLBACK(dict(label=title_prefix, rendered=render, trial=k,
                steps=t, reward=float(total_r), death=death,
                serving_mean=trial_serving / t if t else 0.0,
                serving_total=trial_serving, backlog=avg_buf))
        # render only first eval episode
        if render and k == 0:

            # 1) Buffer Metric
            plt.figure()
            plt.title(f"{title_prefix} Buffer Metric")
            plt.plot(buf)
            plt.xlabel("Timestep")
            plt.ylabel("buf_metric")
            plt.grid(True, alpha=0.3)
            plt.show()

            # 2) Battery Traces
            plt.figure()
            plt.title("Battery Traces")
            for i in range(n_uav):
                plt.plot(batt_t[:, i], label=f"UAV{i}")
            plt.xlabel("Step")
            plt.ylabel("Battery Level")
            plt.grid(True, alpha=0.3)
            plt.legend(loc="best")
            plt.show()

            # 3) UAVs Serving Count
            plt.figure()
            plt.title("UAVs Serving Count")
            plt.plot(serving_cnt)
            plt.xlabel("Step")
            plt.ylabel("#SERVING")
            plt.grid(True, alpha=0.3)
            plt.show()

            # 4) Serving bar + buf line (twin axis)
            fig, ax1 = plt.subplots()
            ax1.bar(np.arange(T), serving_cnt, alpha=0.35, label="Serving UAV count")
            ax1.set_xlabel("Frame")
            ax1.set_ylabel("serving UAV count")

            ax2 = ax1.twinx()
            ax2.plot(buf, label="buf_metric")
            ax2.set_ylabel("sensor backlog")

            h1, l1 = ax1.get_legend_handles_labels()
            h2, l2 = ax2.get_legend_handles_labels()
            ax1.legend(h1 + h2, l1 + l2, loc="upper left")
            ax1.grid(True, alpha=0.25)
            plt.show()

    return dict(
        eval_return=float(np.mean(eval_rets)),
        eval_buf=float(np.mean(eval_bufs)),
        serving_mean=serving_total / eval_steps if eval_steps else 0.0,
        serving_total_mean=serving_total / n_episodes,
        full_survival_trials=full_survival_trials,
        trials=n_episodes,
    )


# Notebook cell 9

# ============================
# 4) Evaluation
# ============================

@torch.no_grad()
def eval_policy(env: ChargingEnvMultiFIFO, actor: ActorNet, n_episodes: int = 3) -> Tuple[float, float]:
    rets, bufs = [], []
    for _ in range(int(n_episodes)):
        obs = env.reset()
        actor_obs = obs["actor_obs"]
        done = False
        ret = 0.0
        buf_list = []
        while not done:
            actions_np, _ = select_actions(actor, actor_obs, deterministic=True)
            with torch.no_grad():
                probabilities = actor(torch.as_tensor(actor_obs_t, dtype=torch.float32, device=DEVICE)).probs.cpu().numpy()
            before_battery = list(env._snapshot_battery())
            before_status = list(env._snapshot_status())
            obs2, r, done, info = env.step(actions_np)
            diagnostic_steps.append(dict(step=t+1, p_charge=probabilities[:,0].tolist(),
                actions=actions_np.tolist(), soc_before=before_battery, status_before=before_status,
                allocated_status=info["allocated_status"], status_after=list(env._snapshot_status()),
                soc_after=list(env._snapshot_battery()), reward=float(r), backlog=float(info["buf_metric"]),
                done=bool(done)))
            ret += float(r)
            buf_list.append(float(info.get("buf_metric", 0.0)))
            actor_obs = obs2["actor_obs"]
        rets.append(ret)
        bufs.append(float(np.mean(buf_list)) if len(buf_list) > 0 else 0.0)
    return float(np.mean(rets)), float(np.mean(bufs))


# Notebook cell 10
import torch
import numpy as np

@torch.no_grad()
def eval_actor_stats(actor, env, n_steps=200, deterministic=False):
    """
    Rollout in eval mode and collect actor distribution stats.
    Works for Categorical policies.
    """
    actor.eval()
    obs = env.reset()
    actor_obs_t = obs["actor_obs"]

    entropies = []
    probs0 = []     # P(action=0)
    max_probs = []  # max_a P(a)
    actions = []

    for _ in range(n_steps):
        obs_t = torch.as_tensor(actor_obs_t, dtype=torch.float32, device=DEVICE)
        dist = actor(obs_t)  # should return Categorical
        p = dist.probs  # (n_uav, n_actions)

        entropies.append(dist.entropy().detach().cpu().numpy())      # (n_uav,)
        probs0.append(p[:, 0].detach().cpu().numpy())               # (n_uav,)
        max_probs.append(p.max(dim=-1).values.detach().cpu().numpy())# (n_uav,)

        if deterministic:
            a = torch.argmax(p, dim=-1)
        else:
            a = dist.sample()
        actions.append(a.detach().cpu().numpy())

        obs2, r, done, info = env.step(a.cpu().numpy())
        actor_obs_t = obs2["actor_obs"]
        if done:
            break

    entropies = np.concatenate(entropies, axis=0)  # (steps*n_uav,)
    probs0 = np.concatenate(probs0, axis=0)
    max_probs = np.concatenate(max_probs, axis=0)
    actions = np.concatenate(actions, axis=0)

    stats = {
        "entropy_mean": float(entropies.mean()),
        "entropy_std": float(entropies.std()),
        "p0_mean": float(probs0.mean()),
        "p0_std": float(probs0.std()),
        "maxp_mean": float(max_probs.mean()),
        "maxp_std": float(max_probs.std()),
        "action0_frac": float((actions == 0).mean()),
        "action1_frac": float((actions == 1).mean()),
    }
    actor.train()
    return stats


# Notebook cell 11
# ============================
# 5) Training loop (MAPPO)
# ============================

import os
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

# NOTE:
# - I removed: `from multiprocessing.util import debug`
#   because you use `debug = {...}` as a dict below and it would shadow the import.
# - No training logic changed. Only added: debug summary + printing at your existing print points.

def _mean(x):
    return float(np.mean(x)) if len(x) else float("nan")

def _dbg_summary(debug: dict):
    return {
        "pi_loss": _mean(debug["actor_loss"]),
        "vf_loss": _mean(debug["critic_loss"]),
        "ent": _mean(debug["entropy"]),
        "kl": _mean(debug["approx_kl"]),
        "clip": _mean(debug["clipfrac"]),
        "r_mu": _mean(debug["ratio_mean"]),
        "r_mx": _mean(debug["ratio_max"]),
        "v_mu": _mean(debug["v_pred_mean"]),
        "ret_mu": _mean(debug["v_target_mean"]),
    }


def train_mappo_charging(env: ChargingEnvMultiFIFO, cfg: MAPPOConfig, resume=None):
    obs_dict = env.reset()
    actor_obs = obs_dict["actor_obs"]
    critic_obs = obs_dict["critic_obs"]

    n_uav = int(actor_obs.shape[0])
    actor_obs_dim = int(actor_obs.shape[1])
    critic_obs_dim = int(critic_obs.shape[0])

    assert (n_uav, actor_obs_dim, critic_obs_dim) == (6, 14, 32), "Expected six-UAV source interface"
    print(f"[INIT] n_uav={n_uav}, actor_obs_dim={actor_obs_dim}, critic_obs_dim={critic_obs_dim}")

    if cfg.joint_actions:
        actor = JointActorNet(critic_obs_dim, n_uav, cfg.actor_hidden_dim).to(DEVICE)
    else:
        actor = ActorNet(actor_obs_dim, n_actions=2, hidden_dim=cfg.actor_hidden_dim).to(DEVICE)
    critic = CriticNet(obs_dim=critic_obs_dim, hidden_dim=cfg.critic_hidden_dim).to(DEVICE)

    opt_actor = torch.optim.Adam(actor.parameters(), lr=float(cfg.actor_lr))
    opt_critic = torch.optim.Adam(critic.parameters(), lr=float(cfg.critic_lr))

    logs = {"train_return": [], "eval_return": [], "eval_buf": [],
            "eval_serving_mean": [], "eval_summary": [], "rollout": []}
    rollout = []
    rollout_serving_total = 0
    episode_steps = []
    ep = 1
    total_frames = 0
    pending_eval = None
    if resume is not None:
        actor.load_state_dict(resume["actor"])
        critic.load_state_dict(resume["critic"])
        state = resume["resume"]
        opt_actor.load_state_dict(state["actor_optimizer"])
        opt_critic.load_state_dict(state["critic_optimizer"])
        logs = state["logs"]
        ep = state["episode"]
        total_frames = state["total_frames"]
        episode_steps = state["episode_steps"]
        rollout = [tuple(v.to(DEVICE) if torch.is_tensor(v) else v for v in row)
                   for row in state["rollout"]]
        rollout_serving_total = state["rollout_serving_total"]
        world = state["environment"]
        env.t = world["t"]
        env.wait_queue = world["wait_queue"]
        env.uavs = [ChargingUAV(u["battery"]) for u in world["uavs"]]
        for uav, saved in zip(env.uavs, world["uavs"]):
            vars(uav).update(saved)
        env.history = world["history"]
        env.traces = world["traces"]
        env.pending_return_energy[:] = world["pending_return_energy"]
        env.pending_outbound_energy[:] = world["pending_outbound_energy"]
        obs_dict = env.get_obs_all()
        random.setstate(state["python_rng"])
        kind, keys, pos, has_gauss, cached = state["numpy_rng"]
        np.random.set_state((kind, np.asarray(keys, dtype=np.uint32), pos, has_gauss, cached))
        torch.set_rng_state(state["torch_rng"])
        if DEVICE.type == "cuda":
            torch.cuda.set_rng_state(state["cuda_rng"], DEVICE)
    while len(logs["rollout"]) < cfg.num_updates:
        critic_obs = torch.as_tensor(obs_dict["critic_obs"], dtype=torch.float32, device=DEVICE)
        actor_obs = critic_obs if cfg.joint_actions else torch.as_tensor(
            obs_dict["actor_obs"], dtype=torch.float32, device=DEVICE
        )
        with torch.no_grad():
            dist = actor(actor_obs)
            actions = dist.sample()
            logp = dist.log_prob(actions)
            value = critic(critic_obs.unsqueeze(0)).squeeze(0)
            if cfg.joint_actions:
                probabilities = actor.request_probabilities(dist).cpu().tolist()
                action_list = actor.environment_actions(actions).cpu().tolist()
                joint_trace = dict(joint_action=actions.item(), joint_probabilities=dist.probs.cpu().tolist())
            else:
                probabilities = dist.probs[:, 0].cpu().tolist()
                action_list = actions.cpu().tolist()
                joint_trace = {}

        before_battery = list(env._snapshot_battery())
        before_status = list(env._snapshot_status())
        obs_dict, reward, done, info = env.step(np.asarray(action_list, dtype=np.int64))
        total_frames += 1
        episode_steps.append(dict(
            step=len(episode_steps) + 1, rollout_index=len(logs["rollout"]) + 1,
            p_charge=probabilities, actions=action_list,
            soc_before=before_battery, status_before=before_status,
            allocated_status=info["allocated_status"], status_after=list(env._snapshot_status()),
            soc_after=list(env._snapshot_battery()), reward=float(reward),
            backlog=float(info["buf_metric"]), done=bool(done),
            **joint_trace,
        ))
        rollout.append((actor_obs, critic_obs, actions, logp, float(reward), bool(done), value))
        rollout_serving_total += episode_steps[-1]["status_after"].count(0)

        if len(rollout) == cfg.rollout_len:
            bootstrap = 0.0
            if not done:
                with torch.no_grad():
                    next_obs = torch.as_tensor(obs_dict["critic_obs"], dtype=torch.float32, device=DEVICE)
                    bootstrap = critic(next_obs.unsqueeze(0)).item()
            entropy_coef = (
                max(0.001, 0.05 * (1 - ep / 3000.0))
                if cfg.entropy_coef == "decay" else float(cfg.entropy_coef)
            )
            metrics = update_mappo(actor, critic, opt_actor, opt_critic, cfg,
                                   rollout, bootstrap, entropy_coef)
            metrics.update(
                update=len(logs["rollout"]) + 1, episode=ep, total_frames=total_frames,
                phase="fixed_rollout",
                serving_mean=rollout_serving_total / len(rollout),
                rollout_T=len(rollout), terminal_frames=sum(row[5] for row in rollout),
                ends_mid_episode=not done, bootstrap_value=bootstrap, entropy_coef=entropy_coef,
            )
            logs["rollout"].append(metrics)
            rollout.clear()
            rollout_serving_total = 0
            if ROLLOUT_CALLBACK is not None:
                ROLLOUT_CALLBACK(metrics)
            update = metrics["update"]
            if update % cfg.log_interval == 0 or update == cfg.num_updates:
                ppo = metrics["ppo"]
                print(f"[update={update:04d}/{cfg.num_updates}] rollout_T={metrics['rollout_T']} "
                      f"frames={total_frames} train_serving_mean={metrics['serving_mean']:.2f} "
                      f"pi_loss={ppo['actor_loss']:.4f} "
                      f"vf_loss={ppo['critic_loss']:.4f} ent={ppo['entropy']:.3f} "
                      f"ent_coef={entropy_coef:.4f}", flush=True)
            if update % cfg.eval_interval == 0 or update == cfg.num_updates:
                pending_eval = update

        if done:
            logs["train_return"].append(sum(row["reward"] for row in episode_steps))
            if globals().get("DIAGNOSTICS_CALLBACK") is not None:
                DIAGNOSTICS_CALLBACK(ep, episode_steps)
            if EPISODE_CALLBACK is not None:
                EPISODE_CALLBACK(ep, logs, len(episode_steps), total_frames, len(rollout))
            episode_steps = []

        finished = len(logs["rollout"]) == cfg.num_updates
        # Evaluation uses the same simulator. Wait for a natural reset during
        # training. At the final update no training state needs to be resumed.
        if pending_eval is not None and (done or finished):
            evaluation = eval_and_render(
                deepcopy(env) if env.fixed_serving_energy is not None else env,
                actor, n_episodes=3, max_steps=env.episode_len,
                render=True, title_prefix=f"EVAL@{pending_eval:04d}",
            )
            logs["eval_summary"].append(dict(update=pending_eval, **evaluation))
            for key in ("eval_return", "eval_buf"):
                logs[key].append((pending_eval, evaluation[key]))
            logs["eval_serving_mean"].append((pending_eval, evaluation["serving_mean"]))
            print(f"[eval update={pending_eval:04d}] eval_ret={evaluation['eval_return']:.3f} "
                  f"eval_buf={evaluation['eval_buf']:.3f} "
                  f"eval_serving_mean={evaluation['serving_mean']:.2f} "
                  f"serving_total_mean={evaluation['serving_total_mean']:.1f} "
                  f"full_survival={evaluation['full_survival_trials']}/{evaluation['trials']}",
                  flush=True)
            evaluated_episode = ep
            evaluated_update = pending_eval
            pending_eval = None
        else:
            evaluated_update = None

        if done and (not finished or env.fixed_serving_energy is not None):
            ep += 1
            obs_dict = env.reset()

        if evaluated_update is not None and EVALUATION_CALLBACK is not None:
            state = None
            if env.fixed_serving_energy is not None:
                kind, keys, pos, has_gauss, cached = np.random.get_state()
                state = dict(
                    actor_optimizer=opt_actor.state_dict(), critic_optimizer=opt_critic.state_dict(),
                    logs=logs, episode=ep, total_frames=total_frames, episode_steps=episode_steps,
                    rollout=rollout, rollout_serving_total=rollout_serving_total,
                    environment=dict(
                        t=env.t, wait_queue=env.wait_queue, uavs=[vars(uav) for uav in env.uavs],
                        history=env.history, traces=env.traces,
                        pending_return_energy=env.pending_return_energy.tolist(),
                        pending_outbound_energy=env.pending_outbound_energy.tolist(),
                    ),
                    python_rng=random.getstate(), numpy_rng=(kind, keys.tolist(), pos, has_gauss, cached),
                    torch_rng=torch.get_rng_state(),
                    cuda_rng=torch.cuda.get_rng_state(DEVICE) if DEVICE.type == "cuda" else None,
                )
            EVALUATION_CALLBACK(evaluated_update, evaluated_episode, actor, critic, logs, cfg, state)

    return actor, critic, logs


def update_mappo(actor, critic, opt_actor, opt_critic, cfg, rollout, bootstrap, entropy_coef):
    actor_obs, critic_obs, actions, old_logp, rewards, dones, values = zip(*rollout)
    actor_obs = torch.stack(actor_obs)
    critic_obs = torch.stack(critic_obs)
    actions = torch.stack(actions)
    old_logp = torch.stack(old_logp)
    rewards = torch.tensor(rewards, dtype=torch.float32, device=DEVICE)
    dones = torch.tensor(dones, dtype=torch.float32, device=DEVICE)
    values = torch.stack(values)
    advantage, targets = compute_gae_and_returns(
        rewards, dones, values, cfg.gamma, cfg.gae_lambda, bootstrap_value=bootstrap,
    )
    if advantage.numel() > 1:
        advantage = (advantage - advantage.mean()) / (advantage.std(unbiased=False) + 1e-8)

    debug = {key: [] for key in (
        "actor_loss", "critic_loss", "policy_loss", "weighted_entropy", "entropy",
        "approx_kl", "clipfrac", "v_pred_mean", "v_target_mean",
    )}
    for _ in range(cfg.ppo_epochs):
        order = torch.randperm(len(rollout), device=DEVICE)
        for frames in order.split(cfg.minibatch_size):
            dist = actor(actor_obs[frames])
            log_ratio = dist.log_prob(actions[frames]) - old_logp[frames]
            ratio = log_ratio.exp()
            team_advantage = advantage[frames] if cfg.joint_actions else advantage[frames, None]
            clipped = ratio.clamp(1.0 - cfg.clip_range, 1.0 + cfg.clip_range)
            policy_loss = -torch.minimum(ratio * team_advantage, clipped * team_advantage).mean()
            entropy = dist.entropy().mean()
            if cfg.joint_actions:
                # Match the reference entropy scale per UAV.
                entropy = entropy / actor.request_masks.shape[1]
            actor_loss = policy_loss - entropy_coef * entropy

            opt_actor.zero_grad()
            actor_loss.backward()
            nn.utils.clip_grad_norm_(actor.parameters(), cfg.max_grad_norm_actor)
            opt_actor.step()

            predicted = critic(critic_obs[frames])
            critic_loss = F.mse_loss(predicted, targets[frames])
            opt_critic.zero_grad()
            (cfg.value_coef * critic_loss).backward()
            nn.utils.clip_grad_norm_(critic.parameters(), cfg.max_grad_norm_critic)
            opt_critic.step()

            debug["actor_loss"].append(actor_loss.item())
            debug["policy_loss"].append(policy_loss.item())
            debug["weighted_entropy"].append(entropy_coef * entropy.item())
            debug["entropy"].append(entropy.item())
            debug["critic_loss"].append(critic_loss.item())
            debug["approx_kl"].append((ratio - 1.0 - log_ratio).mean().item())
            debug["clipfrac"].append(((ratio - 1.0).abs() > cfg.clip_range).float().mean().item())
            debug["v_pred_mean"].append(predicted.mean().item())
            debug["v_target_mean"].append(targets[frames].mean().item())

    var = targets.var(unbiased=False).item()
    return dict(
        ppo={key: _mean(samples) for key, samples in debug.items()},
        minibatches=len(debug["actor_loss"]),
        return_std=var ** 0.5,
        explained_variance=1 - (targets - values).var(unbiased=False).item() / var if var > 1e-12 else None,
    )
