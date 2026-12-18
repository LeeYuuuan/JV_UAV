"""Exact function excerpts from the historical result source.
Source: Paper1 notebook_core.py, SHA256 bfb378656209a9d45ea32f70c9ebab85dd5fd4d4a9355045e86bb2851bbfa5eb.
Only imports and the CPU device binding were added to run independently.
"""
from __future__ import annotations
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from typing import Tuple
DEVICE = torch.device("cpu")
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

def _mean(x):
    return float(np.mean(x)) if len(x) else float("nan")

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
            team_advantage = advantage[frames, None]
            clipped = ratio.clamp(1.0 - cfg.clip_range, 1.0 + cfg.clip_range)
            policy_loss = -torch.minimum(ratio * team_advantage, clipped * team_advantage).mean()
            entropy = dist.entropy().mean()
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
