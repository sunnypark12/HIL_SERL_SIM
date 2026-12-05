"""RLPD (Ball et al. 2023), state-based, pytorch.

- SAC with tanh-Gaussian actor and automatic entropy tuning (target entropy = -act_dim)
- ensemble of N critics (one batched module), LayerNorm, target = min over a random
  subset of 2 target critics; actor maximises the ensemble mean (as in RLPD)
- UTD: `utd` critic updates per env step, one actor/temperature update
- networks work in a normalised action space [-1, 1]^4. buffer actions are env-space
  (gripper 0/1/2) and are normalised here; actor outputs are mapped back to env space.
"""

from __future__ import annotations

import copy
import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .env import ACT_HIGH, ACT_LOW, snap_action


def get_device(pref: str = "auto") -> torch.device:
    if pref != "auto":
        return torch.device(pref)
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")  # mps is slower than cpu for batch-1 acting; opt in with device: mps


class EnsembleLinear(nn.Module):
    def __init__(self, n: int, i: int, o: int):
        super().__init__()
        bound = 1 / math.sqrt(i)
        self.w = nn.Parameter(torch.empty(n, i, o).uniform_(-bound, bound))
        self.b = nn.Parameter(torch.empty(n, 1, o).uniform_(-bound, bound))

    def forward(self, x):  # x: (n, B, i)
        return torch.baddbmm(self.b, x, self.w)


class EnsembleLayerNorm(nn.Module):
    def __init__(self, n: int, h: int):
        super().__init__()
        self.g = nn.Parameter(torch.ones(n, 1, h))
        self.b = nn.Parameter(torch.zeros(n, 1, h))

    def forward(self, x):
        return F.layer_norm(x, x.shape[-1:]) * self.g + self.b


class CriticEnsemble(nn.Module):
    def __init__(self, n: int, in_dim: int, hidden: int = 256):
        super().__init__()
        self.n = n
        self.l1, self.n1 = EnsembleLinear(n, in_dim, hidden), EnsembleLayerNorm(n, hidden)
        self.l2, self.n2 = EnsembleLinear(n, hidden, hidden), EnsembleLayerNorm(n, hidden)
        self.l3 = EnsembleLinear(n, hidden, 1)

    def forward(self, obs, act):  # (B, .) -> (n, B)
        x = torch.cat([obs, act], -1).unsqueeze(0).expand(self.n, -1, -1)
        x = F.relu(self.n1(self.l1(x)))
        x = F.relu(self.n2(self.l2(x)))
        return self.l3(x).squeeze(-1)


class Actor(nn.Module):
    def __init__(self, obs_dim: int, act_dim: int, hidden: int = 256):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(obs_dim, hidden), nn.ReLU(), nn.Linear(hidden, hidden), nn.ReLU())
        self.mu = nn.Linear(hidden, act_dim)
        self.log_std = nn.Linear(hidden, act_dim)

    def forward(self, obs, deterministic=False, with_logp=True):
        h = self.net(obs)
        mu, log_std = self.mu(h), self.log_std(h).clamp(-5.0, 2.0)
        if deterministic:
            return torch.tanh(mu), None
        std = log_std.exp()
        u = mu + std * torch.randn_like(mu)
        a = torch.tanh(u)
        if not with_logp:
            return a, None
        logp = (-0.5 * ((u - mu) / std) ** 2 - log_std - 0.5 * math.log(2 * math.pi)).sum(-1)
        logp = logp - (2 * (math.log(2) - u - F.softplus(-2 * u))).sum(-1)
        return a, logp


class RLPDAgent:
    def __init__(self, obs_dim: int, act_dim: int, cfg: dict, device: torch.device):
        self.cfg, self.device = cfg, device
        self.gamma, self.tau = cfg["gamma"], cfg["tau"]
        self.n_subset = cfg["n_target_subset"]
        self.backup_entropy = cfg.get("backup_entropy", True)
        self.actor = Actor(obs_dim, act_dim, cfg["hidden"]).to(device)
        self.critic = CriticEnsemble(cfg["n_critics"], obs_dim + act_dim, cfg["hidden"]).to(device)
        self.critic_targ = copy.deepcopy(self.critic).requires_grad_(False)
        self.log_alpha = torch.tensor(math.log(cfg["init_temp"]), device=device, requires_grad=True)
        self.target_entropy = -float(act_dim)
        lr = cfg["lr"]
        self.opt_actor = torch.optim.Adam(self.actor.parameters(), lr=lr)
        self.opt_critic = torch.optim.Adam(self.critic.parameters(), lr=lr)
        self.opt_alpha = torch.optim.Adam([self.log_alpha], lr=lr)
        self._lo = torch.as_tensor(ACT_LOW, device=device)
        self._hi = torch.as_tensor(ACT_HIGH, device=device)

    # action space mapping
    def to_norm(self, a_env):
        return 2 * (a_env - self._lo) / (self._hi - self._lo) - 1

    def to_env(self, a_norm):
        return self._lo + (a_norm + 1) * 0.5 * (self._hi - self._lo)

    @property
    def alpha(self):
        return self.log_alpha.exp()

    @torch.no_grad()
    def act(self, obs: np.ndarray, deterministic: bool = False) -> np.ndarray:
        o = torch.as_tensor(obs, device=self.device).unsqueeze(0)
        a, _ = self.actor(o, deterministic=deterministic, with_logp=False)
        return self.to_env(a)[0].cpu().numpy()

    def update_critic(self, b: dict) -> dict:
        with torch.no_grad():
            na, nlogp = self.actor(b["next_obs"])
            q_all = self.critic_targ(b["next_obs"], na)
            idx = torch.randperm(q_all.shape[0], device=self.device)[: self.n_subset]
            q_next = q_all[idx].min(0).values
            if self.backup_entropy:
                q_next = q_next - self.alpha * nlogp
            y = b["rew"] + self.gamma * (1 - b["terminated"]) * q_next
        q = self.critic(b["obs"], self.to_norm(b["act"]))
        loss = ((q - y.unsqueeze(0)) ** 2).mean()
        self.opt_critic.zero_grad(set_to_none=True)
        loss.backward()
        self.opt_critic.step()
        with torch.no_grad():
            for p, pt in zip(self.critic.parameters(), self.critic_targ.parameters()):
                pt.lerp_(p, self.tau)
        return {"critic_loss": loss.item(), "q_mean": q.mean().item()}

    def update_actor(self, b: dict) -> dict:
        a, logp = self.actor(b["obs"])
        q = self.critic(b["obs"], a).mean(0)
        loss = (self.alpha.detach() * logp - q).mean()
        self.opt_actor.zero_grad(set_to_none=True)
        loss.backward()
        self.opt_actor.step()
        alpha_loss = -(self.log_alpha * (logp.detach() + self.target_entropy)).mean()
        self.opt_alpha.zero_grad(set_to_none=True)
        alpha_loss.backward()
        self.opt_alpha.step()
        return {"actor_loss": loss.item(), "alpha": self.alpha.item(), "entropy": -logp.mean().item()}

    def update(self, sample_fn, utd: int) -> dict:
        """utd critic updates on fresh batches, then one actor/temperature update."""
        for _ in range(utd):
            b = sample_fn()
            info = self.update_critic(b)
        info.update(self.update_actor(b))
        return info

    # uncertainty / criticality signals (logged in every arm; C's trigger uses one of them)
    @torch.no_grad()
    def signals(self, obs: np.ndarray, eq4_samples: int = 32, eq4_noise: float = 0.2) -> dict:
        """At the action the robot would execute deterministically (gripper snapped):
        sigma_q = std over critics, mean_q = mean over critics,
        eq4_var = paper eq. 4: variance of ensemble-mean Q under U[-c, c] action noise (normalised space)."""
        o = torch.as_tensor(obs, device=self.device).unsqueeze(0)
        a, _ = self.actor(o, deterministic=True, with_logp=False)
        a_exec = torch.as_tensor(snap_action(self.to_env(a)[0].cpu().numpy()), device=self.device)
        a_n = self.to_norm(a_exec).unsqueeze(0)
        q = self.critic(o, a_n)[:, 0]
        out = {"sigma_q": q.std().item(), "mean_q": q.mean().item()}
        if eq4_samples > 0:
            noise = (torch.rand(eq4_samples, a_n.shape[-1], device=self.device) * 2 - 1) * eq4_noise
            a_noisy = (a_n + noise).clamp(-1, 1)
            q_noisy = self.critic(o.expand(eq4_samples, -1), a_noisy).mean(0)
            out["eq4_var"] = q_noisy.var(unbiased=False).item()
        return out

    def state_dict(self):
        return {"actor": self.actor.state_dict(), "critic": self.critic.state_dict(),
                "critic_targ": self.critic_targ.state_dict(), "log_alpha": self.log_alpha.detach().cpu()}
