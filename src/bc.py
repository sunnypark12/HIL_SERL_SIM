"""Behaviour cloning learner for arm D (HG-DAgger, Kelly et al. 2019).

Same MLP trunk as the RLPD actor, deterministic tanh head, MSE on actions in the normalised
action space. Trained on the demo buffer, which in train.py also receives every intervention
transition, so it is exactly HG-DAgger's aggregated dataset (demos + expert labels from takeovers).
Policy-controlled transitions are never trained on.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn

from .env import ACT_HIGH, ACT_LOW

NAN_SIGNALS = {"sigma_q": float("nan"), "mean_q": float("nan"), "eq4_var": float("nan")}


class BCAgent:
    def __init__(self, obs_dim: int, act_dim: int, cfg: dict, device: torch.device):
        h = cfg["hidden"]
        self.device = device
        self.net = nn.Sequential(nn.Linear(obs_dim, h), nn.ReLU(), nn.Linear(h, h), nn.ReLU(),
                                 nn.Linear(h, act_dim), nn.Tanh()).to(device)
        self.opt = torch.optim.Adam(self.net.parameters(), lr=cfg["lr"])
        self._lo = torch.as_tensor(ACT_LOW, device=device)
        self._hi = torch.as_tensor(ACT_HIGH, device=device)

    def to_norm(self, a_env):
        return 2 * (a_env - self._lo) / (self._hi - self._lo) - 1

    def to_env(self, a_norm):
        return self._lo + (a_norm + 1) * 0.5 * (self._hi - self._lo)

    @torch.no_grad()
    def act(self, obs: np.ndarray, deterministic: bool = True) -> np.ndarray:
        o = torch.as_tensor(obs, device=self.device).unsqueeze(0)
        return self.to_env(self.net(o))[0].cpu().numpy()

    def update(self, sample_fn, n: int) -> dict:
        for _ in range(n):
            b = sample_fn()
            loss = ((self.net(b["obs"]) - self.to_norm(b["act"])) ** 2).mean()
            self.opt.zero_grad(set_to_none=True)
            loss.backward()
            self.opt.step()
        return {"bc_loss": loss.item()}

    def signals(self, obs, *args, **kwargs) -> dict:
        return dict(NAN_SIGNALS)  # no critics

    def state_dict(self):
        return {"bc": self.net.state_dict()}
