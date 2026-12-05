"""Replay buffers. Actions are stored as *executed* (gripper snapped to 0/1/2).

`terminated` is stored for bootstrapping; time-limit truncation is NOT a terminal,
so truncated transitions still bootstrap from next_obs.
"""

from __future__ import annotations

import numpy as np
import torch


class ReplayBuffer:
    def __init__(self, obs_dim: int, act_dim: int, capacity: int):
        self.capacity, self.size, self.ptr = capacity, 0, 0
        self.obs = np.zeros((capacity, obs_dim), np.float32)
        self.act = np.zeros((capacity, act_dim), np.float32)
        self.rew = np.zeros((capacity,), np.float32)
        self.next_obs = np.zeros((capacity, obs_dim), np.float32)
        self.terminated = np.zeros((capacity,), np.float32)
        self.is_itv = np.zeros((capacity,), np.bool_)

    def __len__(self):
        return self.size

    def add(self, obs, act, rew, next_obs, terminated, is_itv=False):
        i = self.ptr
        self.obs[i], self.act[i], self.rew[i] = obs, act, rew
        self.next_obs[i], self.terminated[i], self.is_itv[i] = next_obs, terminated, is_itv
        self.ptr = (i + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def add_many(self, data: dict, is_itv=False):
        for j in range(len(data["rew"])):
            self.add(data["obs"][j], data["act"][j], data["rew"][j], data["next_obs"][j],
                     data["terminated"][j], is_itv)

    def sample_idx(self, n: int, rng: np.random.Generator):
        return rng.integers(0, self.size, size=n)

    def gather(self, idx):
        return dict(obs=self.obs[idx], act=self.act[idx], rew=self.rew[idx],
                    next_obs=self.next_obs[idx], terminated=self.terminated[idx])


def sample_mixed(demo: ReplayBuffer, online: ReplayBuffer, batch: int, rng, device) -> dict:
    """RLPD-style batch: half demo buffer, half online buffer (all demo if online is empty)."""
    if len(online) == 0:
        parts = [demo.gather(demo.sample_idx(batch, rng))]
    else:
        h = batch // 2
        parts = [demo.gather(demo.sample_idx(h, rng)), online.gather(online.sample_idx(batch - h, rng))]
    return {k: torch.as_tensor(np.concatenate([p[k] for p in parts]), device=device) for k in parts[0]}
