"""Scripted pick expert (the simulated human).

The phase is worked out from the current observation every step, so the expert can take
over mid-episode from any state. The only memory is a short counter that holds still for a
few steps after *it* closed the gripper (the fingers take ~3 steps to close).

Phases: retreat (too low and off-target: go up) -> approach (hover above cube) -> descend
-> close -> lift. If the gripper is closed without the cube in hand: release (open + go up).
"""

from __future__ import annotations

import numpy as np

from .env import GRIP_CLOSE, GRIP_OPEN, GRIP_STAY, IDX_CUBE, IDX_GRIP, IDX_TCP

HOVER_DZ = 0.06      # hover height above cube centre
XY_TOL = 0.006       # xy alignment needed before descending
XY_DESCEND_MAX = 0.015  # if lower than hover and further than this in xy, retreat up first
GRASP_DZ_TOL = 0.008 # tcp-cube z gap at which we close
IN_HAND_XY = 0.02
IN_HAND_Z = 0.025
CLOSE_WAIT = 3       # steps to hold still after closing
LIFT_DZ = 0.15       # lift target above table cube height (success needs 0.10)


class ScriptedExpert:
    def __init__(self, noise_std: float = 0.1, ee_step: float = 0.025, gain: float = 0.6, rng=None):
        self.noise_std = noise_std
        self.ee_step = ee_step
        self.gain = gain
        self.rng = rng if rng is not None else np.random.default_rng(0)
        self.close_count = CLOSE_WAIT
        self.phase = "none"

    def reset(self):
        """Call at episode start and at the start of every takeover."""
        self.close_count = CLOSE_WAIT  # don't wait unless we close the gripper ourselves
        self.phase = "none"

    def _move(self, target, tcp):
        return np.clip(self.gain * (target - tcp) / self.ee_step, -1.0, 1.0)

    def _plan(self, obs: np.ndarray, cnt: int):
        """(phase, xyz action, gripper, target xyz or None, new wait counter). Pure function of obs + cnt."""
        tcp, cube, closed = obs[IDX_TCP], obs[IDX_CUBE], obs[IDX_GRIP] > 0.5
        dxy = np.linalg.norm(cube[:2] - tcp[:2])
        dz = tcp[2] - cube[2]
        target = None

        if closed:
            in_hand = dxy < IN_HAND_XY and abs(dz) < IN_HAND_Z
            if not in_hand:
                phase, xyz, g = "release", np.array([0.0, 0.0, 1.0]), GRIP_OPEN
            elif cnt < CLOSE_WAIT:
                phase, xyz, g = "grasp_wait", np.zeros(3), GRIP_STAY
                cnt += 1
            else:
                target = np.array([tcp[0], tcp[1], LIFT_DZ + 0.02])
                phase, xyz, g = "lift", self._move(target, tcp), GRIP_STAY
        else:
            if dz < HOVER_DZ - 0.02 and dxy > XY_DESCEND_MAX:
                target = np.array([tcp[0], tcp[1], cube[2] + HOVER_DZ])
                phase, xyz, g = "retreat", self._move(target, tcp), GRIP_STAY
            elif dxy > XY_TOL:
                z = cube[2] + HOVER_DZ if dxy > XY_DESCEND_MAX else tcp[2]
                target = np.array([cube[0], cube[1], z])
                phase, xyz, g = "approach", self._move(target, tcp), GRIP_STAY
            elif dz > GRASP_DZ_TOL:
                target = np.array([cube[0], cube[1], cube[2]])
                phase, xyz, g = "descend", self._move(target, tcp), GRIP_STAY
            else:
                phase, xyz, g = "close", np.zeros(3), GRIP_CLOSE
                cnt = 0
        return phase, np.array([*xyz, g], dtype=np.float32), target, cnt

    def nominal(self, obs: np.ndarray, update: bool = True):
        """Noise-free action and phase. update=False leaves the wait counter alone
        (for callers that only want to know what the expert would do)."""
        phase, a, _, cnt = self._plan(obs, self.close_count)
        if update:
            self.close_count = cnt
            self.phase = phase
        return a, phase

    def subgoal(self, obs: np.ndarray):
        """What the expert would do right now if it took over (fresh, no wait counter):
        (phase, nominal action, phase target xyz or None). Used by the rule trigger (arm B)."""
        phase, a, target, _ = self._plan(obs, CLOSE_WAIT)
        return phase, a, target

    def act(self, obs: np.ndarray) -> np.ndarray:
        a, _ = self.nominal(obs, update=True)
        if self.noise_std > 0:
            a[:3] = np.clip(a[:3] + self.rng.normal(0.0, self.noise_std, 3), -1.0, 1.0)
        return a
