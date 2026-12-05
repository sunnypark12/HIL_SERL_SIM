"""Pick-cube env: gym_hil base + EE action wrapper + 3-way gripper snap + flat 21-d obs.

Facts this file relies on (checked in gym_hil 0.1.14 source and in the sim):
- gym_hil's own cube spawn uses the *global* np.random, so we disable it and place
  the cube ourselves from a seeded rng (training) or an explicit position (eval).
- gripper action is a change: ctrl = clip(ctrl + (a - 1), 0, 1). a=2 closes, a=0 opens,
  a=1 stays. raw gripper obs is the command (0 or 255); we rescale it to 0/1.
- episode ends: success or cube out of bounds -> terminated. 100-step limit -> truncated.
"""

from __future__ import annotations

import gymnasium as gym
import mujoco
import numpy as np

import gym_hil  # noqa: F401  (registers env ids)
from gym_hil.envs import panda_pick_gym_env as _pick_mod
from gym_hil.wrappers.hil_wrappers import EEActionWrapper

ENV_ID = "gym_hil/PandaPickCubeBase-v0"
DEFAULT_SPAWN = ((0.3, -0.15), (0.5, 0.15))  # gym_hil's own sampling bounds

OBS_DIM = 21
ACT_DIM = 4
# flat obs layout: qpos 0:7 | qvel 7:14 | gripper 14 (0 open .. 1 closed command) | tcp 15:18 | cube 18:21
IDX_GRIP = 14
IDX_TCP = slice(15, 18)
IDX_CUBE = slice(18, 21)

GRIP_OPEN, GRIP_STAY, GRIP_CLOSE = 0.0, 1.0, 2.0
ACT_LOW = np.array([-1, -1, -1, 0], dtype=np.float32)
ACT_HIGH = np.array([1, 1, 1, 2], dtype=np.float32)


def snap_action(action) -> np.ndarray:
    """Clip xyz to [-1, 1] and snap the gripper to open/stay/close (0/1/2)."""
    a = np.asarray(action, dtype=np.float32).copy()
    a[:3] = np.clip(a[:3], -1.0, 1.0)
    g = a[3]
    a[3] = GRIP_OPEN if g < 0.5 else (GRIP_CLOSE if g > 1.5 else GRIP_STAY)
    return a


def flatten_obs(obs: dict) -> np.ndarray:
    flat = np.concatenate([obs["agent_pos"], obs["environment_state"]]).astype(np.float32)
    flat[IDX_GRIP] = flat[IDX_GRIP] / 255.0
    return flat


def eval_positions(n: int, spawn_bounds=DEFAULT_SPAWN, ee_start_bounds=None, seed: int = 10_000) -> list[dict]:
    """Fixed eval start states (cube xy, and arm start if randomised), as reset options.
    Same on every machine and every arm."""
    rng = np.random.default_rng(seed)
    cubes = rng.uniform(np.asarray(spawn_bounds[0]), np.asarray(spawn_bounds[1]), size=(n, 2))
    if ee_start_bounds is None:
        return [{"cube_xy": c} for c in cubes]
    ees = rng.uniform(np.asarray(ee_start_bounds[0]), np.asarray(ee_start_bounds[1]), size=(n, 3))
    return [{"cube_xy": c, "ee_start": e} for c, e in zip(cubes, ees)]


class PickCubeEnv(gym.Wrapper):
    """reset(options={"cube_xy": (x, y), "ee_start": (x, y, z)}) sets the start state explicitly
    (eval); otherwise both are sampled from this env's own seeded rng (training).
    The arm start is only randomised if `ee_start_bounds` is given (paper: random EE start pose)."""

    SETTLE_CALLS = 10  # control steps (each 50 physics substeps) to drive the arm to its start pose

    def __init__(self, seed: int, spawn_bounds=DEFAULT_SPAWN, ee_step: float = 0.025, ee_start_bounds=None):
        spawn_bounds = np.asarray(spawn_bounds, dtype=np.float64)
        if not np.allclose(spawn_bounds, DEFAULT_SPAWN):
            # gym_hil reads this module global for its out-of-bounds termination (+-0.05 m).
            # process-wide patch: fine because one process = one task setup.
            _pick_mod._SAMPLING_BOUNDS = spawn_bounds
        base = gym.make(ENV_ID, random_block_position=False, image_obs=False, disable_env_checker=True)
        step = {"x": ee_step, "y": ee_step, "z": ee_step}
        super().__init__(EEActionWrapper(base, ee_action_step_size=step, use_gripper=True))
        self.spawn_bounds = spawn_bounds
        self.ee_start_bounds = None if ee_start_bounds is None else np.asarray(ee_start_bounds, dtype=np.float64)
        self.rng = np.random.default_rng(seed)
        self.observation_space = gym.spaces.Box(-np.inf, np.inf, (OBS_DIM,), dtype=np.float32)
        self.action_space = gym.spaces.Box(ACT_LOW, ACT_HIGH, dtype=np.float32)

    def reset(self, *, seed=None, options=None):
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        self.env.reset()
        if options and options.get("cube_xy") is not None:
            xy = np.asarray(options["cube_xy"], dtype=np.float64)
        else:
            xy = self.rng.uniform(self.spawn_bounds[0], self.spawn_bounds[1])
        u = self.env.unwrapped
        u._data.jnt("block").qpos[:3] = (*xy, u._block_z)
        u._data.jnt("block").qvel[:] = 0.0
        mujoco.mj_forward(u._model, u._data)
        ee = None
        if options and options.get("ee_start") is not None:
            ee = np.asarray(options["ee_start"], dtype=np.float64)
        elif self.ee_start_bounds is not None:
            ee = self.rng.uniform(self.ee_start_bounds[0], self.ee_start_bounds[1])
        if ee is not None:
            u._data.mocap_pos[0] = ee
            for _ in range(self.SETTLE_CALLS):  # zero delta: hold the new mocap target, gripper unchanged
                u.apply_action(np.zeros(7))
        u._z_init = u._data.sensor("block_pos").data[2]
        u._z_success = u._z_init + 0.1
        return flatten_obs(u._compute_observation()), {"cube_xy": xy, "ee_start": ee}

    def step(self, action):
        a = snap_action(action)
        obs, rew, terminated, truncated, info = self.env.step(a)
        success = bool(info.get("succeed", rew > 0))
        info = {"executed_action": a, "success": success}
        return flatten_obs(obs), float(rew), bool(terminated), bool(truncated), info


def make_env(seed: int, spawn_bounds=DEFAULT_SPAWN, ee_step: float = 0.025, ee_start_bounds=None) -> PickCubeEnv:
    return PickCubeEnv(seed=seed, spawn_bounds=spawn_bounds, ee_step=ee_step, ee_start_bounds=ee_start_bounds)
