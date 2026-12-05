"""Environment smoke test. Same command on laptop and PACE:

    uv run python -m scripts.smoke_test

Checks torch/GPU, headless MuJoCo rendering, gym_hil obs/action shapes, cube
randomisation, and prints env steps/s + critic-ensemble updates/s (for the
plan's "gpu packing vs cpu" decision). Exits non-zero if any check fails.
"""

import platform
import sys
import time

import src  # noqa: F401  (sets MUJOCO_GL before mujoco is imported)

import os

import numpy as np

FAILED = []


def check(name, ok, detail=""):
    print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f"  ({detail})" if detail else ""))
    if not ok:
        FAILED.append(name)


def section(title):
    print(f"\n== {title}")


section("platform")
print(f"python {sys.version.split()[0]} | {platform.platform()} | MUJOCO_GL={os.environ.get('MUJOCO_GL', '<unset>')}")
check("python 3.10", sys.version_info[:2] == (3, 10), sys.version.split()[0])

section("torch")
import torch

if torch.cuda.is_available():
    device = torch.device("cuda")
    print(f"torch {torch.__version__} | cuda {torch.version.cuda} | {torch.cuda.get_device_name(0)}")
elif torch.backends.mps.is_available():
    device = torch.device("mps")
    print(f"torch {torch.__version__} | mps")
else:
    device = torch.device("cpu")
    print(f"torch {torch.__version__} | cpu only")
x = torch.randn(512, 512, device=device)
check("torch matmul on " + device.type, torch.isfinite(x @ x).all().item())
if platform.system() == "Linux":
    check("cuda visible on linux", device.type == "cuda", "expected on a PACE gpu node; ignore on a cpu node")

section("mujoco + gym_hil")
import gymnasium as gym
import mujoco

import gym_hil  # noqa: F401  (registers env ids)
from gym_hil.wrappers.hil_wrappers import EEActionWrapper

print(f"mujoco {mujoco.__version__} | gymnasium {gym.__version__}")

try:
    base = gym.make("gym_hil/PandaPickCubeBase-v0", random_block_position=True, image_obs=False)
    check("make env (builds renderer in __init__)", True)
except Exception as e:  # EGL failures show up here
    check("make env (builds renderer in __init__)", False, repr(e))
    print("\nhint: on linux try `MUJOCO_GL=osmesa` or make sure you're on a gpu node, not the login node")
    sys.exit(1)

try:
    frames = base.unwrapped.render()
    shapes = [f.shape for f in frames] if isinstance(frames, (list, tuple)) else [frames.shape]
    check("offscreen render", True, f"frames {shapes}")
except Exception as e:
    check("offscreen render", False, repr(e))

env = EEActionWrapper(base, ee_action_step_size={"x": 0.025, "y": 0.025, "z": 0.025}, use_gripper=True)
check("action space 4-d [-1,1]^3 x [0,2]",
      env.action_space.shape == (4,)
      and np.allclose(env.action_space.low, [-1, -1, -1, 0])
      and np.allclose(env.action_space.high, [1, 1, 1, 2]),
      f"{env.action_space}")

obs, _ = env.reset(seed=0)
dims = (obs["agent_pos"].shape, obs["environment_state"].shape)
check("obs agent_pos 18 + environment_state 3", dims == ((18,), (3,)), f"{dims}")

# cube spawn uses the global np.random (not the env seed): confirm both facts
np.random.seed(123)
p1 = env.reset()[0]["environment_state"][:2].copy()
p2 = env.reset()[0]["environment_state"][:2].copy()
np.random.seed(123)
p1b = env.reset()[0]["environment_state"][:2].copy()
check("cube position is randomised", not np.allclose(p1, p2), f"{p1.round(3)} vs {p2.round(3)}")
check("np.random.seed reproduces cube position", np.allclose(p1, p1b))
inside = (0.3 <= p1[0] <= 0.5) and (-0.15 <= p1[1] <= 0.15)
check("cube inside sampling bounds", inside, f"{p1.round(3)}")

section("env speed")
env.reset()
n, t0, ep_lens, ep_len = 1000, time.perf_counter(), [], 0
for _ in range(n):
    _, _, terminated, truncated, _ = env.step(env.action_space.sample())
    ep_len += 1
    if terminated or truncated:
        ep_lens.append(ep_len)
        ep_len = 0
        env.reset()
sps = n / (time.perf_counter() - t0)
print(f"{sps:.0f} env steps/s (random actions, includes resets) | random-policy episodes: {len(ep_lens)}")
check("time limit truncates at 100 steps", len(ep_lens) > 0 and max(ep_lens) <= 100, f"lens {ep_lens[:5]}")
env.close()

section("critic ensemble update speed (10 x 256x256 + layernorm, batch 256)")


class Ensemble(torch.nn.Module):
    def __init__(self, n=10, inp=25, h=256):
        super().__init__()
        def w(i, o):
            return torch.nn.Parameter(torch.randn(n, i, o) * (1 / i) ** 0.5)
        self.w1, self.w2, self.w3 = w(inp, h), w(h, h), w(h, 1)
        self.ln1, self.ln2 = torch.nn.LayerNorm(h), torch.nn.LayerNorm(h)

    def forward(self, x):  # x: (B, inp) -> (n, B)
        h = torch.relu(self.ln1(torch.einsum("bi,nio->nbo", x, self.w1)))
        h = torch.relu(self.ln2(torch.einsum("nbi,nio->nbo", h, self.w2)))
        return torch.einsum("nbi,nio->nbo", h, self.w3).squeeze(-1)


for dev in dict.fromkeys([device, torch.device("cpu")]):
    q = Ensemble().to(dev)
    opt = torch.optim.Adam(q.parameters(), lr=3e-4)
    xb, yb = torch.randn(256, 25, device=dev), torch.randn(256, device=dev)
    def update():
        loss = ((q(xb) - yb) ** 2).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    for _ in range(20):
        update()
    if dev.type == "cuda":
        torch.cuda.synchronize()
    t0, n = time.perf_counter(), 300
    for _ in range(n):
        update()
    if dev.type == "cuda":
        torch.cuda.synchronize()
    ups = n / (time.perf_counter() - t0)
    est_min = 30_000 * 4 / ups / 60
    print(f"{dev.type}: {ups:.0f} critic updates/s -> ~{est_min:.0f} min of critic updates for 30k env steps at UTD 4")

print()
if FAILED:
    print(f"FAILED: {FAILED}")
    sys.exit(1)
print("ALL CHECKS PASSED")
