"""When does the expert take over?

TakeoverManager holds the rules shared by every intervention arm (B, C, R, D), so only the
trigger differs between arms: a takeover lasts up to `max_len` steps, then a `cooldown`
of policy steps, at most `max_per_ep` takeovers per episode.

Triggers (`trigger.type` in the config):
  none             arm A
  rule             arm B and D: oracle "human" watching every step (plan.md, arm B)
  uncertainty      arm C: critic-ensemble disagreement above a frozen threshold
  random_schedule  arm R: C's per-episode takeover count, at random start steps
  uniform_schedule control R_uniform: C's total takeover count, at random times over the whole run

`fires(ctx)` is only called on steps where a takeover may start (policy in control, no
cooldown, budget left). Triggers that keep streaks reset them when steps were skipped.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .env import IDX_CUBE, IDX_TCP


class TakeoverManager:
    def __init__(self, max_len: int = 15, cooldown: int = 5, max_per_ep: int = 2):
        self.max_len, self.cooldown, self.max_per_ep = max_len, cooldown, max_per_ep
        self.reset_episode()

    def reset_episode(self):
        self.active = False
        self.length = 0
        self.count = 0
        self.cooldown_left = 0
        self.lengths = []  # lengths of this episode's takeovers (R copies these from C)

    @property
    def can_start(self) -> bool:
        return not self.active and self.cooldown_left == 0 and self.count < self.max_per_ep

    def step(self, trigger_fires: bool) -> tuple[bool, bool]:
        """Call once per env step. Returns (expert_in_control, takeover_started_now)."""
        if self.active:
            if self.length < self.max_len:
                self.length += 1
                self.lengths[-1] = self.length
                return True, False
            self.active = False
            self.cooldown_left = self.cooldown
        if self.cooldown_left > 0:
            self.cooldown_left -= 1
            return False, False
        if trigger_fires and self.count < self.max_per_ep:
            self.active, self.length = True, 1
            self.count += 1
            self.lengths.append(1)
            return True, True
        return False, False


class Trigger:
    name = "base"
    needs_watching = False  # True: a human must watch every step (counts all steps as supervised)
    reason = ""             # why the last fire happened (logged per takeover)

    def reset_episode(self, episode: int):
        pass

    def fires(self, ctx: dict) -> bool:
        """ctx: obs, t (step in episode), env_step, episode, signals, policy_action, expert."""
        raise NotImplementedError


class NoTrigger(Trigger):
    name = "none"

    def fires(self, ctx):
        return False


# ---------------------------------------------------------------- B: rule-based oracle
class RuleTrigger(Trigger):
    """Takes over if any of (thresholds pinned here, plan.md arm B):
    - away:     policy xyz action points away from the expert's (cos sim < 0) for `away_steps` steps in a row
    - stuck:    distance to the expert's current phase target dropped by < `progress_m` over the
                last `stuck_steps` steps in the same phase (phases without a target, e.g. "close" =
                policy should close the gripper: staying `stuck_steps` steps in it counts as stuck)
    - bounds:   cube xy is more than `bounds_margin` outside the spawn box (the env terminates at 0.05)
    """

    name = "rule"
    needs_watching = True

    def __init__(self, spawn_bounds, away_steps: int = 3, stuck_steps: int = 5, progress_m: float = 0.005,
                 bounds_margin: float = 0.03, min_norm: float = 1e-3):
        b = np.asarray(spawn_bounds, dtype=np.float64)
        self.lo, self.hi = b[0] - bounds_margin, b[1] + bounds_margin
        self.away_steps, self.stuck_steps, self.progress_m = away_steps, stuck_steps, progress_m
        self.min_norm = min_norm
        self.reset_episode(0)

    def reset_episode(self, episode):
        self.last_t = -2
        self.away = 0
        self.hist = []  # (phase, distance to target or None) since the phase started

    def fires(self, ctx):
        obs, t = ctx["obs"], ctx["t"]
        if t != self.last_t + 1:  # steps were skipped (takeover / cooldown): streaks start over
            self.away, self.hist = 0, []
        self.last_t = t

        cube = obs[IDX_CUBE]
        if np.any(cube[:2] < self.lo) or np.any(cube[:2] > self.hi):
            self.reason = "bounds"
            return True

        phase, a_exp, target = ctx["expert"].subgoal(obs)
        p, e = np.asarray(ctx["policy_action"][:3], np.float64), a_exp[:3].astype(np.float64)
        npn, nen = np.linalg.norm(p), np.linalg.norm(e)
        if npn > self.min_norm and nen > self.min_norm and p @ e / (npn * nen) < 0:
            self.away += 1
        else:
            self.away = 0
        if self.away >= self.away_steps:
            self.reason = "away"
            return True

        d = None if target is None else float(np.linalg.norm(target - obs[IDX_TCP]))
        if self.hist and self.hist[-1][0] != phase:
            self.hist = []
        self.hist.append((phase, d))
        if len(self.hist) > self.stuck_steps:
            d0 = self.hist[-1 - self.stuck_steps][1]
            if d is None or d0 is None or d0 - d < self.progress_m:
                self.reason = "stuck"
                return True
        return False


# ---------------------------------------------------------------- C: robot asks for help
class UncertaintyTrigger(Trigger):
    """Fires when the critic-ensemble signal at the policy's action is above tau.
    signal "abs": sigma_Q.  "rel": sigma_Q / (|mean_Q| + eps).
    tau is either given (`tau`), or set once by `calibrate()` to the `percentile`-th percentile of
    the signal on post-pretraining policy rollouts, then frozen for the whole run."""

    name = "uncertainty"

    def __init__(self, signal: str = "abs", percentile: float = 90.0, tau: float | None = None,
                 grace_steps: int = 0, eps: float = 0.05):
        assert signal in ("abs", "rel"), signal
        self.signal, self.percentile, self.tau = signal, percentile, tau
        self.grace_steps, self.eps = grace_steps, eps
        self.reason = f"sigma_{signal}"

    def value(self, sig: dict) -> float:
        if self.signal == "abs":
            return sig["sigma_q"]
        return sig["sigma_q"] / (abs(sig["mean_q"]) + self.eps)

    @property
    def needs_calibration(self) -> bool:
        return self.tau is None

    def calibrate(self, values) -> float:
        self.tau = float(np.percentile(np.asarray(values), self.percentile))
        return self.tau

    def fires(self, ctx):
        if ctx["env_step"] <= self.grace_steps:
            return False
        return self.value(ctx["signals"]) > self.tau


# ---------------------------------------------------------------- R: random timing
class RandomScheduleTrigger(Trigger):
    """Episode i gets as many takeovers as C's episode i (same seed), at uniformly random start
    steps inside C's episode length, spaced so the shared rules allow all of them
    (start gap >= max_len + cooldown). Episodes beyond C's log get none.
    Takeover lengths are not copied explicitly: every takeover runs max_len steps unless the
    episode ends first, in C and in R alike."""

    name = "random_schedule"

    def __init__(self, schedule_path, max_len: int, cooldown: int, rng: np.random.Generator):
        path = Path(schedule_path)
        if not path.exists():
            raise FileNotFoundError(f"R needs C's takeover log first: {path}")
        self.sched = {}
        with open(path) as f:
            for line in f:
                r = json.loads(line)
                self.sched[r["episode"]] = (len(r["starts"]), int(r["length"]))
        self.gap, self.rng = max_len + cooldown, rng
        self.starts: set[int] = set()
        self.reason = "random"

    def _sample(self, n: int, horizon: int) -> set[int]:
        if n == 0 or horizon <= 0:
            return set()
        for _ in range(1000):  # rejection sampling = uniform over valid start sets
            s = np.sort(self.rng.integers(0, horizon, size=n))
            if n == 1 or np.all(np.diff(s) >= self.gap):
                return set(int(x) for x in s)
        # horizon too short to fit them spaced out (rare): first at random, the rest back to back
        first = int(self.rng.integers(0, max(1, horizon - (n - 1) * self.gap)))
        return {first + k * self.gap for k in range(n)}

    def reset_episode(self, episode):
        self.starts = self._sample(*self.sched.get(episode, (0, 0)))

    def fires(self, ctx):
        return ctx["t"] in self.starts


class UniformScheduleTrigger(Trigger):
    """Control R_uniform: as many takeovers in total as C seed k had, at env steps drawn uniformly over the
    whole training run (so neither *which episodes* nor *where in the episode* follows C). A takeover fires at the
    first step at or after its planned time where the shared rules allow one; late ones queue up."""

    name = "uniform_schedule"

    def __init__(self, schedule_path, total_env_steps: int, rng: np.random.Generator):
        path = Path(schedule_path)
        if not path.exists():
            raise FileNotFoundError(f"R_uniform needs C's takeover log first: {path}")
        with open(path) as f:
            n = sum(len(json.loads(line)["starts"]) for line in f)
        self.times = np.sort(rng.integers(1, total_env_steps + 1, size=n))
        self.i = 0
        self.reason = "uniform"

    def fires(self, ctx):
        if self.i < len(self.times) and ctx["env_step"] >= self.times[self.i]:
            self.i += 1
            return True
        return False


def make_trigger(cfg: dict, seed: int) -> Trigger:
    """cfg: the full run config."""
    tc = cfg["trigger"]
    kind = tc.get("type", "none")
    if kind == "none":
        return NoTrigger()
    if kind == "rule":
        kw = {k: tc[k] for k in ("away_steps", "stuck_steps", "progress_m", "bounds_margin") if k in tc}
        return RuleTrigger(cfg["spawn_bounds"], **kw)
    if kind == "uncertainty":
        return UncertaintyTrigger(signal=tc.get("signal", "abs"), percentile=tc.get("percentile", 90.0),
                                  tau=tc.get("tau"), grace_steps=tc.get("grace_steps", 0), eps=tc.get("eps", 0.05))
    if kind == "random_schedule":
        path = Path(cfg["out_root"]) / tc.get("source_arm", "C") / f"seed{seed}" / "takeovers.jsonl"
        tk = cfg["takeover"]
        return RandomScheduleTrigger(path, tk["max_len"], tk["cooldown"], np.random.default_rng(seed + 2000))
    if kind == "uniform_schedule":
        path = Path(cfg["out_root"]) / tc.get("source_arm", "C") / f"seed{seed}" / "takeovers.jsonl"
        return UniformScheduleTrigger(path, cfg["total_env_steps"], np.random.default_rng(seed + 3000))
    raise ValueError(f"unknown trigger type '{kind}'")
