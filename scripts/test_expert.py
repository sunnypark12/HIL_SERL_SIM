"""Expert acceptance tests (plan.md, scripted expert section):

    uv run python -m scripts.test_expert [--noise 0.1] [--n 100]

1. >= 95% success from reset
2. >= 90% success when taking over after k random-policy steps (k ~ U[5, 40])
"""

import argparse
from collections import Counter

import numpy as np

from src.env import make_env
from src.expert import ScriptedExpert


def run(n, noise, seed, random_prefix, spawn=None, ee_start=None):
    env = make_env(seed=seed, ee_start_bounds=ee_start, **({"spawn_bounds": spawn} if spawn else {}))
    expert = ScriptedExpert(noise_std=noise, rng=np.random.default_rng(seed + 1))
    rng = np.random.default_rng(seed + 2)
    succ, lens, skipped, fail_phase = 0, [], 0, Counter()
    for _ in range(n):
        obs, _ = env.reset()
        expert.reset()
        t, done, info = 0, False, {"success": False}
        k = int(rng.integers(5, 41)) if random_prefix else 0
        while not done and t < k:
            obs, _, term, trunc, info = env.step(env.action_space.sample())
            t, done = t + 1, term or trunc
        if done:  # episode ended during the random prefix: not the expert's fault
            skipped += 1
            continue
        expert.reset()
        while not done:
            obs, _, term, trunc, info = env.step(expert.act(obs))
            t, done = t + 1, term or trunc
        if info["success"]:
            succ += 1
            lens.append(t)
        else:
            fail_phase[expert.phase] += 1
    counted = n - skipped
    rate = succ / max(counted, 1)
    return rate, counted, lens, fail_phase


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--noise", type=float, default=0.1)
    p.add_argument("--n", type=int, default=100)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--spawn", type=float, nargs=4, metavar=("X0", "Y0", "X1", "Y1"), help="spawn bounds (default: gym_hil's)")
    p.add_argument("--ee-start", type=float, nargs=6, metavar=("X0", "Y0", "Z0", "X1", "Y1", "Z1"), help="randomise arm start in this box")
    args = p.parse_args()
    spawn = [args.spawn[:2], args.spawn[2:]] if args.spawn else None
    ee_start = [args.ee_start[:3], args.ee_start[3:]] if args.ee_start else None

    ok = True
    for name, prefix, bar in [("from reset", False, 0.95), ("mid-episode takeover", True, 0.90)]:
        rate, counted, lens, fails = run(args.n, args.noise, args.seed, prefix, spawn, ee_start)
        passed = rate >= bar
        ok &= passed
        mean_len = np.mean(lens) if lens else float("nan")
        print(f"[{'PASS' if passed else 'FAIL'}] {name}: {rate:.1%} of {counted} eps (need {bar:.0%}) | "
              f"mean steps to success {mean_len:.1f} | failures by last phase {dict(fails)}")
    raise SystemExit(0 if ok else 1)


if __name__ == "__main__":
    main()
