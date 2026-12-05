"""Collect expert demos (successful episodes only) into an npz.

    uv run python -m src.collect_demos --config configs/A_no_itv.yaml

Demos are generated per machine (data/ is gitignored); same config -> same demo seed.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from .config import load_config
from .env import make_env
from .expert import ScriptedExpert


def collect(n: int, noise: float, seed: int, spawn_bounds, ee_step: float, ee_start_bounds=None) -> tuple[dict, dict]:
    env = make_env(seed=seed, spawn_bounds=spawn_bounds, ee_step=ee_step, ee_start_bounds=ee_start_bounds)
    expert = ScriptedExpert(noise_std=noise, ee_step=ee_step, rng=np.random.default_rng(seed + 1))
    keys = ["obs", "act", "rew", "next_obs", "terminated", "truncated"]
    data = {k: [] for k in keys}
    n_tried, lens = 0, []
    while len(lens) < n:
        n_tried += 1
        obs, _ = env.reset()
        expert.reset()
        ep = {k: [] for k in keys}
        done = False
        while not done:
            nxt, r, term, trunc, info = env.step(expert.act(obs))
            for k, v in zip(keys, [obs, info["executed_action"], r, nxt, term, trunc]):
                ep[k].append(v)
            obs, done = nxt, term or trunc
        if info["success"]:
            for k in keys:
                data[k].extend(ep[k])
            lens.append(len(ep["rew"]))
    out = {k: np.asarray(v, dtype=np.float32) for k, v in data.items()}
    stats = {"episodes": n, "tried": n_tried, "transitions": len(out["rew"]), "mean_len": float(np.mean(lens))}
    return out, stats


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True)
    p.add_argument("overrides", nargs="*", help="dotted overrides, same as src.train")
    args = p.parse_args()
    cfg = load_config(args.config, args.overrides)
    d = cfg["demos"]
    data, stats = collect(d["n"], d["noise"], d["seed"], cfg["spawn_bounds"], cfg["ee_step"], cfg.get("ee_start_bounds"))
    path = Path(d["path"])
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, **data)
    print(f"saved {path}: {stats}")


if __name__ == "__main__":
    main()
