"""Deterministic evaluation, no interventions, on fixed cube positions."""

from __future__ import annotations

import numpy as np


def evaluate(agent, env, starts: list) -> dict:
    succ, cycle = [], []
    for opts in starts:  # reset options from env.eval_positions()
        obs, _ = env.reset(options=opts)
        done, t, info = False, 0, {"success": False}
        while not done:
            obs, _, term, trunc, info = env.step(agent.act(obs, deterministic=True))
            t, done = t + 1, term or trunc
        succ.append(info["success"])
        if info["success"]:
            cycle.append(t)
    return {"success_rate": float(np.mean(succ)),
            "cycle_time": float(np.mean(cycle)) if cycle else float("nan"),
            "n_eps": len(starts)}
