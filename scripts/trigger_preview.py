"""Preview arm C's trigger offline on existing per-step logs (no runs needed).

    uv run python -m scripts.trigger_preview --arm A [--calib-steps 1000] [--percentiles 80 90 95]

For each candidate signal (abs: sigma_Q, rel: sigma_Q / (|mean_Q| + eps)) and percentile:
tau = percentile of the signal on the first `calib-steps` online steps (stand-in for C's
post-pretraining calibration rollouts), then over training, per env-step bin:
  step%   share of steps above tau
  ask%    share of episodes with at least one step above tau (C would ask at least once)
and, over the whole run, whether asking picks out episodes that end in failure:
  P(fail|ask) vs P(fail|no ask), and AUROC of the episode's max signal for predicting failure.

Caveats (learned on day 2, see plan.md): (1) in arm A nobody intervenes, and help raises Q, so C asks far
less than this predicts (pilot: 2-33% of episodes vs 45-56% predicted at the same tau). (2) tau here comes from
the first online steps, while train.py calibrates on post-pretraining rollouts, where sigma_Q is ~10x larger.
Use it for which signal tracks failure (AUROC), not for C's ask rate.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def load_steps(run: Path) -> pd.DataFrame:
    chunks = sorted((run / "steps").glob("steps_*.npz"))
    if not chunks:
        raise FileNotFoundError(f"no step logs in {run}/steps")
    parts = []
    for c in chunks:
        z = np.load(c)
        parts.append(pd.DataFrame({k: z[k] for k in ("env_step", "episode", "t", "sigma_q", "mean_q")}))
    return pd.concat(parts, ignore_index=True)


def auroc(score: np.ndarray, label: np.ndarray) -> float:
    pos, neg = score[label == 1], score[label == 0]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    ranks = pd.Series(np.concatenate([pos, neg])).rank().to_numpy()
    return float((ranks[: len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--arm", default="A")
    p.add_argument("--root", default="results")
    p.add_argument("--calib-steps", type=int, default=1000)
    p.add_argument("--percentiles", type=float, nargs="+", default=[80, 90, 95])
    p.add_argument("--bin", type=int, default=2500)
    p.add_argument("--eps", type=float, default=0.05)
    args = p.parse_args()

    runs = sorted(Path(args.root, args.arm).glob("seed*"))
    if not runs:
        raise SystemExit(f"no runs under {args.root}/{args.arm}")
    rows, summ = [], []
    for run in runs:
        st = load_steps(run)
        eps_df = pd.read_csv(run / "episodes.csv")[["episode", "success"]]
        st["abs"] = st["sigma_q"]
        st["rel"] = st["sigma_q"] / (st["mean_q"].abs() + args.eps)
        st["bin"] = (st["env_step"] - 1) // args.bin * args.bin + args.bin
        calib = st[st["env_step"] <= args.calib_steps]
        for sig in ("abs", "rel"):
            for pct in args.percentiles:
                tau = float(np.percentile(calib[sig], pct))
                above = st[sig] > tau
                per_ep = st.assign(above=above).groupby("episode").agg(
                    ask=("above", "any"), mx=(sig, "max"), bin=("bin", "max")).reset_index()
                per_ep = per_ep.merge(eps_df, on="episode")
                for b, g in st.assign(above=above).groupby("bin"):
                    e = per_ep[per_ep["bin"] == b]
                    rows.append(dict(seed=run.name, signal=sig, pct=pct, bin=b,
                                     step_pct=100 * g["above"].mean(), ask_pct=100 * e["ask"].mean()))
                fail = 1 - per_ep["success"].to_numpy()
                ask = per_ep["ask"].to_numpy()
                summ.append(dict(seed=run.name, signal=sig, pct=pct, tau=tau,
                                 p_fail_ask=fail[ask].mean() if ask.any() else np.nan,
                                 p_fail_noask=fail[~ask].mean() if (~ask).any() else np.nan,
                                 auroc_fail=auroc(per_ep["mx"].to_numpy(), fail)))

    df, sm = pd.DataFrame(rows), pd.DataFrame(summ)
    pd.set_option("display.width", 200)
    print(f"{len(runs)} runs of arm {args.arm}; tau from the first {args.calib_steps} online steps; mean over seeds\n")
    for sig in ("abs", "rel"):
        for col, name in (("ask_pct", "% of episodes where C would ask"), ("step_pct", "% of steps above tau")):
            t = df[df.signal == sig].pivot_table(index="pct", columns="bin", values=col, aggfunc="mean")
            print(f"[{sig}] {name}, by env step\n{t.round(0).to_string()}\n")
    print("whole run: does asking pick out failing episodes? (higher P(fail|ask), AUROC > 0.5 = yes)")
    print(sm.groupby(["signal", "pct"])[["tau", "p_fail_ask", "p_fail_noask", "auroc_fail"]].mean().round(3).to_string())


if __name__ == "__main__":
    main()
