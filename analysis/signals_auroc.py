"""Fig 5: which signal predicts that the robot needs help? (no extra runs: per-step logs only)

    uv run python -m analysis.signals_auroc [--arm A]

Each policy step is labelled with whether its episode ended in failure. For each candidate signal,
AUROC = P(signal on a step of a failing episode > signal on a step of a succeeding one), per seed,
per third of training. 0.5 = no information.
  sigma_Q              critics disagree (absolute)
  sigma_Q / |mean_Q|   C's frozen trigger (relative disagreement)
  low mean_Q           robot expects to fail (-mean_Q)
  eq. 4 variance       paper's "critical state" measure (Q variance under action noise)
Arm A by default: nobody intervenes there, so the signals are not shaped by help.
Also writes figures/fig5_signals_auroc.csv.
"""

from __future__ import annotations

import argparse

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .common import FIG_DIR, INK2, SIGNAL_COLORS, auroc, boot_mean_ci, episodes, save, seed_dirs, steps, style

SIGNALS = [("sigma_Q", "sigma_q"), ("sigma_Q / |mean_Q| (C's trigger)", "rel"),
           ("low mean_Q", "neg_mean_q"), ("eq. 4 variance (paper)", "eq4_var")]
PHASES = [(0, 10_000, "0-10k"), (10_000, 20_000, "10-20k"), (20_000, 30_000, "20-30k")]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--arm", default="A")
    p.add_argument("--eps", type=float, default=0.05)  # C's frozen eps
    args = p.parse_args()
    style()

    ep_all = episodes(args.arm)
    rows = []
    for s in seed_dirs(args.arm):
        st = steps(args.arm, s)
        st = st[~st.is_itv.astype(bool)]
        ep = ep_all[ep_all.seed == s][["episode", "success"]]
        st = st.merge(ep, on="episode")  # drops the unfinished last episode
        st["fail"] = 1 - st.success
        st["rel"] = st.sigma_q / (st.mean_q.abs() + args.eps)
        st["neg_mean_q"] = -st.mean_q
        for lo, hi, ph in PHASES:
            g = st[(st.env_step > lo) & (st.env_step <= hi)]
            for name, col in SIGNALS:
                rows.append({"seed": s, "phase": ph, "signal": name, "auroc": auroc(g[col], g.fail),
                             "fail_rate": g.groupby("episode").fail.first().mean()})
    df = pd.DataFrame(rows)
    FIG_DIR.mkdir(exist_ok=True)
    df.to_csv(FIG_DIR / "fig5_signals_auroc.csv", index=False)

    fig, ax = plt.subplots(figsize=(7.2, 3.8))
    width = 0.18
    for i, (name, _) in enumerate(SIGNALS):
        for j, (_, _, ph) in enumerate(PHASES):
            v = df[(df.signal == name) & (df.phase == ph)].auroc.dropna()
            if v.empty:
                continue
            m, ci = v.mean(), boot_mean_ci(v)
            x = j + (i - 1.5) * width
            ax.errorbar(x, m, yerr=[[m - ci[0]], [ci[1] - m]], fmt="o", ms=7, color=SIGNAL_COLORS[i],
                        mec="white", mew=1.5, elinewidth=1.2, capsize=0, label=name if j == 0 else None)
    ax.axhline(0.5, color=INK2, lw=0.8, ls=(0, (4, 3)))
    ax.text(2.45, 0.505, "no information", color=INK2, fontsize=8, ha="right", va="bottom")
    fr = df.groupby("phase").fail_rate.mean()
    ax.set_xticks(range(len(PHASES)), [f"{ph}\n({100 * fr[ph]:.0f}% of episodes fail)" for _, _, ph in PHASES])
    ax.set_xlabel("training phase (env steps)")
    ax.set_ylabel("AUROC for predicting episode failure")
    ax.set_title(f"Which signal tells that the robot will fail? (arm {args.arm}, mean and 95% CI over "
                 f"{df.seed.nunique()} seeds)")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.28), ncol=2)
    save(fig, "fig5_signals_auroc")
    print(df.groupby(["signal", "phase"]).auroc.mean().unstack().round(3).to_string())


if __name__ == "__main__":
    main()
