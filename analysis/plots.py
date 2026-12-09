"""Report figures 1-4 from the run logs (fig 5: analysis/signals_auroc.py).

    uv run python -m analysis.plots

fig1_learning_curves   eval success vs env steps (main arms | controls), mean + 95% bootstrap band over seeds
fig2_success_vs_effort final success vs human effort (intervention steps | supervised steps), log x
fig3_help_over_training share of training steps with the expert in control, per 2.5k-step bin
fig4_where_c_asks      arm C: where (relative to the cube) the robot asked for help, and its trigger signal there

Arms without results are skipped, so rerun as runs finish.
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap

from .common import (ARMS, BLUE_RAMP, INK, INK2, available, boot_mean_ci, config, episodes, eval_curves, finals,
                     save, seed_dirs, steps, style)

MAIN = ["A", "B", "C", "R", "D"]
CONTROLS = ["A", "C", "A_demos", "R_uniform"]


def band(ax, arm, df, label_end=True, x_scale=1e-3):
    """mean line + 95% bootstrap band over seeds (columns); direct label at the line end."""
    label, color, ls = ARMS[arm]
    m = df.mean(1)
    ci = np.array([boot_mean_ci(r, n=2000) for r in df.to_numpy()])
    x = df.index.to_numpy() * x_scale
    ax.fill_between(x, ci[:, 0], ci[:, 1], color=color, alpha=0.15, lw=0)
    ax.plot(x, m, color=color, ls=ls, label=f"{label} (n={df.shape[1]})")
    return x[-1], m.iloc[-1]


def direct_labels(ax, ends, x_pad=0.6, min_gap=0.055, top=1.02):
    """text in ink next to each line end, nudged apart vertically so they never collide."""
    ends = sorted(ends, key=lambda e: e[2])
    ys = []
    for _, _, y in ends:
        ys.append(max(y, ys[-1] + min_gap) if ys else y)
    shift = max(0.0, ys[-1] - top) if ys and top is not None else 0
    for (arm, x, _), y in zip(ends, ys):
        ax.text(x + x_pad, y - shift, arm, color=INK2, va="center", fontsize=8)


def fig1():
    groups = [("a  Main arms", available(MAIN)), ("b  Controls", available(CONTROLS))]
    groups = [g for g in groups if len(g[1]) > 1 or g[0].startswith("a")]
    fig, axes = plt.subplots(1, len(groups), figsize=(5.2 * len(groups), 3.6), sharey=True, squeeze=False)
    for ax, (title, arms) in zip(axes[0], groups):
        ends = []
        for a in arms:
            x, y = band(ax, a, eval_curves(a))
            ends.append((a, x, y))
        direct_labels(ax, ends)
        ax.set_title(title)
        ax.set_xlabel("env steps (thousands)")
        ax.set_xlim(0, 33)
        ax.set_ylim(-0.02, 1.05)
        ax.legend(loc="upper left")
    axes[0, 0].set_ylabel("eval success (no help)")
    fig.suptitle("Success during training, mean and 95% CI over seeds", x=0.01, ha="left", fontsize=10, color=INK)
    save(fig, "fig1_learning_curves")


def extra_demo_steps(arm: str, base: str = "A") -> int:
    """expert transitions in arm's demo buffer beyond the 5 demos every arm gets."""
    n = lambda a: len(np.load(next(iter(seed_dirs(a).values())) / "demos.npz")["rew"])
    return n(arm) - n(base)


# fig 2 point labels, in points from the marker: R, C, R_uniform and C_p70 sit within a few pixels of each other
LABEL_OFFSET = {"R": (-6, 7, "right"), "C": (5, 7, "left"), "R_uniform": (-6, -13, "right"),
                "C_p70": (9, -3, "left"), "C_p97": (6, 6, "left")}


def fig2():
    arms = available(["B", "C", "C_p70", "C_p97", "R", "R_uniform", "D", "A_demos"])
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True)
    for ax, col, xlabel in ((axes[0], "cum_itv_steps", "expert-controlled steps over training (log)"),
                            (axes[1], "cum_supervised_steps", "steps a human had to watch (log)")):
        for ref in available(["A"]):  # no help, no extra expert data: horizontal reference line
            f = finals(ref)
            ax.axhline(f.success_rate.mean(), color=ARMS[ref][1], ls=(0, (4, 3)), lw=1.2, label=ARMS[ref][0])
        sweep = [a for a in ("C_p70", "C", "C_p97") if a in arms]
        if len(sweep) > 1:  # tau sweep traces C's success-vs-effort curve
            pts = [(finals(a)[col].mean(), finals(a).success_rate.mean()) for a in sweep]
            ax.plot(*zip(*pts), color=ARMS["C"][1], lw=1, alpha=0.6, zorder=1)
        for a in arms:
            f = finals(a)
            x, y = f[col].mean(), f.success_rate.mean()
            if a == "A_demos":  # its expert effort is the extra demo steps (given before training, not asked for)
                f = f.assign(**{col: extra_demo_steps("A_demos")})
                x = f[col].mean()
            xci, yci = boot_mean_ci(f[col]), boot_mean_ci(f.success_rate)
            ax.errorbar(x, y, xerr=[[x - xci[0]], [xci[1] - x]], yerr=[[y - yci[0]], [yci[1] - y]],
                        fmt="o", ms=7, color=ARMS[a][1], mec="white", mew=1.5, elinewidth=1.2, capsize=0,
                        label=f"{ARMS[a][0]} (n={len(f)})", zorder=3)
            dx, dy, ha = LABEL_OFFSET.get(a, (6, 6, "left"))
            ax.annotate(a, (x, y), xytext=(dx, dy), textcoords="offset points", color=INK2, fontsize=8, ha=ha)
        ax.set_xscale("log")
        ax.set_xlabel(xlabel)
    axes[0].set_ylabel("final success (100 eval episodes, no help)")
    axes[0].set_title("a  Success vs expert effort")
    axes[1].set_title("b  Success vs supervision effort")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 0.0))
    save(fig, "fig2_success_vs_effort")


def fig3():
    """two panels with their own y scale: watching arms (B, D) get 20-50% help, asking arms get < 5%."""
    groups = [("a  Human watches every step", available(["B", "D"])),
              ("b  Robot asks / scheduled help (note the y scale)", available(["C", "C_p70", "C_p97", "R", "R_uniform"]))]
    groups = [g for g in groups if g[1]]
    fig, axes = plt.subplots(1, len(groups), figsize=(5.2 * len(groups), 3.6), squeeze=False)
    for ax, (title, arms) in zip(axes[0], groups):
        ends = []
        for a in arms:
            ep = episodes(a)
            ep["bin"] = ((ep.env_step - 1) // 2500 + 1) * 2500
            g = ep.groupby(["bin", "seed"])[["itv_steps", "length"]].sum()
            rate = 100 * (g.itv_steps / g.length).unstack("seed")
            x, y = band(ax, a, rate)
            ends.append((a, x, y))
        top = ax.get_ylim()[1]
        direct_labels(ax, ends, min_gap=0.06 * top, top=None)
        ax.set_ylim(0, top)
        ax.set_xlim(0, 33)
        ax.set_xlabel("env steps (thousands)")
        ax.set_title(title)
        ax.legend(loc="upper right" if ax is axes[0, 0] else "upper left", fontsize=7)
    axes[0, 0].set_ylabel("% of steps with the expert in control")
    fig.suptitle("How much help each arm got during training, mean and 95% CI over seeds", x=0.01, ha="left",
                 fontsize=10, color=INK)
    save(fig, "fig3_help_over_training")


def fig4(arm: str = "C"):
    if arm not in available([arm]):
        return
    eps = config(arm)["trigger"].get("eps", 0.05)
    cmap = LinearSegmentedColormap.from_list("blue", BLUE_RAMP)
    parts = []
    for s in seed_dirs(arm):
        st = steps(arm, s)
        st["start"] = st.is_itv.astype(bool) & ~st.groupby("episode").is_itv.shift(1, fill_value=False).astype(bool)
        parts.append(st[~st.is_itv.astype(bool) | st.start])  # states where the policy was in control (+ the ask)
    st = pd.concat(parts, ignore_index=True)
    st["dxy"] = np.hypot(st.tcp_x - st.cube_x, st.tcp_y - st.cube_y) * 100  # cm
    st["dz"] = (st.tcp_z - st.cube_z) * 100
    st["rel"] = st.sigma_q / (st.mean_q.abs() + eps)
    st = st[(st.dxy < 40) & (st.dz > -5) & (st.dz < 25)]

    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True)
    kw = dict(gridsize=(28, 16), extent=(0, 40, -5, 25), mincnt=20, linewidths=0.2, edgecolors="white")
    kw_a = {**kw, "gridsize": (14, 8), "mincnt": 100}  # asks are rare (~1% of steps): coarser bins for a stable rate
    hb = axes[0].hexbin(st.dxy, st.dz, C=st.start.astype(float) * 100, reduce_C_function=np.mean, cmap=cmap, **kw_a)
    fig.colorbar(hb, ax=axes[0], label="% of policy steps where C asked")
    hb2 = axes[1].hexbin(st.dxy, st.dz, C=st.rel, reduce_C_function=np.median, cmap=cmap, **kw)
    fig.colorbar(hb2, ax=axes[1], label="median trigger signal  sigma_Q / (|mean_Q| + eps)")
    for ax in axes:
        ax.set_xlabel("horizontal distance gripper to cube (cm)")
        ax.grid(False)
    axes[0].set_ylabel("gripper height above cube (cm)")
    axes[0].set_title(f"a  Where C asked for help (n = {int(st.start.sum())} asks)")
    axes[1].set_title("b  Trigger signal over the same states")
    fig.text(0.01, -0.04, f"arm {arm}, all seeds, policy-controlled steps; bins with < 100 (a) / 20 (b) steps hidden",
             color=INK2, fontsize=8)
    save(fig, "fig4_where_c_asks")


def main():
    style()
    fig1()
    fig2()
    fig3()
    fig4()


if __name__ == "__main__":
    main()
