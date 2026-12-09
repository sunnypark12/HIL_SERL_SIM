"""Shared loading, statistics and styling for the report figures and table.

Every function skips arms / seeds that have no results yet, so the scripts can be rerun
as runs finish (rsync results/ from PACE, then rerun).
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib as mpl
import numpy as np
import pandas as pd

ROOT = Path("results")
FIG_DIR = Path("figures")
SEEDS = range(10)
MARGIN_PP = 10.0  # frozen non-inferiority margin (plan.md)

# ---- styling: one fixed colour per arm, used in every figure (palette validated with the dataviz
# skill's validator: main-arm set and controls set both pass CVD + normal-vision checks; A is a neutral
# gray baseline; the tau sweep is a lighter / darker step of C's blue). Orange, aqua, yellow and magenta
# are < 3:1 on white, so every line also gets a direct label and the table is the text view.
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
ARMS = {  # key: (label, colour, linestyle)
    "A": ("A: no help", "#666666", (0, (4, 3))),
    "B": ("B: rule-based human", "#f47230", "-"),
    "C": ("C: robot asks (ours)", "#257de0", "-"),
    "R": ("R: random timing", "#00b894", "-"),
    "D": ("D: HG-DAgger", "#f2a600", "-"),
    "C_p70": ("C, tau p70 (asks more)", "#84b9f3", "-"),
    "C_p97": ("C, tau p97 (asks less)", "#0f4a96", "-"),
    "A_demos": ("A + 25 demos", "#ee7fac", "-"),
    "R_uniform": ("R_uniform: same help, random over training", "#008a17", "-"),
}
SIGNAL_COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600"]  # categorical slots 1-4, validated set
BLUE_RAMP = ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]  # sequential


def style():
    mpl.rcParams.update({
        "figure.dpi": 150, "savefig.dpi": 200, "savefig.bbox": "tight",
        "font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9,
        "text.color": INK, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
        "axes.edgecolor": AXIS, "axes.linewidth": 0.8, "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
        "lines.linewidth": 1.6, "lines.solid_capstyle": "round", "legend.frameon": False,
        "legend.fontsize": 8, "axes.titlelocation": "left", "axes.titleweight": "bold",
    })


def save(fig, name: str):
    FIG_DIR.mkdir(exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(FIG_DIR / f"{name}.{ext}")
    print(f"wrote {FIG_DIR / name}.png/.pdf")


# ---- loading
def seed_dirs(arm: str) -> dict[int, Path]:
    return {s: ROOT / arm / f"seed{s}" for s in SEEDS if (ROOT / arm / f"seed{s}" / "final.json").exists()}


def available(arms) -> list[str]:
    return [a for a in arms if seed_dirs(a)]


def finals(arm: str) -> pd.DataFrame:
    rows = [{"seed": s, **json.loads((d / "final.json").read_text())} for s, d in seed_dirs(arm).items()]
    return pd.DataFrame(rows).set_index("seed")


def eval_curves(arm: str) -> pd.DataFrame:
    """rows = env_step, columns = seed, values = eval success rate."""
    cols = {s: pd.read_csv(d / "eval.csv").set_index("env_step")["success_rate"] for s, d in seed_dirs(arm).items()}
    return pd.DataFrame(cols)


def episodes(arm: str) -> pd.DataFrame:
    parts = [pd.read_csv(d / "episodes.csv").assign(seed=s) for s, d in seed_dirs(arm).items()]
    return pd.concat(parts, ignore_index=True)


def steps(arm: str, seed: int) -> pd.DataFrame:
    d = seed_dirs(arm)[seed] / "steps"
    parts = []
    for c in sorted(d.glob("steps_*.npz")):
        z = np.load(c)
        df = pd.DataFrame({k: z[k] for k in z.files if z[k].ndim == 1})
        for k in ("tcp", "cube"):
            for i, ax in enumerate("xyz"):
                df[f"{k}_{ax}"] = z[k][:, i]
        parts.append(df)
    return pd.concat(parts, ignore_index=True)


def config(arm: str) -> dict:
    import yaml
    s, d = next(iter(seed_dirs(arm).items()))
    return yaml.safe_load((d / "config.yaml").read_text())


# ---- statistics (percentile bootstrap over seeds)
_RNG = np.random.default_rng(0)


def boot_mean_ci(x, n: int = 10_000, level: float = 95) -> tuple[float, float]:
    x = np.asarray(x, dtype=float)
    x = x[~np.isnan(x)]
    if len(x) < 2:
        return (np.nan, np.nan)
    m = _RNG.choice(x, size=(n, len(x))).mean(1)
    return tuple(np.percentile(m, [(100 - level) / 2, 100 - (100 - level) / 2]))


def boot_diff_ci(x, y, paired: bool = False, n: int = 10_000, level: float = 95):
    """mean(x) - mean(y) and its bootstrap CI. paired: x[i], y[i] belong together (same seed)."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    if paired:
        d = x - y
        return d.mean(), boot_mean_ci(d, n, level)
    mx = _RNG.choice(x, size=(n, len(x))).mean(1)
    my = _RNG.choice(y, size=(n, len(y))).mean(1)
    lo, hi = np.percentile(mx - my, [(100 - level) / 2, 100 - (100 - level) / 2])
    return x.mean() - y.mean(), (lo, hi)


def auroc(score, label) -> float:
    """P(score of a positive > score of a negative), ties count half."""
    score, label = np.asarray(score, float), np.asarray(label, int)
    ok = ~np.isnan(score)
    score, label = score[ok], label[ok]
    npos, nneg = label.sum(), (1 - label).sum()
    if npos == 0 or nneg == 0:
        return np.nan
    r = pd.Series(score).rank().to_numpy()
    return float((r[label == 1].sum() - npos * (npos + 1) / 2) / (npos * nneg))
