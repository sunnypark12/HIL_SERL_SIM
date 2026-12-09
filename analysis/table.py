"""Results table + the pre-registered tests (plan.md, metrics).

    uv run python -m analysis.table

Writes figures/results_table.md and figures/results_table.csv.
All intervals: 95% percentile bootstrap over seeds.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .common import ARMS, FIG_DIR, MARGIN_PP, available, boot_diff_ci, boot_mean_ci, eval_curves, finals

ORDER = ["A", "B", "C", "R", "D", "C_p70", "C_p97", "A_demos", "R_uniform"]


def to_md(df: pd.DataFrame) -> str:
    cols = list(df.columns)
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    lines += ["| " + " | ".join(str(v) for v in row) + " |" for row in df.itertuples(index=False)]
    return "\n".join(lines)


def fmt_ci(m, ci, pct=False, digits=1):
    f = (lambda v: f"{100 * v:.{digits}f}") if pct else (lambda v: f"{v:,.0f}")
    return f"{f(m)} [{f(ci[0])}, {f(ci[1])}]"


def main():
    arms = available(ORDER)
    rows, raw = [], {}
    for a in arms:
        f = finals(a)
        ev = eval_curves(a)
        raw[a] = f
        auc = ev.mean(0)  # mean eval success over the run, per seed (sample efficiency)
        at15 = ev.loc[15000] if 15000 in ev.index else pd.Series(np.nan, index=ev.columns)
        rows.append({
            "arm": a, "label": ARMS[a][0], "seeds": len(f),
            "final success % [95% CI]": fmt_ci(f.success_rate.mean(), boot_mean_ci(f.success_rate), pct=True),
            "sd (pp)": f"{100 * f.success_rate.std(ddof=1):.1f}" if len(f) > 1 else "",
            "success @15k %": f"{100 * at15.mean():.1f}",
            "mean success over training %": f"{100 * auc.mean():.1f}",
            "steps to success": f"{f.cycle_time.mean():.1f}",
            "intervention steps [95% CI]": fmt_ci(f.cum_itv_steps.mean(), boot_mean_ci(f.cum_itv_steps)),
            "supervised steps": f"{f.cum_supervised_steps.mean():,.0f}",
            "success per 1k itv steps": (f"{1000 * f.success_rate.mean() / f.cum_itv_steps.mean():.2f}"
                                         if f.cum_itv_steps.mean() > 0 else "-"),
        })
    table = pd.DataFrame(rows)

    tests = []
    def test(name, x, y, paired, kind):
        if x not in raw or y not in raw:
            return
        fx, fy = raw[x], raw[y]
        if paired:
            common = fx.index.intersection(fy.index)
            fx, fy = fx.loc[common], fy.loc[common]
        d, ci = boot_diff_ci(fx.success_rate, fy.success_rate, paired=paired)
        line = f"- **{name}**: {x} - {y} = {100 * d:+.1f} pp, 95% CI [{100 * ci[0]:+.1f}, {100 * ci[1]:+.1f}]"
        line += f" ({'paired' if paired else 'unpaired'}, n = {len(fx)} vs {len(fy)})"
        if kind == "noninf":
            ok = 100 * ci[0] > -MARGIN_PP
            line += f" -> {'NON-INFERIOR' if ok else 'not shown non-inferior'} at a {MARGIN_PP:.0f} pp margin"
            if 100 * ci[0] > 0:
                line += " (and superior: CI excludes 0)"
        else:
            line += " -> " + ("difference (CI excludes 0)" if ci[0] > 0 or ci[1] < 0 else "no clear difference (CI includes 0)")
        tests.append(line)
        if kind == "noninf":  # "cheaper" half of H1
            for col, what in (("cum_itv_steps", "intervention steps"), ("cum_supervised_steps", "supervised steps")):
                d2, ci2 = boot_diff_ci(raw[x][col], raw[y][col])
                tests.append(f"  - cheaper? {what}: {x} - {y} = {d2:+,.0f} [{ci2[0]:+,.0f}, {ci2[1]:+,.0f}] -> "
                             + ("yes, fewer (CI below 0)" if ci2[1] < 0 else "not shown"))

    test("H1 (not worse, but cheaper)", "C", "B", False, "noninf")
    test("H2 (timing within the episode matters)", "C", "R", True, "diff")
    test("help vs none", "C", "A", False, "diff")
    test("rule help vs none", "B", "A", False, "diff")
    test("interactive help vs equal expert data", "C", "A_demos", False, "diff")
    test("timing over training matters", "C", "R_uniform", True, "diff")
    test("RL vs BC with the same human", "B", "D", False, "diff")

    FIG_DIR.mkdir(exist_ok=True)
    table.to_csv(FIG_DIR / "results_table.csv", index=False)
    md = ["# Results (final 100-episode eval, no interventions)", "",
          to_md(table.drop(columns=["arm"])), "",
          "## Tests (95% percentile bootstrap over seeds)", "", *tests, ""]
    (FIG_DIR / "results_table.md").write_text("\n".join(md))
    print("\n".join(md))


if __name__ == "__main__":
    main()
