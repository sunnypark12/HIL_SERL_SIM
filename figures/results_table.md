# Results (final 100-episode eval, no interventions)

| label | seeds | final success % [95% CI] | sd (pp) | success @15k % | mean success over training % | steps to success | intervention steps [95% CI] | supervised steps | success per 1k itv steps |
|---|---|---|---|---|---|---|---|---|---|
| A: no help | 10 | 77.5 [66.2, 87.0] | 17.5 | 21.0 | 28.4 | 23.8 | 0 [0, 0] | 0 | - |
| B: rule-based human | 10 | 87.3 [81.8, 92.7] | 9.3 | 14.4 | 30.3 | 18.5 | 12,597 [12,227, 12,935] | 30,000 | 0.07 |
| C: robot asks (ours) | 10 | 95.7 [94.6, 96.9] | 2.0 | 32.8 | 38.9 | 19.4 | 556 [380, 745] | 556 | 1.72 |
| R: random timing | 10 | 95.7 [93.0, 98.0] | 4.3 | 40.2 | 43.5 | 18.8 | 443 [306, 595] | 443 | 2.16 |
| D: HG-DAgger | 10 | 90.4 [85.9, 94.3] | 7.2 | 88.2 | 78.9 | 33.7 | 8,536 [8,155, 8,889] | 30,000 | 0.11 |
| C, tau p70 (asks more) | 10 | 94.5 [92.1, 96.8] | 4.0 | 46.0 | 45.3 | 18.1 | 688 [533, 859] | 688 | 1.37 |
| C, tau p97 (asks less) | 10 | 90.2 [85.2, 94.6] | 8.1 | 31.8 | 36.3 | 20.5 | 431 [337, 542] | 431 | 2.09 |
| A + 25 demos | 10 | 97.9 [96.8, 98.9] | 1.7 | 91.6 | 63.8 | 17.0 | 0 [0, 0] | 0 | - |
| R_uniform: same help, random over training | 10 | 95.3 [92.6, 97.6] | 4.3 | 35.8 | 39.9 | 19.0 | 514 [352, 693] | 514 | 1.85 |

## Tests (95% percentile bootstrap over seeds)

- **H1 (not worse, but cheaper)**: C - B = +8.4 pp, 95% CI [+2.9, +14.0] (unpaired, n = 10 vs 10) -> NON-INFERIOR at a 10 pp margin (and superior: CI excludes 0)
  - cheaper? intervention steps: C - B = -12,042 [-12,429, -11,629] -> yes, fewer (CI below 0)
  - cheaper? supervised steps: C - B = -29,444 [-29,624, -29,254] -> yes, fewer (CI below 0)
- **H2 (timing within the episode matters)**: C - R = -0.0 pp, 95% CI [-2.3, +2.6] (paired, n = 10 vs 10) -> no clear difference (CI includes 0)
- **help vs none**: C - A = +18.2 pp, 95% CI [+8.5, +29.0] (unpaired, n = 10 vs 10) -> difference (CI excludes 0)
- **rule help vs none**: B - A = +9.8 pp, 95% CI [-1.4, +21.6] (unpaired, n = 10 vs 10) -> no clear difference (CI includes 0)
- **interactive help vs equal expert data**: C - A_demos = -2.2 pp, 95% CI [-3.7, -0.6] (unpaired, n = 10 vs 10) -> difference (CI excludes 0)
- **timing over training matters**: C - R_uniform = +0.4 pp, 95% CI [-1.7, +2.9] (paired, n = 10 vs 10) -> no clear difference (CI includes 0)
- **RL vs BC with the same human**: B - D = -3.1 pp, 95% CI [-10.0, +3.8] (unpaired, n = 10 vs 10) -> no clear difference (CI includes 0)
