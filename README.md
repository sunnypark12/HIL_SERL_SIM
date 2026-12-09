# HIL_SERL_SIM

HIL-SERL (RLPD + demos + interventions) in MuJoCo sim with a scripted human, plus an
uncertainty-triggered "ask for help" variant.

## Environment

One environment spec for laptop and PACE: `pyproject.toml` + `uv.lock` (Python 3.10).
The lockfile pins the same package versions on macOS and Linux; on Linux, torch comes with CUDA.

### Laptop (macOS)

```bash
uv sync                               # creates .venv from uv.lock
uv run python -m scripts.smoke_test   # should end with ALL CHECKS PASSED
```

### PACE ICE (first time)

```bash
# on the login node: clone into scratch (home quota is small)
cd ~/scratch && git clone https://github.com/sunnypark12/HIL_SERL_SIM.git && cd HIL_SERL_SIM
# get an interactive gpu session (salloc ...), then from the repo root:
bash scripts/pace_setup.sh            # installs uv if needed, uv sync --frozen, smoke test
```

After that, in each new session: `cd ~/scratch/HIL_SERL_SIM && git pull && uv sync --frozen`.

### Workflow

laptop -> `git push` -> PACE `git pull` -> run -> `rsync` `results/` back to the laptop.

- Add dependencies **only on the laptop** with `uv add <pkg>`, commit `pyproject.toml` + `uv.lock`,
  then `uv sync --frozen` on PACE. Never `uv add`/`uv lock` on PACE, or the laptop and PACE copies
  of `uv.lock` diverge.
- Headless rendering: `import src` sets `MUJOCO_GL=egl` on Linux (gym_hil builds a renderer even in
  state mode). If EGL fails on a node, try `export MUJOCO_GL=osmesa`.
- `results/` (logs, step logs, demos) is in the repo, so the figures can be rebuilt from a fresh clone.
  Model weights (`agent.pt`) and slurm `logs/` are not.

## Experiments

Nine arms, 10 seeds each (seeds 0-9). One run = one arm x one seed, 30k env steps, final 100-episode eval.

| arm | config | what |
|---|---|---|
| A | `configs/A_no_itv.yaml` | RLPD + 5 demos, no help |
| B | `configs/B_rule.yaml` | HIL-SERL: rule-based scripted human watches every step |
| C | `configs/C_uncert.yaml` | ours: robot asks when sigma_Q / (\|mean_Q\| + 0.05) > tau (90th pct, frozen) |
| C_p70, C_p97 | `configs/C_p70.yaml`, `configs/C_p97.yaml` | C with tau at the 70th / 97th percentile |
| R | `configs/R_random.yaml` | C's per-episode takeover counts, random start step |
| R_uniform | `configs/R_uniform.yaml` | C's total takeovers, at random times over all of training |
| D | `configs/D_hgdagger.yaml` | HG-DAgger: BC on demos + B's interventions |
| A_demos | `configs/A_demos.yaml` | A with 25 demos (as much expert data as C gets) |

All intervention arms share the takeover rules (15 steps, 5-step cooldown, max 2 per episode); only the trigger differs.

### Run

```bash
# one run, locally or in an interactive job
uv run python -m src.train --config configs/C_uncert.yaml --seed 0     # -> results/C/seed0/

# on PACE: one slurm array per arm (array task id = seed)
bash scripts/run_all.sh A B C C_p70 C_p97 D A_demos   # R and R_uniform read C's takeover logs:
C_JOB=done bash scripts/run_all.sh R R_uniform        # submit once C has finished
bash scripts/status.sh                                # done / queued / missing seeds per arm
```

R and R_uniform can also go in the same call as C (`bash scripts/run_all.sh C R R_uniform`): each of their
seeds then waits for the matching C seed.
The per-user submit limit counts array tasks one by one; if a submit is refused, split it with `SEEDS=0-4` / `SEEDS=5-9`.
Then copy `results/` back to the laptop, e.g. `rsync -av <pace>:~/scratch/HIL_SERL_SIM/results/ results/`.

Each run dir holds `config.yaml`, `final.json` (final eval + effort), `eval.csv` (success every 2.5k steps),
`episodes.csv`, `takeovers.jsonl`, `calibration.json` (C arms: tau), `demos.npz` (the demos the run used),
`steps/` (per-step sigma_Q, mean_Q, eq. 4 variance, positions) and `agent.pt` (final weights, not in the repo).

### Figures and table

```bash
uv run python -m analysis.table           # figures/results_table.md/.csv: results + pre-registered tests
uv run python -m analysis.plots           # fig 1 learning curves, fig 2 success vs effort,
                                          # fig 3 help over training, fig 4 where C asks
uv run python -m analysis.signals_auroc   # fig 5: which signal predicts failure (arm A step logs)
```

Each script skips arms that have no results yet. All intervals are 95% percentile bootstrap over seeds.

### Videos

`videos/` holds example clips: the final A, B, C and D policies, and C asking for help mid-training.

### Compute

90 runs on PACE ICE, one GPU each (NVIDIA RTX PRO 6000 Blackwell), 4 CPUs, 16 GB.
About 21 min per run (D: 12 min), roughly 30 GPU-hours in total.
