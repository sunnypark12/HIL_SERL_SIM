# HIL_SERL_SIM

HIL-SERL (RLPD + demos + interventions) in MuJoCo sim with a scripted human, plus an
uncertainty-triggered "ask for help" variant. The plan lives in `plan.md`.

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

laptop -> `git push` -> PACE `git pull` -> run -> `git push` (code/summaries only) -> laptop `git pull`.

- Add dependencies **only on the laptop** with `uv add <pkg>`, commit `pyproject.toml` + `uv.lock`,
  then `uv sync --frozen` on PACE. Never `uv add`/`uv lock` on PACE, or the two lockfiles diverge.
- Headless rendering: `import src` sets `MUJOCO_GL=egl` on Linux (gym_hil builds a renderer even in
  state mode). If EGL fails on a node, try `export MUJOCO_GL=osmesa`.
- `results/`, `logs/`, `*.npz` are gitignored. Force-add final summaries (`git add -f`).
