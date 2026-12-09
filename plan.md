# hil-serl sim project plan

3 full days. PACE ICE for compute. We write and review all the code ourselves, this file is just the plan.

## tl;dr

Reproduce a small HIL-SERL (RLPD + demos + human interventions) in MuJoCo sim with a scripted "human".
Then change one thing: instead of a human watching every episode and deciding when to step in,
the robot asks for help when its critic ensemble disagrees.

Question: can the robot ask for help only when it's unsure, and still match HIL-SERL with less human effort?

- H1: not worse, but cheaper. uncertainty-triggered help (C) is non-inferior to HIL-SERL (B) on final success, while using fewer intervention steps and far fewer supervised steps
- H2: timing within the episode matters. with the same per-episode takeover counts, uncertainty-timed help (C) beats random-timed help (R)
- H3: (paper's claim) RL on corrections beats HG-DAgger on the same data

If H1/H2 fail that's fine, we just need to explain why (see analysis section, fig 5).

## what we keep vs change from the paper

| | paper | us | why |
|---|---|---|---|
| robot | real franka | franka panda in mujoco (gym_hil) | no hardware |
| human | spacemouse operator | scripted expert + noise | reproducible, can count effort, can run seeds |
| obs | images + proprio, resnet-10 | state vector (21-d) | compute / 3 days |
| proprio frame | ego-centric (relative to episode's start ee pose) | absolute (gym_hil default) | simpler, note as limitation |
| reward | learned success classifier | env sparse reward | isolates the intervention variable |
| algo | RLPD, async actor/learner | RLPD, single synchronous process | core thing we keep, sync is simpler |
| gripper | separate DQN grasp critic | continuous output snapped to open/stay/close | close to discrete without a 2nd critic, note as limitation |
| demos | 20-30 | 5 | 20 made the sim task too easy for arm A (day-1 pilots) |
| start state | random ee start pose, small object randomisation | random arm start + wider cube spawn | same idea, sized so A lands at ~60% |
| seeds | 1 run per task | 10 seeds per arm | fixes the critique from our presentation |

## env

`gym_hil` (huggingface, same one lerobot uses for hil-serl in sim). `pip install gym-hil` (checked against 0.1.14 source)

main task: `gym_hil/PandaPickCubeBase-v0`
- gym_hil's default is `random_block_position=False` = cube always at (0.5, 0). we keep it off and place the cube ourselves from a seeded rng
- **frozen task (day-1 pilots, `configs/base.yaml`)**: cube spawn x in [0.25, 0.55], y in [-0.25, 0.25] (gym_hil default: [0.3, 0.5] x [-0.15, 0.15]);
  random arm start each episode, x [0.30, 0.55], y [-0.20, 0.20], z [0.08, 0.20]; 5 demos
- success = cube lifted > 0.1 m above its start height. sparse reward 1/0 (`_is_success` is ignored in sparse mode)
- 100 step time limit, control_dt 0.1 (10 Hz, same as paper)
- terminates on success or cube leaving bounds (sampling bounds +- 0.05 m). time limit = truncation, not termination
- obs (state mode, `image_obs=False`): `agent_pos` 18-d (qpos 7, qvel 7, gripper 1, tcp pos 3) + `environment_state` 3-d cube pos
  - note: the gripper obs is the gripper *command*, not the real finger width
- raw action is 7-d. wrap with `EEActionWrapper(ee_action_step_size={"x":..,"y":..,"z":..}, use_gripper=True)` -> 4-d (dx, dy, dz in [-1,1], gripper in [0,2])
- step size for ee wrapper: 0.025 m. checked: expert solves in ~23 steps from reset (2026-12-04)
- arm motion: the action moves a mocap target; the tcp trails it by ~1 step. mocap is clipped to cartesian bounds (z >= 0)

gripper semantics (from source): the gripper action is a *change*, not a target. `ctrl = clip(ctrl + (a - 1), 0, 1)`, so a = 1 means stay.
checked in sim: a = 2 closes (command 255, fingers close in ~3 steps), a = 0 opens. gym_hil's teleop wrapper labels these backwards, ignore it.
raw gripper obs is 0 or 255; `env.py` rescales it to 0/1.
we snap it 3-way before it reaches the env, for policy and expert alike:
- a < 0.5 -> 0 (open), 0.5 <= a <= 1.5 -> 1 (stay), a > 1.5 -> 2 (close)
- done in our own wrapper so every code path goes through it

backup / harder task: `gym_hil/PandaArrangeBoxesBase-v0` (place blocks on targets, multi-stage)

gotchas
- env builds a mujoco Renderer in `__init__` even in state mode (`mujoco_gym_env.py` line 172). headless needs `MUJOCO_GL=egl` on the gpu node. test this first thing on PACE
- cube spawn uses the *global* `np.random.uniform`, not the env's seeded rng. `env.reset(seed=k)` does NOT fix the cube. see eval protocol for how we handle it
- don't use the `Gamepad`/`Keyboard` env ids for experiments, those wrap input devices. use `Base` and add our own wrappers
- buffer must store `terminated` and `truncated` separately. bootstrap on truncation (time limit), not on termination

risk: pick cube might be too easy. if arm A (no interventions) hits ~100% fast, every arm ties and the comparison means nothing.

difficulty target, decided before the pilot: at 30k env steps, arm A mean success between 20% and 70%.
if too easy, change in this order:
1. widen the spawn range
2. switch to arrange boxes
3. fewer demos (20 -> 5). last because it moves furthest from the paper's 20

## data

nothing downloaded, everything comes from the sim.

- demo buffer: 5 episodes from scripted expert (with noise), 126 transitions. `train.py` regenerates them from the config inside each job (seeded) and saves a copy as `demos.npz` in the run dir
- online buffer: policy rollouts + intervention segments, up to 30k env steps per run (raise to 50k if not converged)
- intervention transitions go in BOTH buffers (same as paper). policy transitions only go in the online buffer
- buffers store the **executed** action: the snapped gripper value (0/1/2) for policy and expert alike, not the raw policy output
- every transition logged with `is_intervention` flag, `terminated`, `truncated`

## scripted expert ("simulated human")

4 phases, uses true cube pos from `environment_state`:
1. move above cube (xy align, z = cube + 0.08)
2. descend to grasp height
3. close gripper, wait a couple steps
4. lift

- phase is worked out from the current state every step (cube height, gripper command, tcp-cube distance), NOT a fixed time sequence.
  it has to take over mid-episode from any state: cube nudged, gripper half closed, cube half lifted, cube near the edge
- gaussian noise on xyz actions, sigma = 0.1 default (so it's not perfect, like a person). gripper goes through the same 3-way snap
- acceptance tests before we use it for anything (`scripts/test_expert.py`, both pass at sigma 0.1: 100% / 100%, ~23 steps from reset):
  - >= 95% success on 100 eps from reset
  - >= 90% success when taking over from states an early / random policy reaches (roll out random policy k steps, then hand to expert)
- same expert object for every arm. the only thing that changes between arms is WHEN it takes over

## model: RLPD (pytorch, state-based)

- actor: mlp 256x256, tanh-gaussian, SAC w/ auto entropy (target entropy = -act_dim)
- critics: ensemble of 10 Q nets, mlp 256x256 with layernorm. target uses min over random subset of 2 (RLPD default)
  - implement the 10 critics as one batched layer (einsum / vmap), not a python loop
- batch 256, half from demo buffer half from online buffer
- gamma 0.97, adam, lr 3e-4, tau 0.005
- UTD (grad updates per env step): start at 4, try 8 if learning is slow and we have time
- offline pretraining on the demo buffer for a fixed number of updates before any env interaction, **same for every arm**.
  this gives C a non-random critic to calibrate on and keeps arms comparable. no random-action warmup after that
- gripper caveat: the critic only ever sees gripper values 0/1/2 in the buffer, but the actor loss queries it at continuous gripper values.
  it should interpolate between them (layernorm mlp), but watch it in the pilot: if the gripper never learns to close, fall back to a small DQN grasp critic like the paper
- `backup_entropy: false`: no entropy bonus in the critic target. with it on, Q climbed past 1 in the dry run (soft-Q).
  off keeps Q in [0, 1] = discounted success probability, which the "low mean Q" signal in fig 5 needs. actor keeps its entropy term
- no observation normalisation (inputs are already O(1); critic has layernorm). revisit only if learning is unstable
- one shared demo set (seed 0) for all arms and seeds. demos are regenerated per machine (`data/` is gitignored)

the 10-critic ensemble is the whole reason the modification is cheap: we already have it, the uncertainty signal is free.

stretch only: image version with frozen pretrained resnet-10 on front + wrist cams.

## intervention arms

shared takeover rules, **identical for B, C, R (and D)**, so only the trigger differs:
- a takeover lasts max 15 steps then control goes back to the policy (paper warns long takeovers blow up Q estimates)
- 5-step cooldown after a takeover ends before another can start
- max 2 takeovers per episode

note: the expert solves the whole task in ~23 steps from reset (~48 incl. a random prefix), so a 15-step takeover covers
well over half a full solve and one that starts near the cube can finish it. if takeovers look like full solves in the pilot,
shorten them (10) before freezing. say what we picked in the setup section.

### B: rule-based "human" (HIL-SERL baseline)
takes over if any of:
- policy action points away from expert action (cos sim < 0) for 3 steps in a row
- no progress toward current expert subgoal for 5 steps (progress = distance to the current phase's target drops by > 5 mm; pin the exact threshold in code)
- cube about to leave bounds

no manual decay schedule. as the policy gets better the rules fire less, so interventions drop on their own.

B is an oracle: it compares against the expert's action, which a real human can't do. so B is a strong, well-timed teacher and "C matches B" is a high bar. say this in the report.

### C: robot asks for help (our modification)
each step compute an uncertainty signal from the 10 critics at the policy's action. if it's over a threshold, expert takes over.

the exact trigger is **chosen from pilot logs, then frozen before any 5-seed run**. candidates:
- absolute: `sigma_Q(s) = std_i Q_i(s, pi(s))`
- relative: `sigma_Q(s) / (|mean_i Q_i(s, pi(s))| + eps)`. may be needed because with sparse 0/1 reward Q grows along good paths, and the absolute spread tends to grow with it, so an absolute threshold could fire *more* as the policy improves (the opposite of fading out)

threshold calibration:
- after the shared offline pretraining, compute the signal on held-out states, set tau = Xth percentile, then FREEZE it
  - frozen on purpose. a rolling percentile would fire on x% of steps forever and never fade out
  - careful with demo states: they are the critics' most familiar states (half of every batch), so a percentile on them may be very low and fire everywhere. compare against early policy-rollout states in the pilot
- grace period at the start of training only if the pilot shows the signal is useless early. document whatever we pick
- pilot check: C must not fire ~100% or ~0% of the time

the pitch: the paper only uses Q-variance AFTER training to explain results. we use critic disagreement DURING training to decide when to call the human.

C2 is NOT a trained arm anymore. the paper's eq. 4 (var of Q under action noise eps ~ U[-0.2, 0.2]) measures how much the action *matters* in a state ("critical states"), not how unsure the critics are.
the paper shows it rises inside the success funnel as the policy learns, so as a trigger it would fire on good, near-goal states. it moves to analysis (fig 5), at zero run cost.

### R: random-timed help
control for H2. R seed k **copies C seed k's takeover count and takeover lengths episode by episode**: R's episode i gets the same number of takeovers, of the same lengths, as C's episode i.
only the start step inside the episode is random (respecting cooldown and the 100-step limit).
- implemented: start steps are uniform inside **C's** episode length (not 100), spaced >= 20 steps (15 + cooldown 5).
  lengths are not copied explicitly: every takeover runs 15 steps unless the episode ends first, in C and R alike.
  if R's own episode ends before a planned start, that takeover is lost (visible in R's takeovers.jsonl vs C's)
- this keeps the training-time profile identical (C likely front-loads help early), so a C vs R gap can only come from timing within the episode
- C logs a per-episode takeover schedule file; R reads it
- R_k runs after C_k finishes: `sbatch --dependency=aftercorr` on the C array

### D: HG-DAgger (cut first if behind)
BC policy (same mlp, MSE on actions) trained on demos + interventions, interventions triggered with rule B and the shared takeover rules.
retrain BC every N episodes. same number of episodes as B.

## run matrix

| arm | what | seeds |
|---|---|---|
| A | RLPD + 5 demos, no interventions | 10 |
| B | HIL-SERL, rule-based human | 10 |
| C | ours, uncertainty trigger (frozen tau) | 10 |
| R | random timing, per-episode schedule copied from C | 10 |
| C-sweep | C at a 2nd (and 3rd if time) tau percentile | 10 each (C_p70, C_p97) |
| D | HG-DAgger | 10 |

seeds 0-9 for everything (raised from 5 after A x 5: seed sd 18 pp; A tops up with seeds 5-9). priority: A, B, C, R, then the tau sweep (core for H1: it gives the success vs effort curve), then D.

proposed controls after the preliminary results (2026-12-06). implemented + smoke-tested (`configs/A_demos.yaml`, `configs/R_uniform.yaml`), to launch:
- **A_demos** (most important): arm A with ~25 demos instead of 5 (~650 expert transitions = 126 + C's ~550 takeover steps).
  if A_demos ~= C, the gain is "more expert data", not interactive help. a pure config change
- **R_uniform**: same total number of takeovers as C (per seed), spread at random over *all* training episodes instead of
  copying C's per-episode schedule. tests whether *when in training* C asks matters (R already showed within-episode timing doesn't)
- teacher noise 0.3 on B and C (old extra #2): moves down to after these two

extras, only if day 2 finishes early, in this order:
1. 3rd tau value for the sweep (e.g. 80 / 90 / 95 pct)
2. teacher noise sweep sigma 0.1 vs 0.3 on B and C (does RL beat a sloppy teacher?)
3. A/B/C on arrange boxes

## eval protocol

- every 2.5k env steps: 50 eval episodes, deterministic (mean action, then the same gripper snap), NO interventions
- final: 100 eps (matches paper)
- fixed eval cube positions: generate a list of 100 (x, y) positions once with a fixed rng, save to disk, and set the cube qpos directly after each eval reset (env seeds don't control it, see gotchas)
- separate eval env instance so eval never touches the training env / rng
- eval cost: ~60k extra env steps per run (12 evals x 50 eps x 100 steps). count it in the job time limit

## metrics

- success rate (no interventions)
- cycle time = steps to success on successful eps (paper's speed metric)
- human effort, two measures:
  - intervention steps: total intervention steps, number of takeovers, intervention rate over training
  - supervised steps: steps where a human had to be watching. B (and D): every training step. C: only the steps where it asked. this is where C's real saving is
- success per 1k intervention steps
- per-step logs in every arm: sigma_Q, mean_Q, eq. 4 variance (16-32 MC samples), tcp pos, cube pos, is_intervention (needed for figs 4 and 5)

primary endpoint (H1, "not worse, but cheaper"), fixed before any seed run:
- non-inferiority on final 100-ep success: C is "not worse" than B if the lower bound of the 95% bootstrap CI on (C - B) is above -10 pp (frozen 2026-12-05; 5 pp needs ~100 seeds at the seed sd we measured)
- "cheaper": C uses fewer cumulative intervention steps than B (95% CI on the difference excludes 0), and fewer supervised steps
- with 5 seeds the CI will be wide. if it's inconclusive we say so, we don't call it "same"

secondary: area under success vs cumulative intervention steps (fig 2), C vs R final success (H2).
all reported mean +- 95% bootstrap CI over 10 seeds (rliable-style, IQM where it makes sense).

## figures for the report

1. success vs env steps, all arms
2. success vs cumulative intervention steps (the main figure). tau sweep points give C's curve
3. intervention rate over training, B vs C vs R
4. where C asked for help: tcp y-z heatmap colored by sigma_Q (same idea as paper fig 7 funnel)
5. which signal predicts the need for help? AUROC of three signals for predicting episode failure, computed offline from per-step logs, no extra runs:
   - sigma_Q (critics disagree)
   - low mean Q (robot expects to fail)
   - eq. 4 variance (high-stakes state, the paper's measure)
   this is our "why it worked / didn't" figure

## repo layout

```
hil-serl-sim/
  README.md
  requirements.txt
  configs/            # base.yaml + one small yaml per arm
    base.yaml
    A_no_itv.yaml
    B_rule.yaml
    C_uncert.yaml
    R_random.yaml
    D_hgdagger.yaml
  src/
    config.py         # yaml loading, `base:` inheritance, dotted cli overrides
    env.py            # make_env(): gym_hil base, our own seeded cube placement, ee wrapper, gripper snap, flat obs, eval_positions()
    expert.py         # scripted pick expert w/ noise, phase from state
    buffers.py        # replay buffer, demo/online 50-50 sampling, terminated/truncated
    rlpd.py           # actor, batched critic ensemble, update step, signals (sigma_Q, mean_Q, eq. 4 variance)
    triggers.py       # rule / uncertainty / random(schedule) / none + shared takeover logic (15 steps, 5 cooldown, max 2)
    hgdagger.py       # BC baseline
    train.py          # main loop: rollout, intervene, update, eval, log
    collect_demos.py
    eval.py
  scripts/
    smoke_test.py     # env/gpu/render check, same on laptop and PACE
    test_expert.py    # expert acceptance tests
    pace_setup.sh
    slurm_array.sbatch
    run_all.sh
  analysis/
    plots.py          # all report figures from logs
    signals_auroc.py  # fig 5
  results/            # logs per run, gitignored except final summaries
```

logging per run:
- episode csv (step, success, ep_len, itv_steps, n_takeovers, supervised_steps, signal stats)
- per-step npz, chunked (for figs 4, 5)
- C only: per-episode takeover schedule (count + lengths) for R
- wandb optional

## PACE ICE

- `ssh <gtid>@login-ice.pace.gatech.edu` (GT VPN if off campus)
- don't train on the login node. `salloc` for interactive debugging, `sbatch` array for the matrix
- env: uv with `pyproject.toml` + `uv.lock` (python 3.10), same lockfile on laptop and PACE. `bash scripts/pace_setup.sh` then `uv sync --frozen` per session. see README
- laptop smoke test (2026-12-04, M-series mac): all checks pass. ~190 env steps/s (50 physics substeps per step), so 30k train + ~60k eval steps ~ 8 min of sim per run. critic updates: ~730/s mps, ~260/s cpu
- locked torch uses CUDA 13 on linux: needs driver >= 580 on the PACE node. if `nvidia-smi` shows older, pin a torch CUDA 12.x index for linux in pyproject
- check: `module avail`, which gpu types we get, job time limits, home vs scratch quota (write logs to scratch)
- compute: small state-based mlps are bottlenecked by per-call overhead, not flops. an H100 won't be much faster than a cpu for this.
  measure env steps/s and updates/s on day 1, then decide: pack 4-5 runs per gpu, or use cpu nodes if the gpu queue is slow
- array job: one task = one (arm, seed). R array uses `--dependency=aftercorr:<C_jobid>` so R_k waits for C_k

`slurm_array.sbatch` rough shape, check flags against ICE docs before using:
```
#SBATCH -J hilserl
#SBATCH --gres=gpu:1
#SBATCH -t 4:00:00
#SBATCH --array=0-4
#SBATCH -o logs/%A_%a.out
export MUJOCO_GL=egl
# map SLURM_ARRAY_TASK_ID -> seed (one array per arm), call python -m src.train --config ... --seed ...
```

## schedule

### day 1: env + expert + RLPD + baseline A
- [ ] PACE conda env, confirm gym_hil runs headless on a gpu node (MUJOCO_GL=egl)
- [x] `env.py`: own seeded cube placement, ee wrapper, gripper snap, flatten obs to 21-d, `eval_positions()` (generated from a fixed seed, no file)
- [x] `expert.py`: phase from state. both acceptance tests pass (100% / 100%), ~23 steps from reset
- [x] `collect_demos.py`: 20 demos (463 transitions, 20/20 tries succeeded), executed (snapped) actions
- [x] `buffers.py` + `rlpd.py` (batched ensemble, offline pretrain, terminated/truncated) + `train.py` (no interventions yet). end-to-end dry run works
- [x] run the smoke test + expert test on PACE (2026-12-05, H200, driver 615): all pass. expert 99% / 98% at frozen settings.
      env ~113 steps/s on the PACE node (laptop ~190), cuda critic updates ~810/s.
      laptop and PACE are not bit-identical (expert 98/99 vs 99/98): all reported runs come from PACE only
- [x] arm A x 5 seeds submitted: job 7566673
- [x] arm A x 5 done (2026-12-05, landed on RTX Pro 6000 Blackwell, ice-bw-gpu, ~23 min/seed wall).
      final 100-ep success per seed 0-4: 44 / 79 / 73 / 57 / 91% -> mean 69%, sd 18 pp, 95% t-CI ~46-92%.
      every seed is 0-6% until 7.5k, then climbs; most are still rising at 30k (not saturated). cycle time 30 -> 21-30 (expert ~26).
      task difficulty confirmed: room above A for B/C to help. BUT seed variance (sd 18 pp) makes a 5 pp margin unprovable at 5 seeds
      (it would need ~100 seeds per arm) -> see open decisions
- [x] measure steps/s on PACE: ~23 min per 30k-step run, so 4 h walltime is far too generous (shorter -t schedules faster)
- [ ] pilot arm A, 1 seed. check gripper learns to close. decide task difficulty against the 20-70% target
  - pilot 1 (laptop, seed 0, default spawn, 12.5k steps): eval success 0 / 0 / 0 / 20 / 55 / 85% at 0-12.5k, final 84% (50 eps),
    cycle time ~19-22 (expert ~23). gripper learns to close fine. -> too easy, A will be near 100% by 30k
  - pilot 2: widened spawn x [0.25, 0.55], y [-0.25, 0.25] (expert still 100% / 100%, ~27 steps), 30k steps. `configs/pilot_A_wide.yaml`
    result: 0% until 7.5k, then 75 / 85 / 90 / 90 / 100% at 10k-20k, final 100% (50 eps), cycle time ~16 (expert ~27). still too easy.
    learning is a sudden jump (0 -> 75% within 2.5k steps). sigma_Q fell ~0.028 -> ~0.007 as success rose (good sign for an absolute trigger)
  - arrange boxes (fallback #2) is not usable as-is in state mode: `environment_state` is only block1's position
    (other blocks and targets are not observed), plus a new multi-stage expert. needs obs extension work first
  - pilot 3 result: 0% until 5k, noisy climb (15% at 10k, 0% at 15k, 40-50% at 17.5-22.5k), 65-70% at 27.5-30k, final 58% (50 eps).
    cycle ~25-35. in the 20-70% target -> TASK FROZEN with these settings (`configs/base.yaml`). confirm with A x 5 seeds (seed variance may be big)
  - decision (2026-12-04): skip arrange boxes. pilot 3 = wider spawn + random arm start each episode (paper does this) + 5 demos.
    arm start box x [0.30, 0.55], y [-0.20, 0.20], z [0.08, 0.20]; the arm is driven there and settles before the episode
    (tcp error < 0.1 mm, cube undisturbed). expert at these settings: 98% from reset (~26 steps), 99% mid-episode. `configs/pilot_A_hard.yaml`
- [ ] end of day: launch arm A x 5 seeds overnight

done when: A learns something (success climbing) and we've decided the final task setup.

### day 2: interventions + full matrix
- [x] `triggers.py`: rule (B), uncertainty (C), random-from-schedule (R), none (A). shared takeover logic (15 steps, 5 cooldown, max 2)
      (2026-12-05) B pins: away = cos < 0 for 3 steps (xyz only, skipped when either action ~0), stuck = distance to the
      expert's phase target drops < 5 mm over 5 steps in the same phase (target-less phases like "close" count as stuck
      after 5 steps), bounds = cube > 3 cm outside the spawn box (env terminates at 5 cm). the reason is logged per takeover.
      streaks restart after any skipped step (takeover / cooldown)
- [x] signals (sigma_Q, mean_Q, eq. 4) logged per step in every arm: lives in `rlpd.py`, no separate signals.py
- [x] intervention transitions -> both buffers, logged with flag. supervised-steps counter
- [x] C calibration: after pretraining, 10 stochastic policy rollouts on a separate env (not stored, not learned from,
      not counted as env steps), tau = percentile of the signal there, frozen. written to `calibration.json`
- [x] `scripts/trigger_preview.py`: replays C's trigger offline on arm A's step logs (abs vs rel x 80/90/95 pct):
      % of episodes where C would ask, by training step, and whether asking picks out failing episodes. no runs needed
- [x] local smoke runs of B, C, R, D (800 steps): all run end to end, R reproduces C's per-episode counts exactly
- [x] `trigger_preview` on A x 5 (2026-12-05), tau = percentile of the first 1k online steps:
      abs sigma_Q: OUT. % of steps above tau *rises* (p90: 6% -> 22%), C would ask in 77-94% of episodes all run long,
        and high disagreement marks *successful* episodes (AUROC for failure 0.34 < 0.5). the spread scales with Q,
        as feared above, and like the paper's eq. 4 it lights up good states, not risky ones
      rel sigma_Q/|mean_Q|: does pick out failing episodes (AUROC 0.66) but fires on 60-84% of steps after 7.5k at every
        percentile: post-pretraining Q is optimistic (trained only on successful demos), so early states set tau far too low
      -> a percentile of early states does not work for either signal. candidates: rel with tau from a later window or a
        fixed value picked on A's logs, plus persistence (k steps in a row, like B). decide with the C pilots
- [x] A topped up to 10 seeds (5-9): 86 / 96 / 94 / 90 / 65%. A x 10: mean 77.5%, sd 17.5 pp
- [x] 1-seed pilots on PACE (seed 0, 2026-12-05; A seed 0 = 44%, the worst A seed):
      | pilot | final | eval 25k/27.5k/30k | itv steps | supervised | note |
      |---|---|---|---|---|---|
      | B | 74% | 70 / 80 / 86 | 12,888 (43% of steps) | 30,000 | asks in ~100% of eps until 20k, 63% at the end. reasons: away 671, stuck 198, bounds 13. median start step 9 |
      | C abs p90 | 48% | 22 / 24 / 38 | 0 | 0 | never fired: tau 0.23 from post-pretraining rollouts vs online sigma_Q 0.015-0.03. = arm A |
      | C rel p90 | 96% | 46 / 70 / 82 (98 at 30k) | 931 (3%) | 931 | first ask ~6k. asks in 33% of eps at 7.5k -> 2% at 30k: fades out |
      - pretrained critics disagree ~10x more than after the first online updates, so post-pretraining calibration puts tau
        high. for rel that acts as a built-in grace period: C only starts asking once the policy's own failures make the
        signal climb (~6k), then asks less as help raises Q
      - B is expensive and its eval lags its training success (100% with help, 74-86% without): the policy leans on the
        expert. B takeovers rarely finish the task (59 of 719 episodes ended inside a takeover; C 9 of 55) -> keep 15 steps
      - one seed: C rel vs B is a hint, not a result. the 10-seed runs decide
      - honesty notes for the report: the abs/rel choice was made on seed 0, which is also a main seed. the decision rests on
        "abs never fires", not on success numbers. low mean_Q alone predicts episode failure as well as rel does (A x 10
        AUROC 0.73 vs 0.70), so fig 5 must show whether rel adds anything over the plain value estimate
- [x] **FROZEN (2026-12-05), before any multi-seed B/C/R run**:
      - C: signal rel = sigma_Q / (|mean_Q| + 0.05), tau = 90th pct on 10 post-pretraining stochastic rollouts, no grace
      - tau sweep: 70th and 97th pct (`C_p70`, `C_p97`). wider than 80/95 because tau is flat between those
        (p75 0.165, p90 0.194, p95 0.212 in the pilot) and fig 2 needs spread in effort
      - takeovers 15 steps / cooldown 5 / max 2 (unchanged). UTD 4, 2000 pretraining updates (unchanged, what A ran with)
      - primary endpoint: 10 seeds per arm, non-inferiority margin 10 pp on final 100-ep success (bootstrap 95% CI of C - B)
- [ ] eval with fixed cube positions, logging done
- [x] launched B, C, R, C_p70 x 10 (2026-12-06). C_p97 + D waiting on the per-user submit limit (~40 jobs incl. array tasks)
- [x] **preliminary results** (2026-12-06; A, B, C x 10 seeds, R x 7). final 100-ep success, mean (sd):
      | arm | success | itv steps | supervised steps |
      |---|---|---|---|
      | A | 77.5% (17.5) | 0 | 0 |
      | B | 87.3% (9.3) | 12,597 | 30,000 |
      | C | 95.7% (2.0) | 556 | 556 |
      | R (7 seeds) | 96.3% (4.3) | ~400 | ~400 |
      - H1: C - B = +8.4 pp, bootstrap 95% CI [+3, +14] -> non-inferior (and better) with ~23x fewer intervention steps
        and ~54x fewer supervised steps. C - A = +18 pp [+9, +29]. C's seed sd is 2 pp vs A's 17.5
      - H2 NOT supported so far: R = C (paired 7 seeds, C - R = -1.1 pp [-4, +2]); R's mean curve is even slightly ahead.
        timing *within* the episode does not matter here
      - open question this raises: is the gain from *interactive* help at all, or just ~550 extra expert transitions
        (the 5 demos are only 126 transitions, so C ~5x's the expert data)? and does *when in training* the help comes matter?
        -> controls proposed below (A_demos, R_uniform)
- [x] D (HG-DAgger): `src/bc.py` + `algo: bc` in train.py (no separate hgdagger.py). BC trains on the demo buffer, which
      also gets every intervention = HG-DAgger's aggregated set. same 30k env-step budget as the other arms (not "same number
      of episodes as B": BC episodes are shorter early, a step budget is the fairer match). retrain 500 steps every 10 episodes

done when: everything is queued and the first seeds look sane.

### day 3: analysis + report + video
- [x] `analysis/plots.py` (figs 1-4), `analysis/signals_auroc.py` (fig 5), `analysis/table.py` (results table + tests) -> `figures/`.
      all skip arms without results: rsync results/ and rerun as runs finish (2026-12-06: drafted on A, B, C, R x 7)
      - fig 4: C asks mostly with the gripper at table height, 5-25 cm off the cube (pushing the table / missed the cube),
        and its signal is highest there. so C asks in genuinely bad states
      - fig 5 (arm A): absolute sigma_Q and the paper's eq. 4 are *below* 0.5 in every phase (they mark good states).
        C's rel trigger goes 0.37 -> 0.63 -> 0.71 over training; plain low mean_Q is best in every phase (0.58 / 0.68 / 0.79).
        honest reading: what makes C's trigger work is the |mean_Q| normalisation, i.e. "the robot expects to fail".
        a low-mean_Q trigger arm would test whether disagreement adds anything (not run; future work or extra arm)
      - B learns slower than A early (14% vs 21% at 15k) while getting ~45% of steps as expert control
- [x] full results (2026-12-07; all 9 arms x 10 seeds). final success % [95% CI]:
      A 77.5 [66, 87] | B 87.3 [82, 93] | C 95.7 [95, 97] | R 95.7 [93, 98] | D 90.4 [86, 94] |
      C_p70 94.5 [92, 97] | C_p97 90.2 [85, 95] | A_demos 97.9 [97, 99] | R_uniform 95.3 [93, 98]
      - R_uniform: C - R_uniform = +0.4 [-1.7, +2.9] (paired). when in training the help comes doesn't matter either
      - H1 holds: C - B = +8.4 [+3.0, +14.1], with ~12k fewer itv steps and ~29.4k fewer watched steps
      - H2: C - R = 0.0 [-2.3, +2.6] (paired). when C asks within an episode does not matter
      - **A_demos beats C**: -2.2 [-3.7, -0.6], and is at 92% by 15k (C 33%). A_demos gets 498 extra expert
        transitions before training; C gets ~556 during it. so the gain over A is the extra expert data, and handing it
        over up front is better than spreading it as takeovers. the report must say this plainly
      - tau sweep: p70 (688 itv) ~ p90 (556) > p97 (431, 90%): more help helps a little, no sweet spot
      - D (HG-DAgger) is the fastest learner (84% at 5k) but plateaus at ~90%; B vs D: -3.1 [-10.0, +3.8]
      - fig 2 now plots A_demos as a point at its 498 extra demo steps (not as a zero-effort line)
- [x] fill results table: final success, cycle time, intervention steps, supervised steps, 95% CI, non-inferiority result
- [x] fig 3 split into two panels (B, D | asking arms), each with its own y scale (the asking arms are < 5%)
- [ ] report (2-4 pages), outline below. LaTeX for Overleaf: `report/main.tex` + `refs.bib` (2026-12-07; citations checked).
      `bash report/make_overleaf_zip.sh` -> `report/overleaf.zip` to upload. TODO: author names, compile + page-length check on Overleaf
- [x] README: arms table, how to run, how to reproduce each figure, run dir contents, compute (~30 GPU-h)
- [ ] video: record new segment, cut into the existing 12-15 min video
      - [x] clips (2026-12-07, `scripts/record_video.py`, in gitignored `videos/`): final policies A/B/C/D seed 0 on the
        same 3 starts; C asking at 4k / 6k steps; C vs B side by side on the same 6k-step policy and starts.
        the mid-training clips come from a local C seed-0 run to 10k steps with checkpoints (`videos/runs/`,
        not part of the results: 9% success at 10k)
      - [ ] voice-over + cut (segment outline below)
- [ ] run extras if gpus are idle

## report outline (2-4 pages)

1. background (~0.5 pg): HIL-SERL in one paragraph, the human effort problem, related work on "when to ask for help" (Xie et al. 2022 proactive interventions, HULA 2023, INSIGHT 2025)
2. modification (~0.75 pg): critic-disagreement trigger, frozen tau, why it's free given RLPD's ensemble, how it differs from the paper's eq. 4 (uncertainty vs criticality)
3. setup (~0.5 pg): env, expert, arms, shared takeover rules, seeds, eval protocol, what we simplified vs paper, B is an oracle
4. results (~1 pg): figs 2 + 5 for sure, others if space. results table
5. discussion (~0.5 pg): did H1/H2/H3 hold, why, limitations (state obs, absolute proprio, scripted oracle human, one task, snapped gripper instead of grasp critic, sync loop), future work (VLM reward, VLA fine-tuning like pi*0.6 / EXPO-FT)

## video segment (~3-4 min to add)

1. what we changed and why (30s)
2. sim setup + clip of expert taking over (45s)
3. clip of C asking for help vs B (30s)
4. main plot: success vs intervention steps (60s)
5. why it worked / failed, fig 5 (45s)
6. limitations + takeaway (30s)

## cut order if we fall behind

1. extras (3rd tau value, noise sweep, arrange boxes)
2. D (HG-DAgger)
3. tau sweep down to the single frozen tau
4. drop to 3 seeds
5. never cut: A, B, C, R and figs 1, 2, 5. that's the minimum project

## related papers to cite / skim

- HIL-SERL (Luo et al. 2024): the paper
- RLPD (Ball et al. 2023): the algo
- SERL (Luo et al. 2024): predecessor, has the franka sim this env comes from
- HG-DAgger (Kelly et al. 2018): baseline D
- When to Ask for Help (Xie et al. 2022), HULA (Singi et al. 2023): prior "ask for help" work
- INSIGHT (2025): uncertainty-based help triggers for VLAs
- OHP-RL (2026), Preference-Calibrated HIL-RL (2026): recent work on using interventions better
- pi*0.6 / RECAP (Physical Intelligence 2025), EXPO-FT (2026): where this is heading (RL fine-tuning of big robot models)

## decisions (2026-12-04)

- [x] C trigger: chosen from pilot logs (absolute vs relative, calibration states, percentile, grace period), frozen before seed runs
- [x] eq. 4: offline analysis only (fig 5), not a trained arm
- [x] R: copies C's per-episode takeover counts and lengths, seed by seed, random start step only
- [x] gripper: 3-way snap open/stay/close, executed (snapped) value stored in buffers for policy and expert
- [x] takeovers: 15 steps max, 5-step cooldown, max 2 per episode, same for B, C, R (and D)
- [x] H1 framed as non-inferiority ("not worse, but cheaper"). tau sweep ahead of D
- [x] too easy -> widen spawn, then arrange boxes, then fewer demos
- [x] ownership: one person implements first, teammates review after

## open decisions

- [x] final task + difficulty: wider spawn + random arm start + 5 demos (A pilot: 58% at 30k)
- [x] UTD 4 (what A ran with; changing it now would mean rerunning A)
- [x] non-inferiority margin: 10 pp, 10 seeds (frozen 2026-12-05). was 5 pp default, confirm before seed runs. A x 5 showed seed sd ~18 pp on final success, so 5 pp at
      5 seeds can't be shown. averaging the last 3 evals (25k-30k) barely helps (sd 16.5 vs 18.5 pp): the noise is between
      seeds, not eval noise. proposal: 10 seeds per arm (runs are ~23 min, cheap), margin 10 pp, and report honestly that
      even then C must come out ~6 pp above B for the lower bound to clear -10 pp. B/C variance may be lower than A's (check)
- [x] number of offline pretraining updates: 2000, same for all arms (what A ran with)
- [x] frozen C trigger values: rel, p90, post-pretraining calibration, no grace (day 2 section)
