"""Main loop: rollout, (maybe) intervene, update, eval, log. One process = one (arm, seed).

    uv run python -m src.train --config configs/A_no_itv.yaml --seed 0 [key.sub=value ...]

Outputs in results/<arm>/seed<k>/:
  config.yaml          resolved config
  episodes.csv         one row per training episode
  eval.csv             periodic deterministic evals (no interventions)
  steps/*.npz          per-step logs (signals, tcp/cube pos, is_itv) for figs 4-5
  takeovers.jsonl      per-episode takeover starts + lengths (R copies C's)
  final.json           final 100-episode eval
  agent.pt             final weights
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
import yaml

from .buffers import ReplayBuffer, sample_mixed
from .collect_demos import collect
from .config import load_config
from .env import ACT_DIM, IDX_CUBE, IDX_TCP, OBS_DIM, eval_positions, make_env
from .eval import evaluate
from .expert import ScriptedExpert
from .rlpd import RLPDAgent, get_device
from .triggers import TakeoverManager, make_trigger


class CsvLog:
    def __init__(self, path: Path):
        self.path, self.f, self.w = path, None, None

    def write(self, row: dict):
        if self.w is None:
            self.f = open(self.path, "w", newline="")
            self.w = csv.DictWriter(self.f, fieldnames=list(row))
            self.w.writeheader()
        self.w.writerow(row)
        self.f.flush()


class StepLog:
    """Per-step arrays, flushed to steps/steps_XXXX.npz every N episodes."""

    def __init__(self, out_dir: Path, flush_every: int):
        self.dir = out_dir / "steps"
        self.dir.mkdir(parents=True, exist_ok=True)
        self.flush_every, self.n_eps, self.chunk = flush_every, 0, 0
        self.rows = []

    def add(self, **row):
        self.rows.append(row)

    def end_episode(self):
        self.n_eps += 1
        if self.n_eps % self.flush_every == 0:
            self.flush()

    def flush(self):
        if not self.rows:
            return
        arrays = {k: np.asarray([r[k] for r in self.rows]) for k in self.rows[0]}
        np.savez_compressed(self.dir / f"steps_{self.chunk:04d}.npz", **arrays)
        self.chunk, self.rows = self.chunk + 1, []


def seed_everything(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("overrides", nargs="*", help="dotted overrides, e.g. agent.utd=8 total_env_steps=5000")
    args = p.parse_args()

    cfg = load_config(args.config, args.overrides)
    seed = args.seed
    out = Path(cfg["out_root"]) / cfg["arm"] / f"seed{seed}"
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.yaml").write_text(yaml.safe_dump({**cfg, "seed": seed}, sort_keys=False))

    seed_everything(seed)
    rng = np.random.default_rng(seed)
    device = get_device(cfg["device"])

    env_kw = dict(spawn_bounds=cfg["spawn_bounds"], ee_step=cfg["ee_step"], ee_start_bounds=cfg.get("ee_start_bounds"))
    env = make_env(seed=seed, **env_kw)
    eval_env = make_env(seed=seed + 10_000, **env_kw)
    ev = cfg["eval"]
    eval_pos = eval_positions(max(ev["n_eps"], ev["final_n_eps"]), spawn_bounds=cfg["spawn_bounds"],
                              ee_start_bounds=cfg.get("ee_start_bounds"), seed=ev["positions_seed"])
    expert = ScriptedExpert(noise_std=cfg["expert_noise"], ee_step=cfg["ee_step"],
                            rng=np.random.default_rng(seed + 1000))

    # demos are regenerated from the config (seeded, ~1 s) so jobs never depend on a shared file
    d = cfg["demos"]
    demos, demo_stats = collect(d["n"], d["noise"], d["seed"], cfg["spawn_bounds"], cfg["ee_step"],
                                cfg.get("ee_start_bounds"))
    np.savez(out / "demos.npz", **demos)
    print(f"demos: {demo_stats}")
    cap = cfg["buffer_capacity"]
    demo_buf = ReplayBuffer(OBS_DIM, ACT_DIM, cap)
    online_buf = ReplayBuffer(OBS_DIM, ACT_DIM, cap)
    demo_buf.add_many(demos)

    A = cfg["agent"]
    agent = RLPDAgent(OBS_DIM, ACT_DIM, A, device)
    sample = lambda: sample_mixed(demo_buf, online_buf, A["batch"], rng, device)  # noqa: E731

    trigger = make_trigger(cfg["trigger"])
    tk = cfg["takeover"]
    manager = TakeoverManager(tk["max_len"], tk["cooldown"], tk["max_per_ep"])
    sig_cfg = cfg["signals"]

    ep_log, eval_log = CsvLog(out / "episodes.csv"), CsvLog(out / "eval.csv")
    step_log = StepLog(out, cfg["log"]["steps_flush_every"])
    takeover_f = open(out / "takeovers.jsonl", "w")

    # ---- offline pretraining on demos (same for every arm)
    t0 = time.time()
    for _ in range(cfg["pretrain_updates"]):
        agent.update(sample, utd=1)
    print(f"pretrained {cfg['pretrain_updates']} updates in {time.time() - t0:.0f}s on {device}")

    def run_eval(env_step: int, n: int):
        r = evaluate(agent, eval_env, eval_pos[:n])
        eval_log.write({"env_step": env_step, **r})
        print(f"[eval] step {env_step:6d} success {r['success_rate']:.2f} cycle {r['cycle_time']:.1f}")
        return r

    run_eval(0, ev["n_eps"])

    # ---- online loop
    total = cfg["total_env_steps"]
    episode, t = 0, 0
    obs, _ = env.reset()
    manager.reset_episode()
    trigger.reset_episode(episode)
    expert.reset()
    ep = dict(ret=0.0, itv=0, sig=[], meanq=[], starts=[])
    cum_itv, cum_supervised = 0, 0
    t_start, upd_info = time.time(), {}

    for env_step in range(1, total + 1):
        sig = agent.signals(obs, sig_cfg["eq4_samples"], sig_cfg["eq4_noise"])
        a_pi = agent.act(obs)
        ctx = dict(obs=obs, t=t, episode=episode, signals=sig, policy_action=a_pi, expert=expert,
                   can_start=manager.can_start)
        fires = manager.can_start and trigger.fires(ctx)
        in_ctrl, started = manager.step(fires)
        if started:
            expert.reset()
            ep["starts"].append(t)
        action = expert.act(obs) if in_ctrl else a_pi

        nxt, r, term, trunc, info = env.step(action)
        a_exec = info["executed_action"]
        online_buf.add(obs, a_exec, r, nxt, term, in_ctrl)
        if in_ctrl:  # interventions go into BOTH buffers (paper)
            demo_buf.add(obs, a_exec, r, nxt, term, True)

        step_log.add(env_step=env_step, episode=episode, t=t, tcp=obs[IDX_TCP], cube=obs[IDX_CUBE],
                     sigma_q=sig["sigma_q"], mean_q=sig["mean_q"], eq4_var=sig.get("eq4_var", np.nan),
                     is_itv=in_ctrl, reward=r)
        ep["ret"] += r
        ep["itv"] += int(in_ctrl)
        ep["sig"].append(sig["sigma_q"])
        ep["meanq"].append(sig["mean_q"])
        cum_itv += int(in_ctrl)
        cum_supervised += 1 if getattr(trigger, "needs_watching", False) else int(in_ctrl)

        upd_info = agent.update(sample, A["utd"])
        obs, t = nxt, t + 1

        if term or trunc:
            ep_log.write({
                "env_step": env_step, "episode": episode, "success": int(info["success"]), "length": t,
                "return": ep["ret"], "itv_steps": ep["itv"], "n_takeovers": manager.count,
                "cum_itv_steps": cum_itv, "cum_supervised_steps": cum_supervised,
                "sigma_q_mean": float(np.mean(ep["sig"])), "sigma_q_max": float(np.max(ep["sig"])),
                "mean_q_mean": float(np.mean(ep["meanq"])),
                "alpha": upd_info.get("alpha"), "critic_loss": upd_info.get("critic_loss"),
            })
            takeover_f.write(json.dumps({"episode": episode, "starts": ep["starts"],
                                         "lengths": manager.lengths, "length": t}) + "\n")
            step_log.end_episode()
            if episode % cfg["log"]["print_every"] == 0:
                sps = env_step / (time.time() - t_start)
                print(f"ep {episode:4d} step {env_step:6d} succ {int(info['success'])} len {t:3d} "
                      f"itv {ep['itv']:2d} sigQ {np.mean(ep['sig']):.4f} Q {np.mean(ep['meanq']):.3f} "
                      f"alpha {upd_info.get('alpha', 0):.4f} | {sps:.1f} steps/s")
            episode, t = episode + 1, 0
            obs, _ = env.reset()
            manager.reset_episode()
            trigger.reset_episode(episode)
            expert.reset()
            ep = dict(ret=0.0, itv=0, sig=[], meanq=[], starts=[])

        if env_step % ev["every"] == 0:
            run_eval(env_step, ev["n_eps"])

    step_log.flush()
    takeover_f.close()
    final = evaluate(agent, eval_env, eval_pos[: ev["final_n_eps"]])
    final.update(cum_itv_steps=cum_itv, cum_supervised_steps=cum_supervised, episodes=episode,
                 wall_min=(time.time() - t_start) / 60)
    (out / "final.json").write_text(json.dumps(final, indent=2))
    torch.save(agent.state_dict(), out / "agent.pt")
    print(f"[final] {final}")


if __name__ == "__main__":
    main()
