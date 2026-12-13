"""
train.py - Co-evolution PPO (with invalid-action masking) for Agent_Alpha and Agent_Beta.

* Two independent networks (AlphaNet / BetaNet, see models.py) each with their own Adam optimiser.
* Each iteration plays `--games` full matches (to 21) in lock-step; the mix of opponents is
    - alpha vs beta (both learn)                                 : 1 - p_pool - p_heur
    - learner vs a frozen *past checkpoint* of the other agent   : p_pool  (opponent pool)
    - learner vs the hand-written heuristic baseline             : p_heur  (keeps basics from being forgotten)
* PPO: clipped surrogate, GAE, entropy bonus (annealed), per-minibatch padding of the variable
  legal-action sets; illegal / padded actions carry -inf logits.
* Reward: terminal +1/-1 on match end  +  w(t) * (my_mano_points - opp_mano_points) at the end of every
  mano, w annealed linearly from --shaping-start to --shaping-end.
* Logs: CSV (always) + TensorBoard (if installed).  Checkpoints: checkpoints/{alpha,beta}_latest.pt and
  every --ckpt-every iterations.

Quick start:   python train.py --iters 200 --games 64
"""
from __future__ import annotations

import argparse
import copy
import csv
import os
import random
import time
from collections import defaultdict
from typing import Dict, List

import numpy as np
import torch

from agents import HeuristicPolicy, NetPolicy, Policy, run_matches
from models import (AGENT_ARCH, build_model, masked_entropy, masked_log_probs, pad_batch, save_checkpoint)
from scopa_env import ScopaEnv, action_str


# --------------------------------------------------------------------------- trajectories / GAE
class Traj:
    """Transitions of ONE player in ONE match."""
    __slots__ = ("s", "f", "a", "logp", "v", "r")

    def __init__(self):
        self.s, self.f, self.a, self.logp, self.v, self.r = [], [], [], [], [], []

    def add(self, s, f, a, logp, v):
        self.s.append(s); self.f.append(f); self.a.append(a)
        self.logp.append(logp); self.v.append(v); self.r.append(0.0)

    def add_reward(self, x):
        if self.r:
            self.r[-1] += x


class Buffer:
    def __init__(self):
        self.s, self.f, self.a, self.logp, self.adv, self.ret = [], [], [], [], [], []

    def add_traj(self, t: Traj, gamma: float, lam: float):
        n = len(t.r)
        if n == 0:
            return
        adv = np.zeros(n, dtype=np.float32)
        last = 0.0
        for i in reversed(range(n)):                      # episode always terminates -> V(next) = 0
            nv = t.v[i + 1] if i + 1 < n else 0.0
            delta = t.r[i] + gamma * nv - t.v[i]
            last = delta + gamma * lam * last
            adv[i] = last
        self.s += t.s; self.f += t.f; self.a += t.a; self.logp += t.logp
        self.adv += adv.tolist()
        self.ret += (adv + np.array(t.v, dtype=np.float32)).tolist()

    def __len__(self):
        return len(self.s)


# --------------------------------------------------------------------------- PPO update
def ppo_update(net, opt, buf: Buffer, cfg, ent_coef: float) -> Dict[str, float]:
    n = len(buf)
    if n == 0:
        return {}
    adv = np.array(buf.adv, dtype=np.float32)
    adv = (adv - adv.mean()) / (adv.std() + 1e-8)
    ret = np.array(buf.ret, dtype=np.float32)
    old_logp = np.array(buf.logp, dtype=np.float32)
    acts = np.array(buf.a, dtype=np.int64)
    stats = defaultdict(list)
    net.train()
    for _ in range(cfg.epochs):
        perm = np.random.permutation(n)
        for st in range(0, n, cfg.minibatch):
            ix = perm[st:st + cfg.minibatch]
            s, f, m = pad_batch([buf.s[i] for i in ix], [buf.f[i] for i in ix])
            logits, value = net(s, f, m)
            logp_all = masked_log_probs(logits)
            a = torch.from_numpy(acts[ix])
            logp = logp_all.gather(1, a.unsqueeze(1)).squeeze(1)
            ratio = (logp - torch.from_numpy(old_logp[ix])).exp()
            A = torch.from_numpy(adv[ix])
            pg = -torch.min(ratio * A, ratio.clamp(1 - cfg.clip, 1 + cfg.clip) * A).mean()
            vl = 0.5 * (value - torch.from_numpy(ret[ix])).pow(2).mean()
            ent = masked_entropy(logits, m).mean()
            loss = pg + cfg.vf_coef * vl - ent_coef * ent
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), cfg.max_grad_norm)
            opt.step()
            stats["pg"].append(pg.item()); stats["vl"].append(vl.item()); stats["ent"].append(ent.item())
            stats["kl"].append((old_logp[ix] - logp.detach().numpy()).mean())
            stats["clipfrac"].append(((ratio - 1).abs() > cfg.clip).float().mean().item())
    net.eval()
    return {k: float(np.mean(v)) for k, v in stats.items()}


# --------------------------------------------------------------------------- self-play iteration
class Seat:
    """One side of a match: a Policy plus (optionally) the learner key whose buffer receives data."""
    def __init__(self, policy: Policy, learner: str = None, tag: str = ""):
        self.policy, self.learner, self.tag = policy, learner, tag


def match_metrics(env: ScopaEnv, p: int) -> Dict[str, float]:
    """Per-match behavioural stats for player p, from env.mano_history."""
    H = env.mano_history
    n = len(H)
    ace_turns = [(t // 2) + 1 for h in H for t in h["ace_plays"][p]]   # own-turn index 1..18 within the mano
    return {
        "manos": n,
        "mano_diff": sum(h["points"][p] - h["points"][1 - p] for h in H),
        "scopas": sum(h["scopas"][p] for h in H),
        "seq_done": sum(1 for h in H if h["seq"][p] >= 3),
        "ace_turn_sum": sum(ace_turns), "ace_count": len(ace_turns),
        "won": float(env.winner == p),
    }


def play_iteration(cfg, nets, pools, frozen_cache, it, shaping_w, rng):
    """Collect `cfg.games` matches. Returns per-learner buffers and logging stats."""
    heur = HeuristicPolicy(rng.randrange(10 ** 9))
    learners = {k: NetPolicy(nets[k], name=k, greedy=False, learn=True) for k in nets}

    def frozen(key):
        pool = pools[key]
        j = rng.randrange(len(pool))
        ck = (key, id(pool[j]))
        if ck not in frozen_cache:
            net = build_model(AGENT_ARCH[key]); net.load_state_dict(pool[j]); net.eval()
            frozen_cache[ck] = NetPolicy(net, name=f"{key}_pool", greedy=False)
        return frozen_cache[ck]

    jobs = []
    for g in range(cfg.games):
        x = rng.random()
        if x < cfg.p_heur:
            k = rng.choice(["alpha", "beta"])
            jobs.append(("heur", k, [Seat(learners[k], k), Seat(heur, None, "heur")]))
        elif x < cfg.p_heur + cfg.p_pool and all(len(pools[k]) for k in pools):
            k = rng.choice(["alpha", "beta"]); o = "beta" if k == "alpha" else "alpha"
            jobs.append(("pool", k, [Seat(learners[k], k), Seat(frozen(o), None, o + "_pool")]))
        else:
            jobs.append(("self", "alpha", [Seat(learners["alpha"], "alpha"), Seat(learners["beta"], "beta")]))
    for _, _, seats in jobs:                      # random seat assignment
        if rng.random() < 0.5:
            seats.reverse()

    envs = [ScopaEnv(seed=rng.randrange(10 ** 9)) for _ in jobs]
    trajs = [[Traj(), Traj()] for _ in jobs]
    seat_pols = [(j[2][0].policy, j[2][1].policy) for j in jobs]

    def on_decision(i, p, env, req, dec):
        if jobs[i][2][p].learner:
            trajs[i][p].add(req.state, req.feats, dec.idx, dec.logp, dec.value)

    def on_step(i, p, env, info):
        if info.mano_over:
            d = info.mano_points
            for q in (0, 1):
                trajs[i][q].add_reward(shaping_w * (d[q] - d[1 - q]))
            if info.match_over:
                for q in (0, 1):
                    trajs[i][q].add_reward(1.0 if env.winner == q else -1.0)

    run_matches(envs, seat_pols, on_decision=on_decision, on_step=on_step)

    bufs = {k: Buffer() for k in nets}
    stats = defaultdict(lambda: defaultdict(list))        # stats[group][metric] -> list
    for i, (kind, _, seats) in enumerate(jobs):
        for p in (0, 1):
            if seats[p].learner:
                bufs[seats[p].learner].add_traj(trajs[i][p], cfg.gamma, cfg.lam)
        for p in (0, 1):
            if seats[p].learner:
                m = match_metrics(envs[i], p)
                key = f"{seats[p].learner}_vs_{'beta' if kind == 'self' and seats[p].learner == 'alpha' else 'alpha' if kind == 'self' else seats[1-p].tag}"
                for mk, mv in m.items():
                    stats[key][mk].append(mv)
    return bufs, stats


# --------------------------------------------------------------------------- evaluation (greedy)
def evaluate(nets, n_matches, seed):
    out = {}
    rng = random.Random(seed)
    pa = NetPolicy(nets["alpha"], greedy=True); pb = NetPolicy(nets["beta"], greedy=True)
    heur = HeuristicPolicy(seed)
    pairs = {"alpha_vs_beta": (pa, pb, "alpha"), "alpha_vs_heur": (pa, heur, "alpha"),
             "beta_vs_heur": (pb, heur, "beta")}
    for name, (x, y, _) in pairs.items():
        envs = [ScopaEnv(seed=rng.randrange(10 ** 9)) for _ in range(n_matches)]
        sp = [(x, y) if i % 2 == 0 else (y, x) for i in range(n_matches)]
        run_matches(envs, sp)
        wins = sum(1 for i, e in enumerate(envs) if (e.winner == 0) == (i % 2 == 0))
        out[name] = wins / n_matches
    return out


# --------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--iters", type=int, default=200)
    ap.add_argument("--games", type=int, default=64, help="matches per iteration")
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--gamma", type=float, default=0.995)
    ap.add_argument("--lam", type=float, default=0.95)
    ap.add_argument("--clip", type=float, default=0.2)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--minibatch", type=int, default=512)
    ap.add_argument("--vf-coef", type=float, default=0.5)
    ap.add_argument("--ent-start", type=float, default=0.02)
    ap.add_argument("--ent-end", type=float, default=0.003)
    ap.add_argument("--max-grad-norm", type=float, default=0.5)
    ap.add_argument("--shaping-start", type=float, default=0.08)
    ap.add_argument("--shaping-end", type=float, default=0.01)
    ap.add_argument("--p-pool", type=float, default=0.3)
    ap.add_argument("--p-heur", type=float, default=0.1)
    ap.add_argument("--pool-every", type=int, default=10)
    ap.add_argument("--pool-size", type=int, default=8)
    ap.add_argument("--eval-every", type=int, default=10)
    ap.add_argument("--eval-matches", type=int, default=100)
    ap.add_argument("--ckpt-every", type=int, default=25)
    ap.add_argument("--out", default="checkpoints")
    ap.add_argument("--log-dir", default="runs")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--resume", action="store_true", help="continue from checkpoints/*_latest.pt")
    cfg = ap.parse_args()

    torch.set_num_threads(cfg.threads)
    random.seed(cfg.seed); np.random.seed(cfg.seed); torch.manual_seed(cfg.seed)
    rng = random.Random(cfg.seed)
    os.makedirs(cfg.out, exist_ok=True); os.makedirs(cfg.log_dir, exist_ok=True)

    nets = {k: build_model(AGENT_ARCH[k]) for k in ("alpha", "beta")}
    start_it = 1
    if cfg.resume:
        for k in nets:
            p = os.path.join(cfg.out, f"{k}_latest.pt")
            if os.path.exists(p):
                ck = torch.load(p, weights_only=False)
                nets[k].load_state_dict(ck["state_dict"]); start_it = max(start_it, ck.get("iter", 0) + 1)
        print(f"resumed at iteration {start_it}")
    for n in nets.values():
        n.eval()
    opts = {k: torch.optim.Adam(nets[k].parameters(), lr=cfg.lr, eps=1e-5) for k in nets}
    pools: Dict[str, List[dict]] = {k: [copy.deepcopy(nets[k].state_dict())] for k in nets}
    frozen_cache: dict = {}

    writer = None
    try:
        from torch.utils.tensorboard import SummaryWriter
        writer = SummaryWriter(cfg.log_dir)
    except Exception:
        print("(tensorboard not available - CSV logging only)")

    csv_path = os.path.join(cfg.log_dir, "train_log.csv")
    new_file = not os.path.exists(csv_path) or not cfg.resume
    fcsv = open(csv_path, "a" if cfg.resume else "w", newline="")
    cols = ["iter", "time_s", "decisions", "shaping_w", "ent_coef",
            "alpha_winrate_vs_beta", "alpha_mano_diff_vs_beta", "scopa_per_mano_alpha", "scopa_per_mano_beta",
            "ace_turn_alpha", "ace_turn_beta", "seqrate_alpha", "seqrate_beta",
            "alpha_winrate_vs_pool", "beta_winrate_vs_pool", "alpha_winrate_vs_heur", "beta_winrate_vs_heur",
            "alpha_pg", "alpha_vl", "alpha_ent", "alpha_kl", "beta_pg", "beta_vl", "beta_ent", "beta_kl",
            "eval_alpha_vs_beta", "eval_alpha_vs_heur", "eval_beta_vs_heur"]
    cw = csv.DictWriter(fcsv, fieldnames=cols)
    if new_file or not cfg.resume:
        cw.writeheader()

    t0 = time.time()
    total_it = start_it + cfg.iters - 1
    for it in range(start_it, total_it + 1):
        frac = (it - start_it) / max(1, cfg.iters - 1)
        w = cfg.shaping_start + (cfg.shaping_end - cfg.shaping_start) * frac
        ec = cfg.ent_start + (cfg.ent_end - cfg.ent_start) * frac
        bufs, stats = play_iteration(cfg, nets, pools, frozen_cache, it, w, rng)
        row = {"iter": it, "shaping_w": w, "ent_coef": ec, "decisions": sum(len(b) for b in bufs.values())}
        for k in nets:
            for mk, mv in ppo_update(nets[k], opts[k], bufs[k], cfg, ec).items():
                if f"{k}_{mk}" in cols:
                    row[f"{k}_{mk}"] = mv

        def agg(group, metric, fn=np.mean):
            v = stats.get(group, {}).get(metric)
            return float(fn(v)) if v else None

        def ratio(group, num, den):
            s = stats.get(group, {})
            d = sum(s.get(den, []))
            return float(sum(s.get(num, [])) / d) if d else None

        row["alpha_winrate_vs_beta"] = agg("alpha_vs_beta", "won")
        row["alpha_mano_diff_vs_beta"] = agg("alpha_vs_beta", "mano_diff")
        for k in ("alpha", "beta"):
            g = f"{k}_vs_{'beta' if k == 'alpha' else 'alpha'}"
            row[f"scopa_per_mano_{k}"] = ratio(g, "scopas", "manos")
            row[f"seqrate_{k}"] = ratio(g, "seq_done", "manos")
            row[f"ace_turn_{k}"] = ratio(g, "ace_turn_sum", "ace_count")
            pool_stats = [s for gname, s in stats.items() if gname.startswith(f"{k}_vs_") and "pool" in gname]
            if pool_stats:
                row[f"{k}_winrate_vs_pool"] = float(np.mean(sum((s["won"] for s in pool_stats), [])))
            hs = stats.get(f"{k}_vs_heur")
            if hs:
                row[f"{k}_winrate_vs_heur"] = float(np.mean(hs["won"]))

        if it % cfg.pool_every == 0:
            for k in nets:
                pools[k].append(copy.deepcopy(nets[k].state_dict()))
                if len(pools[k]) > cfg.pool_size:
                    del pools[k][1 + rng.randrange(len(pools[k]) - 1)]   # keep the oldest snapshot always
        if it % cfg.eval_every == 0 or it == total_it:
            ev = evaluate(nets, cfg.eval_matches, seed=10_000 + it)
            row.update({"eval_alpha_vs_beta": ev["alpha_vs_beta"], "eval_alpha_vs_heur": ev["alpha_vs_heur"],
                        "eval_beta_vs_heur": ev["beta_vs_heur"]})
        row["time_s"] = round(time.time() - t0, 1)
        cw.writerow(row); fcsv.flush()
        if writer:
            for c, v in row.items():
                if c not in ("iter",) and v is not None:
                    writer.add_scalar(c, v, it)
        for k in nets:
            save_checkpoint(os.path.join(cfg.out, f"{k}_latest.pt"), nets[k], iter=it)
            if it % cfg.ckpt_every == 0 or it == total_it:
                save_checkpoint(os.path.join(cfg.out, f"{k}_iter{it:05d}.pt"), nets[k], iter=it)

        msg = f"[it {it:4d}/{total_it}] {row['time_s']:7.1f}s dec={row['decisions']:6d}"
        if row.get("alpha_winrate_vs_beta") is not None:
            msg += f" | A-vs-B win={row['alpha_winrate_vs_beta']:.2f}"
        for k in ("alpha", "beta"):
            if row.get(f"{k}_winrate_vs_heur") is not None:
                msg += f" {k[0].upper()}-vs-heur={row[f'{k}_winrate_vs_heur']:.2f}"
        if "eval_alpha_vs_heur" in row and row["eval_alpha_vs_heur"] is not None:
            msg += f" || EVAL A/B={row['eval_alpha_vs_beta']:.2f} A/H={row['eval_alpha_vs_heur']:.2f} B/H={row['eval_beta_vs_heur']:.2f}"
        print(msg, flush=True)

    fcsv.close()
    if writer:
        writer.close()
    print(f"done. checkpoints in {cfg.out}/, logs in {cfg.log_dir}/")


if __name__ == "__main__":
    main()
