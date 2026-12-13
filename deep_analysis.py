"""
deep_analysis.py - Two deeper questions about the trained agents.

 1. HAND PREDICTION.  Can Alpha infer Beta's hand (and vice versa)?
    Neither network has an explicit opponent model, so we *probe* it: a linear probe is trained on the agent's
    hidden layer to predict which cards the opponent holds.  The probe is a residual on top of pure card
    counting (each unseen card gets probability  hand_size / n_unseen), so any gain over that baseline is
    information beyond card counting.  Controls: a probe on the raw input features, and one that also sees the
    opponent's last move (public history the memoryless agents do NOT get).
    Note: in part 2 of a mano the deck is empty, so unseen cards == opponent's hand exactly (card counting
    solves it); real uncertainty exists only in part 1 (18 deck cards + opponent hand are unseen).

 2. STRATEGY IDENTIFICATION.  What are the agents trying to maximise?
    * points per mano by category (coins, maratona, primiera, cards, settebello, scope)
    * "revealed preferences": a conditional-logit model fitted on every legal-action choice, giving the implicit weight
      the agent puts on features such as Scopa, captured coins, 7s/6s/Aces, Settebello, the next maratona card,
      leaving a scopa-able table, dumping key cards ... (validated on the hand-written heuristic whose weights we know)

Usage:  python deep_analysis.py --matches 500       -> results/deep_*.png, results/deep_analysis.json, results/deep_report.md
"""
from __future__ import annotations

import argparse
import json
import os
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F

from agents import HeuristicPolicy, NetPolicy, run_matches
from analyze_strategies import COL, GRID, INK, INK2   # shared chart style (also sets rcParams)
from models import load_checkpoint
from scopa_env import SETTEBELLO, ScopaEnv, card_id, maratona_length, rank_of, suit_of, ORI

K = 80
CATS = ["coins", "maratona", "primiera", "cards", "settebello", "scope"]
PREF_NAMES = ["scopa", "cards taken", "coins taken", "sevens taken", "sixes taken", "aces taken", "settebello taken", "next maratona card",
              "opp. scopa risk", "leaves table sum<=10", "places (no capture)", "uses an Ace",
              "dumps low coin (maratona)", "dumps a 7", "dumps settebello"]


class Rec:
    def __init__(self):
        self.state, self.unseen, self.target, self.opp_h, self.phase = [], [], [], [], []
        self.match, self.last = [], []
        self.pref_X, self.pref_y, self.pref_m = [], [], []
        self.threat = {0: [0, 0, 0.0, 0], 1: [0, 0, 0.0, 0]}   # phase -> [mixed decisions, chose threatened, sum frac threatened opts, n]


def pref_features(env, p, req):
    run = maratona_length(env.piles[p])
    need = card_id(ORI, run + 1) if run < 10 else -1
    X = np.zeros((len(req.actions), len(PREF_NAMES)), dtype=np.float32)
    for j, (card, cap) in enumerate(req.actions):
        row = req.feats[j]
        allc = (cap + (card,)) if (cap or rank_of(card) == 1) else ()
        place = bool(row[K])
        X[j] = [row[K + 2], row[K + 8] * 8, row[K + 5] * 5, row[K + 6] * 4, row[K + 16] * 4, row[K + 17] * 4, row[K + 7], float(need in allc),
                row[K + 15], float(row[K + 11] > 0 and row[K + 12] == 0), float(place), row[K + 14],
                float(place and suit_of(card) == ORI and rank_of(card) <= 5),
                float(place and rank_of(card) == 7 and card != SETTEBELLO), float(place and card == SETTEBELLO)]
    return X


def threatens(table_after, hand, played_after):
    """True if the opponent (holding `hand`) could clear `table_after` with a non-Ace card for a Scopa."""
    if not table_after or played_after == 35:                     # empty table / opponent's card would be #36
        return False
    tot = sum(rank_of(c) for c in table_after)
    for c in hand:
        r = rank_of(c)
        if r == 1:
            continue
        if len(table_after) == 1:
            if rank_of(table_after[0]) == r:
                return True
        elif tot == r:
            return True
    return False


def collect(nameA, polA, nameB, polB, n, seed, store_prefs=True):
    envs = [ScopaEnv(seed=seed + i) for i in range(n)]
    names = [(nameA, nameB) if i % 2 == 0 else (nameB, nameA) for i in range(n)]
    seats = [(polA, polB) if i % 2 == 0 else (polB, polA) for i in range(n)]
    rec = {nameA: Rec(), nameB: Rec()}
    last = [[None, None] for _ in range(n)]
    pts = {nameA: defaultdict(float), nameB: defaultdict(float)}
    cnt = {nameA: 0, nameB: 0}

    def on_decision(i, p, env, req, dec):
        r = rec[names[i][p]]
        o = 1 - p
        u = np.zeros(40, np.float32); u[env.unseen_cards(p)] = 1
        t = np.zeros(40, np.float32); t[env.hands[o]] = 1
        lv = np.zeros(81, np.float32)
        la = last[i][o]
        if la is not None and la[2] == env.mano_number:
            lv[la[0]] = 1
            for c in la[1]:
                lv[40 + c] = 1
            lv[80] = float(not la[1] and rank_of(la[0]) != 1)       # opponent placed a card (no capture)
        r.state.append(req.state); r.unseen.append(u); r.target.append(t); r.opp_h.append(len(env.hands[o]))
        r.phase.append(env.phase); r.match.append(i); r.last.append(lv)
        if store_prefs and len(req.actions) > 1:
            r.pref_X.append(pref_features(env, p, req)); r.pref_y.append(dec.idx); r.pref_m.append(i)
        card, cap = req.actions[dec.idx]
        last[i][p] = (card, cap, env.mano_number)
        if len(req.actions) > 1 and env.played != 17:             # (after card 18 the opponent is re-dealt)
            thr = []
            for c, cp in req.actions:
                if rank_of(c) == 1:
                    after = []
                elif cp:
                    after = [t for t in env.table if t not in cp]
                else:
                    after = env.table + [c]
                thr.append(threatens(after, env.hands[o], env.played + 1))
            if 0 < sum(thr) < len(thr):                           # a real safe-vs-unsafe choice exists
                t = r.threat[env.phase]
                t[0] += 1; t[1] += int(thr[dec.idx]); t[2] += sum(thr) / len(thr); t[3] += 1

    run_matches(envs, seats, on_decision=on_decision)
    wins = {nameA: 0, nameB: 0}
    for i, e in enumerate(envs):
        wins[names[i][e.winner]] += 1
        for p in (0, 1):
            nm = names[i][p]
            for h in e.mano_history:
                cnt[nm] += 1
                for k, v in h["components"][p].items():
                    pts[nm][k] += v
    pts = {nm: {k: pts[nm][k] / max(1, cnt[nm]) for k in CATS} for nm in pts}
    return rec, pts, wins


# ---------------------------------------------------------------- probes
def fit_probe(Xtr, Ttr, Utr, Btr, Xte, Ute, Bte, use_prior=True, epochs=40, l2=1e-4, seed=0):
    """Linear probe: logit = logit(prior) + W x + c, loss only on unseen slots. Returns test logits."""
    torch.manual_seed(seed)
    d = Xtr.shape[1]
    lin = torch.nn.Linear(d, 40)
    torch.nn.init.zeros_(lin.weight); torch.nn.init.zeros_(lin.bias)
    opt = torch.optim.Adam(lin.parameters(), lr=5e-3)
    mu, sd = Xtr.mean(0, keepdim=True), Xtr.std(0, keepdim=True) + 1e-6
    prior = lambda B: torch.logit(B.clamp(1e-3, 1 - 1e-3)).unsqueeze(1) if use_prior else 0.0
    n = len(Xtr)
    for _ in range(epochs):
        perm = torch.randperm(n)
        for s in range(0, n, 4096):
            ix = perm[s:s + 4096]
            logit = lin((Xtr[ix] - mu) / sd) + prior(Btr[ix])
            m = Utr[ix] if use_prior else torch.ones_like(Utr[ix])
            loss = (F.binary_cross_entropy_with_logits(logit, Ttr[ix], reduction="none") * m).sum() / m.sum()
            loss = loss + l2 * lin.weight.pow(2).sum()
            opt.zero_grad(); loss.backward(); opt.step()
    with torch.no_grad():
        return lin((Xte - mu) / sd) + prior(Bte)


def fit_probe_cv(Xtr, Ttr, Utr, Btr, gtr, Xte, Ute, Bte, use_prior=True, epochs=40):
    """Pick the L2 strength on held-out matches inside the training set, then refit on all training data."""
    cut = np.quantile(np.unique(gtr), 0.8)
    sub, val = torch.tensor(gtr <= cut), torch.tensor(gtr > cut)
    best, best_l2 = 1e9, 1e-3
    for l2 in (1e-4, 1e-3, 1e-2, 1e-1):
        lg = fit_probe(Xtr[sub], Ttr[sub], Utr[sub], Btr[sub], Xtr[val], Utr[val], Btr[val], use_prior, epochs, l2)
        m = Utr[val] if use_prior else torch.ones_like(Utr[val])
        v = ((F.binary_cross_entropy_with_logits(lg, Ttr[val], reduction="none") * m).sum() / m.sum()).item()
        if v < best:
            best, best_l2 = v, l2
    return fit_probe(Xtr, Ttr, Utr, Btr, Xte, Ute, Bte, use_prior, epochs, best_l2)


def metrics(logit, T, U, H, M, restrict_unseen=True, boot=300, seed=0):
    """BCE per unseen slot, top-h hit rate of true hand cards, and a bootstrap-over-matches CI of hit rate."""
    mask = U if restrict_unseen else torch.ones_like(U)
    bce = (F.binary_cross_entropy_with_logits(logit, T, reduction="none") * mask).sum(1) / mask.sum(1)
    sc = logit.masked_fill(mask == 0, -1e9)
    order = sc.argsort(dim=1, descending=True)
    ranks = torch.empty_like(order); ranks.scatter_(1, order, torch.arange(40).expand_as(order))
    hit = ((ranks < H.unsqueeze(1)).float() * T).sum(1) / H.clamp(min=1)
    exp = H / mask.sum(1)                                              # hit rate of a random guess
    return bce.numpy(), hit.numpy(), exp.numpy()


def boot_ci(vals, groups, boot=400, seed=0):
    rng = np.random.default_rng(seed)
    ug = np.unique(groups)
    sums = {g: (vals[groups == g].sum(), (groups == g).sum()) for g in ug}
    S = np.array([sums[g][0] for g in ug]); N = np.array([sums[g][1] for g in ug])
    out = []
    for _ in range(boot):
        ix = rng.integers(0, len(ug), len(ug))
        out.append(S[ix].sum() / N[ix].sum())
    return float(np.percentile(out, 2.5)), float(np.percentile(out, 97.5))


def probe_experiment(net, r: Rec, phase: int, train_frac=0.7):
    ph = (np.array(r.phase) == phase) & (np.array(r.opp_h) > 0)       # skip turns where the opponent holds no cards
    m = np.array(r.match)
    cut = np.quantile(np.unique(m), train_frac)
    tr, te = ph & (m <= cut), ph & (m > cut)
    S = torch.tensor(np.stack(r.state)); U = torch.tensor(np.stack(r.unseen)); T = torch.tensor(np.stack(r.target))
    H = torch.tensor(r.opp_h, dtype=torch.float32); LV = torch.tensor(np.stack(r.last))
    with torch.no_grad():
        E = torch.cat([net.embed(S[i:i + 8192]) for i in range(0, len(S), 8192)])
    B = H / U.sum(1).clamp(min=1)
    feats = {"hidden layer": E, "raw input": S, "raw input + opp. last move": torch.cat([S, LV], 1)}
    ix = lambda a, mk: a[torch.tensor(mk)]
    res = {}
    base_logit = torch.logit(ix(B, te).clamp(1e-3, 1 - 1e-3)).unsqueeze(1).expand(-1, 40)
    bce0, hit0, exp0 = metrics(base_logit, ix(T, te), ix(U, te), ix(H, te), None)
    gm = m[te]
    res["baseline (card counting)"] = {"bce": float(bce0.mean()), "hit": float(exp0.mean()), "hit_expected_random": float(exp0.mean()),
                                       "n": int(te.sum())}
    hit0 = exp0                                                        # expected hit rate of guessing among unseen cards
    for name, X in feats.items():
        lg = fit_probe_cv(ix(X, tr), ix(T, tr), ix(U, tr), ix(B, tr), m[tr], ix(X, te), ix(U, te), ix(B, te))
        bce, hit, exp = metrics(lg, ix(T, te), ix(U, te), ix(H, te), None)
        ci = boot_ci(hit - hit0, gm)
        res[name] = {"bce": float(bce.mean()), "hit": float(hit.mean()), "hit_gain_vs_counting": float((hit - hit0).mean()),
                     "hit_gain_ci95": ci, "bce_gain_pct": float(100 * (bce0.mean() - bce.mean()) / bce0.mean())}
    return res


def pure_probe_part2(net, r: Rec):
    """Does the hidden layer itself still encode which cards are unseen (= opp. hand in part 2)?  No prior given."""
    ph = (np.array(r.phase) == 1) & (np.array(r.opp_h) > 0)
    m = np.array(r.match); cut = np.quantile(np.unique(m), 0.7)
    tr, te = ph & (m <= cut), ph & (m > cut)
    S = torch.tensor(np.stack(r.state)); T = torch.tensor(np.stack(r.target)); U = torch.tensor(np.stack(r.unseen))
    H = torch.tensor(r.opp_h, dtype=torch.float32)
    with torch.no_grad():
        E = torch.cat([net.embed(S[i:i + 8192]) for i in range(0, len(S), 8192)])
    ix = lambda a, mk: a[torch.tensor(mk)]
    lg = fit_probe_cv(ix(E, tr), ix(T, tr), ix(U, tr), ix(H, tr), m[tr], ix(E, te), ix(U, te), ix(H, te), use_prior=False, epochs=60)
    _, hit, _ = metrics(lg, ix(T, te), ix(U, te), ix(H, te), None, restrict_unseen=False)
    exact = float((np.stack(r.unseen)[ph] == np.stack(r.target)[ph]).all(1).mean())
    random_hit = float((H[torch.tensor(ph)] / 40).mean())
    return {"hidden_hit": float(hit.mean()), "random_hit_among_40": random_hit, "unseen_equals_opp_hand_rate": exact}


# ---------------------------------------------------------------- revealed preferences
def fit_logit(groups, weights_per_group=None, l2=1e-2, steps=250):
    """groups: list of (X [N,n,F] tensor, y [N] tensor, w [N] tensor). Conditional logit over legal actions."""
    Fdim = groups[0][0].shape[2]
    w = torch.zeros(Fdim, requires_grad=True)
    opt = torch.optim.Adam([w], lr=0.05)
    tot = sum(g[2].sum() for g in groups)
    for _ in range(steps):
        loss = 0.0
        for X, y, wt in groups:
            lg = X @ w
            loss = loss + (F.cross_entropy(lg, y, reduction="none") * wt).sum()
        loss = loss / tot + l2 * w.pow(2).sum()
        opt.zero_grad(); loss.backward(); opt.step()
    return w.detach()


def build_groups(r: Rec, mu, sd, boot_counts=None):
    by_n = defaultdict(list)
    for i, (X, y, m) in enumerate(zip(r.pref_X, r.pref_y, r.pref_m)):
        by_n[len(X)].append(i)
    groups = []
    for n, ids in by_n.items():
        X = torch.tensor(np.stack([(r.pref_X[i] - mu) / sd for i in ids]))
        y = torch.tensor([r.pref_y[i] for i in ids])
        wt = torch.ones(len(ids)) if boot_counts is None else torch.tensor([boot_counts[r.pref_m[i]] for i in ids], dtype=torch.float32)
        groups.append((X, y, wt))
    return groups


def revealed_preferences(recs: dict, n_boot=8, seed=0):
    allX = np.concatenate([np.concatenate(r.pref_X) for r in recs.values()])
    mu, sd = allX.mean(0), allX.std(0) + 1e-6
    out = {}
    rng = np.random.default_rng(seed)
    for name, r in recs.items():
        g = build_groups(r, mu, sd)
        w = fit_logit(g)
        top1 = sum(((X @ w).argmax(1) == y).float().sum().item() for X, y, _ in g) / sum(len(y) for _, y, _ in g)
        base = sum((1.0 / X.shape[1]) * len(y) for X, y, _ in g) / sum(len(y) for _, y, _ in g)
        ms = np.unique(r.pref_m)
        ws = []
        for b in range(n_boot):
            cnt = np.bincount(rng.choice(ms, len(ms)), minlength=max(ms) + 1)
            ws.append(fit_logit(build_groups(r, mu, sd, cnt), steps=120).numpy())
        out[name] = {"w": w.numpy().tolist(), "w_sd": np.std(ws, 0).tolist(), "top1_agreement": top1,
                     "random_top1": base, "n_decisions": int(sum(len(y) for _, y, _ in g))}
    return out


# ---------------------------------------------------------------- charts
def _save(fig, p):
    fig.savefig(p, dpi=140, bbox_inches="tight", facecolor="white"); plt.close(fig)


def chart_hand(P1, P2, out):
    fig, axs = plt.subplots(1, 2, figsize=(12, 4.2), gridspec_kw={"width_ratios": [1.6, 1]})
    ax = axs[0]
    labels = ["baseline (card counting)", "hidden layer", "raw input", "raw input + opp. last move"]
    alphas = [0.0, 1.0, 0.55, 0.3]
    w = 0.2
    for ci, (pred, tgt) in enumerate((("alpha", "beta"), ("beta", "alpha"))):
        res = P1[pred]
        for k, lab in enumerate(labels):
            v = res[lab]["hit"]
            col = INK2 if k == 0 else COL[pred]
            bar = ax.bar(ci + (k - 1.5) * w, v, w * 0.9, color=col if k else "#cfcfcf", alpha=1.0 if k in (0, 1) else alphas[k],
                         label=lab if ci == 0 else None)
            ax.text(ci + (k - 1.5) * w, v + 0.002, f"{v:.3f}", ha="center", va="bottom", fontsize=7.5, rotation=0)
    ax.set_xticks([0, 1]); ax.set_xticklabels(["Alpha predicting Beta's hand", "Beta predicting Alpha's hand"])
    ax.set_ylim(0, max(P1[a][l]["hit"] for a in P1 for l in labels) * 1.18)
    ax.set_ylabel("share of opponent's cards found in top-h guesses"); ax.set_title("Part 1 (18 deck cards unseen): real uncertainty")
    ax.legend(frameon=False, fontsize=8, loc="upper left"); ax.grid(axis="x", visible=False)
    ax = axs[1]
    for ci, ag in enumerate(("alpha", "beta")):
        v = P2[ag]["hidden_hit"]
        ax.bar(ci, v, 0.5, color=COL[ag]); ax.text(ci, v + 0.01, f"{v:.3f}", ha="center", fontsize=9)
    ax.set_ylim(0, 1.12); ax.set_xticks([0, 1]); ax.set_xticklabels(["Alpha's hidden layer", "Beta's hidden layer"])
    ax.set_title("Part 2: unseen cards = opp. hand\n(plain probe, no card-counting prior)"); ax.grid(axis="x", visible=False)
    _save(fig, os.path.join(out, "deep_1_hand_prediction.png"))


def chart_prefs(R, out):
    names = [n for n in ("alpha", "beta", "heuristic") if n in R]
    order = np.argsort(-np.mean([np.abs(np.array(R[n]["w"]) / np.abs(R[n]["w"]).max()) for n in names], 0))
    fig, ax = plt.subplots(figsize=(10.5, 6))
    h = 0.26
    for k, n in enumerate(names):
        w = np.array(R[n]["w"]); sd = np.array(R[n]["w_sd"]); s = np.abs(w).max()
        y = np.arange(len(order)) + (k - 1) * h
        ax.barh(y, w[order] / s, h * 0.9, xerr=sd[order] / s, color=COL[n], error_kw={"ecolor": INK2, "lw": 0.8},
                label=f"{n.capitalize()}" + ("  (hand-written; sanity check)" if n == "heuristic" else ""))
    ax.set_yticks(range(len(order))); ax.set_yticklabels([PREF_NAMES[i] for i in order]); ax.invert_yaxis()
    ax.axvline(0, color=INK2, lw=0.8)
    ax.set_xlabel("implicit weight in the agent's move choice (relative to its own largest weight; bars ±1 bootstrap SD)")
    ax.set_title("What each agent's moves reveal it is optimising"); ax.legend(frameon=False, loc="lower right"); ax.grid(axis="y", visible=False)
    _save(fig, os.path.join(out, "deep_2_revealed_preferences.png"))


def chart_points(pts, out):
    fig, ax = plt.subplots(figsize=(9.5, 4.2))
    names = [n for n in ("alpha", "beta", "heuristic", "random") if n in pts]
    w = 0.2
    for k, n in enumerate(names):
        v = [pts[n][c] for c in CATS]
        ax.bar(np.arange(len(CATS)) + (k - 1.5) * w, v, w * 0.9, color=COL[n], label=n.capitalize())
        for x, y in zip(np.arange(len(CATS)) + (k - 1.5) * w, v):
            ax.text(x, y + 0.01, f"{y:.2f}", ha="center", fontsize=7)
    ax.set_xticks(range(len(CATS))); ax.set_xticklabels(CATS); ax.set_ylabel("points per mano")
    ax.set_title("Where each agent's points come from"); ax.legend(frameon=False); ax.grid(axis="x", visible=False)
    _save(fig, os.path.join(out, "deep_3_points_mix.png"))


def chart_threat(T, out):
    fig, axs = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True)
    for ax, ph, ttl in ((axs[0], 0, "Part 1 (opp. hand uncertain)"), (axs[1], 1, "Part 2 (opp. hand fully deducible)")):
        names = [n for n in ("alpha", "beta", "heuristic") if n in T]
        for k, n in enumerate(names):
            v = T[n][ph]["chose_threatened"]; r = T[n][ph]["random_would"]
            ax.bar(k, v, 0.55, color=COL[n]); ax.text(k, v + 0.01, f"{v:.2f}", ha="center", fontsize=9)
            ax.plot([k - 0.33, k + 0.33], [r, r], color=INK, lw=1.5, ls="--", label="random choice among options" if k == 0 else None)
        ax.set_xticks(range(len(names))); ax.set_xticklabels([n.capitalize() for n in names]); ax.set_title(ttl, fontsize=10)
    axs[0].set_ylabel("P(leaves a table the opponent can Scopa)"); axs[0].legend(frameon=False, fontsize=8)
    for ax in axs:
        ax.grid(axis="x", visible=False)
    fig.suptitle("When a safe and an unsafe move both exist (true opponent hand used to score it)", x=0.01, ha="left", fontsize=10, fontweight="bold")
    _save(fig, os.path.join(out, "deep_4_threat_avoidance.png"))


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--alpha", default="checkpoints/alpha_latest.pt")
    ap.add_argument("--beta", default="checkpoints/beta_latest.pt")
    ap.add_argument("--matches", type=int, default=500)
    ap.add_argument("--out", default="results")
    ap.add_argument("--seed", type=int, default=777)
    a = ap.parse_args()
    torch.set_num_threads(2); os.makedirs(a.out, exist_ok=True)
    na, _ = load_checkpoint(a.alpha); nb, _ = load_checkpoint(a.beta)
    pa, pb = NetPolicy(na, "alpha"), NetPolicy(nb, "beta")
    heur = HeuristicPolicy(a.seed)

    print("collecting alpha vs beta ...", flush=True)
    rec_ab, pts_ab, wins = collect("alpha", pa, "beta", pb, a.matches, a.seed)
    print("collecting alpha vs heuristic (reference + method validation) ...", flush=True)
    rec_ah, pts_ah, _ = collect("alpha", pa, "heuristic", heur, a.matches // 2, a.seed + 10 ** 6)

    from agents import RandomPolicy
    _, pts_rr, _ = collect("random", RandomPolicy(a.seed), "random_b", RandomPolicy(a.seed + 1), a.matches // 3, a.seed + 2 * 10 ** 6, store_prefs=False)
    threat = {ag: {ph: {"decisions": t[0], "chose_threatened": t[1] / max(1, t[0]), "random_would": t[2] / max(1, t[0])}
                   for ph, t in rec_ab[ag].threat.items()} for ag in ("alpha", "beta")}
    threat["heuristic"] = {ph: {"decisions": t[0], "chose_threatened": t[1] / max(1, t[0]), "random_would": t[2] / max(1, t[0])}
                           for ph, t in rec_ah["heuristic"].threat.items()}

    print("probing hand prediction ...", flush=True)
    nets = {"alpha": na, "beta": nb}
    P1 = {ag: probe_experiment(nets[ag], rec_ab[ag], 0) for ag in nets}
    P2 = {ag: pure_probe_part2(nets[ag], rec_ab[ag]) for ag in nets}

    print("fitting revealed preferences ...", flush=True)
    recs = {"alpha": rec_ab["alpha"], "beta": rec_ab["beta"], "heuristic": rec_ah["heuristic"]}
    R = revealed_preferences(recs)
    pts = {"alpha": pts_ab["alpha"], "beta": pts_ab["beta"], "heuristic": pts_ah["heuristic"], "random": pts_rr["random"]}

    json.dump({"wins": wins, "hand_part1": P1, "hand_part2_plain_probe": P2, 
               "threat_avoidance": threat, "preferences": R, "pref_names": PREF_NAMES, "points_per_mano": pts}, open(os.path.join(a.out, "deep_analysis.json"), "w"), indent=1)
    chart_hand(P1, P2, a.out); chart_prefs(R, a.out); chart_points(pts, a.out); chart_threat(threat, a.out)
    print("done")
    for ag in P1:
        print(ag, "->", {k: (round(v["hit"], 4), round(v.get("hit_gain_vs_counting", 0), 4)) for k, v in P1[ag].items()})
    print("part2:", P2)
    for n in R:
        order = np.argsort(-np.abs(R[n]["w"]))
        print(n, "top1", round(R[n]["top1_agreement"], 3), "vs random", round(R[n]["random_top1"], 3),
              [(PREF_NAMES[i], round(R[n]["w"][i], 2)) for i in order[:6]])
    print(pts)
    print(json.dumps(threat, indent=1))
    for n in R:
        print(n, {PREF_NAMES[i]: round(R[n]["w"][i], 2) for i in range(len(PREF_NAMES))})


if __name__ == "__main__":
    main()
