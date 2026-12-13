"""
analyze_strategies.py - Behavioural profiling of Agent_Alpha vs Agent_Beta.

Plays many matches: alpha-vs-beta, each agent vs the heuristic and vs random, logs every decision,
and writes to --out (default results/):
    metrics.csv / analysis.json          all numbers
    01_results.png ... 06_training.png   charts
    strategy_report.md                   written breakdown (auto-generated from the numbers)

Usage:  python analyze_strategies.py --matches 1000
"""
from __future__ import annotations

import argparse
import csv
import json
import os
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from agents import HeuristicPolicy, NetPolicy, RandomPolicy, run_matches
from models import load_checkpoint
from scopa_env import SETTEBELLO, ScopaEnv, card_id, rank_of, suit_of

# ---- palette (validated reference palette: blue / orange / neutral grays) -------------------
COL = {"alpha": "#257de0", "beta": "#f47230", "heuristic": "#8a8a8a", "random": "#c4c4c4"}
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"axes.edgecolor": GRID, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
                     "text.color": INK, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
                     "font.size": 10, "axes.titlesize": 11, "axes.titleweight": "bold", "axes.titlelocation": "left"})

COIN_CARDS = [card_id(0, r) for r in (1, 2, 3, 7)]
MATES = {c: [card_id(s, rank_of(c)) for s in (1, 2, 3)] for c in COIN_CARDS}
K = 80  # offset of scalar action features


class Acc:
    """Accumulates behavioural stats for one (agent, opponent-type) pair."""
    def __init__(self):
        self.n_dec = 0
        self.matches = self.wins = 0
        self.mano_diff = []; self.manos = 0
        self.scopas = 0; self.opp_scopas = 0
        self.comp = defaultdict(int)
        self.seq_done = 0
        self.ace_turn = []; self.ace_table_n = []; self.ace_part2 = 0
        self.ace_avail = 0; self.ace_played = 0
        self.leave_le10 = 0; self.leave_nonempty = 0
        self.mixed = 0; self.mixed_defensive = 0
        self.risk_chosen = []; self.risk_avg = []
        self.expo = defaultdict(int); self.took = defaultdict(int)       # per card exposure / capture
        self.final_have = defaultdict(int)
        self.bucket = defaultdict(lambda: defaultdict(list))            # situation -> metric -> values


def situation(my, opp):
    if max(my, opp) >= 15 and my <= opp - 4:
        return "trailing_near_21"
    if max(my, opp) >= 15 and my >= opp + 4:
        return "leading_near_21"
    return "other"


def entropy(p):
    p = np.asarray(p, dtype=np.float64)
    p = p[p > 0]
    return float(-(p * np.log(p)).sum())


def run_matchup(name_a, pol_a, name_b, pol_b, n, seed):
    envs = [ScopaEnv(seed=seed + i) for i in range(n)]
    seats = [(pol_a, pol_b) if i % 2 == 0 else (pol_b, pol_a) for i in range(n)]
    names = [(name_a, name_b) if i % 2 == 0 else (name_b, name_a) for i in range(n)]
    acc = {name_a: Acc(), name_b: Acc()}

    def on_decision(i, p, env, req, dec):
        a = acc[names[i][p]]
        feats = req.feats
        chosen = req.actions[dec.idx]
        row = feats[dec.idx]
        a.n_dec += 1
        card, cap = chosen
        # --- ace timing
        has_ace = any(rank_of(c) == 1 for c in env.hands[p])
        if has_ace:
            a.ace_avail += 1
        if rank_of(card) == 1:
            a.ace_played += 1
            a.ace_turn.append(env.played // 2 + 1)
            a.ace_table_n.append(len(env.table))
            a.ace_part2 += int(env.phase == 1)
        # --- scopa defence
        after_sum = feats[:, K + 11]; empty = feats[:, K + 12]
        if row[K + 12] == 0:
            a.leave_nonempty += 1
            a.leave_le10 += int(row[K + 11] > 0)
        nonempty = empty == 0
        if (after_sum[nonempty] > 0).any() and (after_sum[nonempty] == 0).any():
            a.mixed += 1
            a.mixed_defensive += int(row[K + 11] == 0 and row[K + 12] == 0)
        a.risk_chosen.append(float(row[K + 15])); a.risk_avg.append(float(feats[:, K + 15].mean()))
        # --- coin prioritisation: when a card could be captured, was it?
        table = set(env.table)
        capturable = set()
        for _, c in req.actions:
            capturable.update(c)
        for c in COIN_CARDS + [m for ms in MATES.values() for m in ms]:
            if c in capturable:
                a.expo[c] += 1
                a.took[c] += int(c in cap)
        # --- score-dependent behaviour
        b = a.bucket[situation(env.scores[p], env.scores[1 - p])]
        b["entropy"].append(entropy(dec.probs) if dec.probs is not None else 0.0)
        b["multi"].append(float(len(req.actions) > 1))
        b["risk"].append(float(row[K + 15]))
        b["leave_le10"].append(float(row[K + 11] > 0 and row[K + 12] == 0))
        b["place"].append(float(row[K]))
        b["ace"].append(float(has_ace and rank_of(card) == 1))
        b["cards_taken"].append(float(row[K + 8] * 8))

    run_matches(envs, seats, on_decision=on_decision)
    for i, e in enumerate(envs):
        for p in (0, 1):
            a = acc[names[i][p]]
            a.matches += 1; a.wins += int(e.winner == p)
            for h in e.mano_history:
                a.manos += 1
                a.scopas += h["scopas"][p]; a.opp_scopas += h["scopas"][1 - p]
                a.seq_done += int(h["seq"][p] >= 3)
                for k, v in h["components"][p].items():
                    a.comp[k] += v
                for c in COIN_CARDS:
                    a.final_have[c] += int(c in h["piles"][p])
                    for m in MATES[c]:
                        a.final_have[m] += int(m in h["piles"][p])
            a.mano_diff.append(sum(h["points"][p] - h["points"][1 - p] for h in e.mano_history))
    return acc


def summarize(a: Acc) -> dict:
    rate = lambda x, y: float(x / y) if y else float("nan")
    coin_cap = rate(sum(a.took[c] for c in COIN_CARDS), sum(a.expo[c] for c in COIN_CARDS))
    mate_cap = rate(sum(a.took[m] for ms in MATES.values() for m in ms),
                    sum(a.expo[m] for ms in MATES.values() for m in ms))
    coin_final = rate(sum(a.final_have[c] for c in COIN_CARDS), a.manos * 4)
    mate_final = rate(sum(a.final_have[m] for ms in MATES.values() for m in ms), a.manos * 12)
    out = {
        "matches": a.matches, "win_rate": rate(a.wins, a.matches), "manos": a.manos,
        "avg_mano_diff_per_match": float(np.mean(a.mano_diff)),
        "scopa_per_mano": rate(a.scopas, a.manos), "opp_scopa_per_mano": rate(a.opp_scopas, a.manos),
        "coin_sequence_rate": rate(a.seq_done, a.manos),
        "ace_avg_turn": float(np.mean(a.ace_turn)) if a.ace_turn else float("nan"),
        "ace_avg_table_cards": float(np.mean(a.ace_table_n)) if a.ace_table_n else float("nan"),
        "ace_part2_share": rate(a.ace_part2, a.ace_played),
        "ace_play_rate_when_held": rate(a.ace_played, a.ace_avail),
        "leave_table_le10_rate": rate(a.leave_le10, a.leave_nonempty),
        "defensive_choice_rate": rate(a.mixed_defensive, a.mixed),
        "opp_scopa_risk_chosen": float(np.mean(a.risk_chosen)), "opp_scopa_risk_avg_option": float(np.mean(a.risk_avg)),
        "coin_key_capture_rate": coin_cap, "samerank_noncoin_capture_rate": mate_cap,
        "coin_key_capture_ratio": coin_cap / mate_cap if mate_cap else float("nan"),
        "coin_key_final_possession": coin_final, "samerank_noncoin_final_possession": mate_final,
        "points_per_mano": {k: rate(v, a.manos) for k, v in a.comp.items()},
        "ace_turns": a.ace_turn,
        "per_card_capture_rate": {int(c): rate(a.took[c], a.expo[c]) for c in COIN_CARDS},
        "per_mate_capture_rate": {int(c): rate(sum(a.took[m] for m in MATES[c]), sum(a.expo[m] for m in MATES[c]))
                                  for c in COIN_CARDS},
        "situations": {},
    }
    for s, b in a.bucket.items():
        multi = np.array(b["multi"], dtype=bool)
        ent = np.array(b["entropy"])
        out["situations"][s] = {
            "n": len(b["entropy"]),
            "entropy": float(ent[multi].mean()) if multi.any() else float("nan"),   # only real choices
            "risk_scopa_exposure": float(np.mean(b["risk"])),
            "leave_le10": float(np.mean(b["leave_le10"])),
            "place_rate": float(np.mean(b["place"])), "ace_play_per_decision": float(np.mean(b["ace"])),
            "cards_taken": float(np.mean(b["cards_taken"])),
        }
    return out


# ----------------------------------------------------------------------------- charts
def _save(fig, path):
    fig.savefig(path, dpi=140, bbox_inches="tight", facecolor="white"); plt.close(fig)


def chart_results(R, out):
    fig, axs = plt.subplots(1, 2, figsize=(11, 4))
    pairs = [("alpha", "beta"), ("alpha", "heuristic"), ("beta", "heuristic"), ("alpha", "random"), ("beta", "random")]
    pairs = [p for p in pairs if f"{p[0]}_vs_{p[1]}" in R]
    ax = axs[0]
    for j, (x, y) in enumerate(pairs):
        wr = R[f"{x}_vs_{y}"][x]["win_rate"]
        ax.barh(j, wr * 100, color=COL[x], height=0.55)
        ax.text(wr * 100 + 1, j, f"{wr*100:.1f}%  ({x} vs {y})", va="center", fontsize=9)
    ax.axvline(50, color=INK2, lw=0.8, ls="--"); ax.set_yticks([]); ax.set_xlim(0, 180)
    ax.invert_yaxis(); ax.set_xlabel("win rate of the first-named agent (%)"); ax.set_title("Match win rates"); ax.grid(axis="y", visible=False)
    ax = axs[1]
    keys = ["coins", "sequence", "sevens", "cards", "settebello", "scope"]
    w = 0.38
    for j, ag in enumerate(("alpha", "beta")):
        v = [R["alpha_vs_beta"][ag]["points_per_mano"].get(k, 0) for k in keys]
        ax.bar(np.arange(len(keys)) + (j - 0.5) * w, v, w * 0.92, color=COL[ag], label=ag.capitalize())
    ax.set_xticks(range(len(keys))); ax.set_xticklabels(keys); ax.set_ylabel("points per mano")
    ax.set_title("Where the points come from (alpha vs beta)"); ax.legend(frameon=False); ax.grid(axis="x", visible=False)
    _save(fig, os.path.join(out, "01_results.png"))


def chart_ace(R, out):
    fig, axs = plt.subplots(1, 2, figsize=(11, 4))
    ax = axs[0]
    bins = np.arange(0.5, 19.5, 1)
    for ag in ("alpha", "beta"):
        t = R["alpha_vs_beta"][ag]["ace_turns"]
        h, _ = np.histogram(t, bins=bins)
        ax.plot(np.arange(1, 19), h / max(1, h.sum()), color=COL[ag], lw=2, marker="o", ms=4, label=f"{ag.capitalize()} (mean turn {np.mean(t):.1f})")
    ax.set_xlabel("own turn within the mano (1-18)"); ax.set_ylabel("share of Aces played"); ax.set_title("When do they play the Ace?"); ax.legend(frameon=False)
    ax = axs[1]
    labs = ["mean cards on\ntable at Ace play", "Ace play rate\nwhen one is held", "share of Aces\nin part 2"]
    keys = ["ace_avg_table_cards", "ace_play_rate_when_held", "ace_part2_share"]
    w = 0.38
    for j, ag in enumerate(("alpha", "beta")):
        v = [R["alpha_vs_beta"][ag][k] for k in keys]
        bars = ax.bar(np.arange(3) + (j - 0.5) * w, v, w * 0.92, color=COL[ag], label=ag.capitalize())
        for b_, x in zip(bars, v):
            ax.text(b_.get_x() + b_.get_width() / 2, x, f"{x:.2f}", ha="center", va="bottom", fontsize=8)
    ax.set_xticks(range(3)); ax.set_xticklabels(labs); ax.set_title("Hoard or dump?"); ax.legend(frameon=False); ax.grid(axis="x", visible=False)
    _save(fig, os.path.join(out, "02_ace_timing.png"))


def chart_defense(R, out):
    fig, axs = plt.subplots(1, 3, figsize=(13, 3.8))
    keys = [("leave_table_le10_rate", "share of non-empty tables left with sum ≤ 10"),
            ("defensive_choice_rate", "picks sum > 10 when both options exist"),
            ("opp_scopa_per_mano", "scopas conceded per mano")]
    for ax, (k, t) in zip(axs, keys):
        for j, ag in enumerate(("alpha", "beta")):
            v = R["alpha_vs_beta"][ag][k]
            ax.bar(j, v, 0.55, color=COL[ag]); ax.text(j, v, f"{v:.3f}", ha="center", va="bottom", fontsize=9)
        ax.set_xticks([0, 1]); ax.set_xticklabels(["Alpha", "Beta"]); ax.set_title(t, fontsize=9); ax.grid(axis="x", visible=False)
    fig.suptitle("Scopa defence (alpha vs beta)", x=0.01, ha="left", fontweight="bold", fontsize=11)
    _save(fig, os.path.join(out, "03_scopa_defense.png"))


def chart_coins(R, out):
    fig, axs = plt.subplots(1, 2, figsize=(11, 4))
    names = {1: "Asso", 2: "2", 3: "3", 7: "7"}
    ax = axs[0]; w = 0.2
    series = [("alpha", "per_card_capture_rate", True), ("alpha", "per_mate_capture_rate", False),
              ("beta", "per_card_capture_rate", True), ("beta", "per_mate_capture_rate", False)]
    for j, (ag, k, coin) in enumerate(series):
        v = [R["alpha_vs_beta"][ag][k][str(c)] if str(c) in R["alpha_vs_beta"][ag][k] else R["alpha_vs_beta"][ag][k][c] for c in COIN_CARDS]
        ax.bar(np.arange(4) + (j - 1.5) * w, v, w * 0.9, color=COL[ag], alpha=1.0 if coin else 0.4,
               label=f"{ag.capitalize()} - {'of coins' if coin else 'same rank, other suits'}")
    ax.set_xticks(range(4)); ax.set_xticklabels([names[rank_of(c)] for c in COIN_CARDS]); ax.set_xlabel("rank")
    ax.set_ylabel("P(captured | capturable this move)"); ax.set_ylim(0, 1.45); ax.set_title("Coin capture priority"); ax.legend(frameon=False, fontsize=8, ncol=2, loc="upper center"); ax.grid(axis="x", visible=False)
    ax = axs[1]
    for j, ag in enumerate(("alpha", "beta")):
        v = [R["alpha_vs_beta"][ag]["coin_key_final_possession"], R["alpha_vs_beta"][ag]["samerank_noncoin_final_possession"]]
        ax.bar(np.arange(2) + (j - 0.5) * 0.38, v, 0.35, color=COL[ag], label=ag.capitalize())
    ax.set_xticks([0, 1]); ax.set_xticklabels(["Asso/2/3/7 of coins", "same ranks, other suits"]); ax.set_ylabel("share of manos card ends in own pile")
    ax.set_ylim(0, 0.8); ax.set_title("Final possession (0.5 = even split)"); ax.legend(frameon=False, loc="upper center", ncol=2); ax.grid(axis="x", visible=False)
    _save(fig, os.path.join(out, "04_coin_priority.png"))


def chart_adapt(R, out):
    sits = ["trailing_near_21", "other", "leading_near_21"]
    labs = ["trailing\n(≥15, down 4+)", "other", "leading\n(≥15, up 4+)"]
    mets = [("entropy", "policy entropy (nats, real choices)"), ("risk_scopa_exposure", "scopa exposure left to opp."),
            ("place_rate", "share of moves that capture nothing")]
    fig, axs = plt.subplots(1, 3, figsize=(13, 3.8))
    for ax, (m, t) in zip(axs, mets):
        for ag in ("alpha", "beta"):
            S = R["alpha_vs_beta"][ag]["situations"]
            y = [S[s][m] if s in S else np.nan for s in sits]
            ax.plot(range(3), y, color=COL[ag], lw=2, marker="o", ms=6, label=ag.capitalize())
        ax.set_xticks(range(3)); ax.set_xticklabels(labs, fontsize=8); ax.set_title(t, fontsize=9)
    axs[0].legend(frameon=False)
    fig.suptitle("Score-dependent adaptation (alpha vs beta)", x=0.01, ha="left", fontweight="bold", fontsize=11)
    _save(fig, os.path.join(out, "05_score_adaptation.png"))


def chart_training(log_path, out):
    if not os.path.exists(log_path):
        return False
    rows = list(csv.DictReader(open(log_path)))
    f = lambda r, k: float(r[k]) if r.get(k) not in (None, "") else np.nan
    it = np.array([f(r, "iter") for r in rows])
    fig, axs = plt.subplots(1, 3, figsize=(13, 3.8))
    for k, ag in (("eval_alpha_vs_heur", "alpha"), ("eval_beta_vs_heur", "beta")):
        y = np.array([f(r, k) for r in rows]); ok = ~np.isnan(y)
        axs[0].plot(it[ok], y[ok], color=COL[ag], lw=2, label=f"{ag.capitalize()} vs heuristic")
    y = np.array([f(r, "eval_alpha_vs_beta") for r in rows]); ok = ~np.isnan(y)
    axs[0].plot(it[ok], y[ok], color=INK2, lw=1.5, ls="--", label="Alpha vs Beta"); axs[0].axhline(.5, color=GRID)
    axs[0].set_title("Greedy eval win rate"); axs[0].legend(frameon=False, fontsize=8); axs[0].set_xlabel("iteration")
    for k, ag in (("ace_turn_alpha", "alpha"), ("ace_turn_beta", "beta")):
        axs[1].plot(it, [f(r, k) for r in rows], color=COL[ag], lw=1.5, label=ag.capitalize())
    axs[1].set_title("Mean own-turn of Ace play"); axs[1].set_xlabel("iteration"); axs[1].legend(frameon=False)
    for k, ag in (("scopa_per_mano_alpha", "alpha"), ("scopa_per_mano_beta", "beta")):
        axs[2].plot(it, [f(r, k) for r in rows], color=COL[ag], lw=1.5, label=ag.capitalize())
    axs[2].set_title("Scopas per mano (training)"); axs[2].set_xlabel("iteration"); axs[2].legend(frameon=False)
    _save(fig, os.path.join(out, "06_training.png"))
    return True


# ----------------------------------------------------------------------------- report
def compare(a, b, fmt="{:.2f}"):
    d = a - b
    rel = abs(d) / max(1e-9, (abs(a) + abs(b)) / 2)
    return d, rel


def write_report(R, out, n):
    A, B = R["alpha_vs_beta"]["alpha"], R["alpha_vs_beta"]["beta"]
    L = [f"# Strategy report: Agent_Alpha vs Agent_Beta\n",
         f"Based on {n} simulated matches per matchup (stochastic policies, sampled actions). "
         f"Numbers below are from alpha-vs-beta play unless stated.\n",
         "## Headline results\n"]
    for key in ("alpha_vs_beta", "alpha_vs_heuristic", "beta_vs_heuristic", "alpha_vs_random", "beta_vs_random"):
        if key in R:
            x, y = key.split("_vs_")
            L.append(f"- **{x.capitalize()} vs {y}:** {x} wins {R[key][x]['win_rate']*100:.1f}% "
                     f"(avg mano-point margin per match {R[key][x]['avg_mano_diff_per_match']:+.1f})")
    L.append("\n## Style comparison (alpha / beta)\n")
    L.append("| metric | Alpha | Beta | verdict |\n|---|---|---|---|")
    rows = [("Mean own-turn of Ace play (1-18)", "ace_avg_turn", "{:.2f}"),
            ("Cards on table when Ace is played", "ace_avg_table_cards", "{:.2f}"),
            ("Ace play rate when one is held", "ace_play_rate_when_held", "{:.3f}"),
            ("Share of Aces played in part 2", "ace_part2_share", "{:.2f}"),
            ("Tables left with sum ≤ 10", "leave_table_le10_rate", "{:.3f}"),
            ("Picks sum > 10 when a choice exists", "defensive_choice_rate", "{:.3f}"),
            ("Scopas made / mano", "scopa_per_mano", "{:.3f}"),
            ("Scopas conceded / mano", "opp_scopa_per_mano", "{:.3f}"),
            ("Coin-sequence (>=3) rate / mano", "coin_sequence_rate", "{:.3f}"),
            ("Coin-key capture rate (Asso/2/3/7 ori)", "coin_key_capture_rate", "{:.3f}"),
            ("Same-rank non-coin capture rate", "samerank_noncoin_capture_rate", "{:.3f}"),
            ("Coin / non-coin capture ratio", "coin_key_capture_ratio", "{:.2f}")]
    verdict = {}
    for lab, k, f in rows:
        d, rel = compare(A[k], B[k])
        v = "converged" if rel < 0.10 else ("Alpha higher" if d > 0 else "Beta higher")
        verdict[k] = v
        L.append(f"| {lab} | {f.format(A[k])} | {f.format(B[k])} | {v} |")
    L.append("\n## Written breakdown\n")
    def line(k, txt_hi, txt_lo, txt_same):
        return {"Alpha higher": txt_hi, "Beta higher": txt_lo, "converged": txt_same}[verdict[k]]
    L.append("**Aces.** " + line("ace_avg_turn",
             f"Alpha plays its Aces later (turn {A['ace_avg_turn']:.1f} vs {B['ace_avg_turn']:.1f}), i.e. it hoards them more.",
             f"Beta plays its Aces later (turn {B['ace_avg_turn']:.1f} vs {A['ace_avg_turn']:.1f}); Alpha dumps them earlier.",
             f"Both agents play Aces at nearly the same time (turn {A['ace_avg_turn']:.1f} vs {B['ace_avg_turn']:.1f}) - this habit converged.")
             + f" Alpha sweeps tables holding {A['ace_avg_table_cards']:.1f} cards on average, Beta {B['ace_avg_table_cards']:.1f}"
             f" (a larger number means the agent waits for a fuller table).")
    L.append("**Scopa defence.** " + line("leave_table_le10_rate",
             "Alpha leaves scopa-able (sum ≤ 10) tables more often than Beta.",
             "Beta leaves scopa-able (sum ≤ 10) tables more often than Alpha.",
             "Both leave scopa-able tables at a similar rate.")
             + f" When both kinds of move exist, Alpha picks a safe >10 table {A['defensive_choice_rate']*100:.0f}% of the time"
             f" vs {B['defensive_choice_rate']*100:.0f}% for Beta; actual scopas conceded per mano: {A['opp_scopa_per_mano']:.3f} vs {B['opp_scopa_per_mano']:.3f}.")
    L.append("**Coins.** " + line("coin_key_capture_ratio",
             "Alpha prioritises the key coins (Asso/2/3/7 of ori) over same-rank cards more strongly than Beta.",
             "Beta prioritises the key coins over same-rank cards more strongly than Alpha.",
             "Both prioritise key coins to a similar degree.")
             + f" Capture ratio coin / non-coin: {A['coin_key_capture_ratio']:.2f} (Alpha) vs {B['coin_key_capture_ratio']:.2f} (Beta); "
             f"coin sequences completed in {A['coin_sequence_rate']*100:.1f}% vs {B['coin_sequence_rate']*100:.1f}% of manos.")
    L.append("**Score-dependent adaptation.**")
    for ag, X in (("Alpha", A), ("Beta", B)):
        S = X["situations"]
        if "trailing_near_21" in S and "leading_near_21" in S:
            t, l = S["trailing_near_21"], S["leading_near_21"]
            L.append(f"- {ag}: entropy trailing {t['entropy']:.2f} vs leading {l['entropy']:.2f}; scopa exposure left "
                     f"{t['risk_scopa_exposure']:.3f} vs {l['risk_scopa_exposure']:.3f}; nothing-captured rate "
                     f"{t['place_rate']:.2f} vs {l['place_rate']:.2f} (sample sizes {t['n']} / {l['n']}). "
                     + ("Takes more risk when trailing." if t["risk_scopa_exposure"] > l["risk_scopa_exposure"] * 1.05
                        else "Shows little risk adaptation to the score."))
    L.append("\n*Caveats:* the report is generated from the numbers by simple thresholds (\"converged\" = metrics within 10% of each other). "
             "Read the charts alongside it; with short training runs most differences can be noise.\n")
    open(os.path.join(out, "strategy_report.md"), "w").write("\n".join(L))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--alpha", default="checkpoints/alpha_latest.pt")
    ap.add_argument("--beta", default="checkpoints/beta_latest.pt")
    ap.add_argument("--matches", type=int, default=1000)
    ap.add_argument("--greedy", action="store_true", help="argmax policies instead of sampling")
    ap.add_argument("--out", default="results")
    ap.add_argument("--log", default="runs/train_log.csv")
    ap.add_argument("--seed", type=int, default=12345)
    args = ap.parse_args()
    torch.set_num_threads(2)
    os.makedirs(args.out, exist_ok=True)
    na, _ = load_checkpoint(args.alpha); nb, _ = load_checkpoint(args.beta)
    P = {"alpha": NetPolicy(na, "alpha", greedy=args.greedy), "beta": NetPolicy(nb, "beta", greedy=args.greedy),
         "heuristic": HeuristicPolicy(args.seed), "random": RandomPolicy(args.seed)}
    R = {}
    for x, y in [("alpha", "beta"), ("alpha", "heuristic"), ("beta", "heuristic"), ("alpha", "random"), ("beta", "random")]:
        print(f"playing {args.matches} matches: {x} vs {y} ...", flush=True)
        acc = run_matchup(x, P[x], y, P[y], args.matches, args.seed)
        R[f"{x}_vs_{y}"] = {k: summarize(v) for k, v in acc.items()}
        print(f"   {x} win rate {R[f'{x}_vs_{y}'][x]['win_rate']:.3f}")
    json.dump(R, open(os.path.join(args.out, "analysis.json"), "w"), indent=1, default=float)
    with open(os.path.join(args.out, "metrics.csv"), "w", newline="") as f:
        w = csv.writer(f); w.writerow(["matchup", "agent", "metric", "value"])
        for m, d in R.items():
            for ag, s in d.items():
                for k, v in s.items():
                    if isinstance(v, (int, float)):
                        w.writerow([m, ag, k, v])
    chart_results(R, args.out); chart_ace(R, args.out); chart_defense(R, args.out)
    chart_coins(R, args.out); chart_adapt(R, args.out); chart_training(args.log, args.out)
    write_report(R, args.out, args.matches)
    print(f"wrote charts + strategy_report.md to {args.out}/")


if __name__ == "__main__":
    main()
