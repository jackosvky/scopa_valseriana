# Multi-agent RL for Scopa d'Assi (Valseriana variant)

Two separate neural networks, **Agent_Alpha** and **Agent_Beta**, learn the Valseriana variant of Scopa d'Assi by
playing each other (co-evolution PPO with action masking and a pool of past checkpoints), plus strategy-analysis
tooling and a Pygame viewer.

## Setup

```bash
pip install -r requirements.txt
```

## Commands

```bash
python scopa_env.py                       # run the rules-engine unit tests
python train.py --iters 300 --games 64    # co-evolution training  (~3 s/iteration on 2 CPU cores)
python analyze_strategies.py --matches 1000   # behavioural profiling -> results/
python deep_analysis.py --matches 500     # hand-prediction probes + revealed-preference strategy fit -> results/deep_*
python render_game.py                     # watch a match (Alpha bottom, Beta top)
tensorboard --logdir runs                 # optional live curves (CSV is always written to runs/train_log.csv)
```

Useful flags: `train.py --resume`, `--p-pool`, `--p-heur`, `--shaping-start/--shaping-end`, `--threads`;
`analyze_strategies.py --greedy`; `render_game.py --greedy --speed 3`.
Headless viewer smoke test: `python render_game.py --demo-moves 60 --screenshot shot.png`.

## Files

| File | Purpose |
|---|---|
| `scopa_env.py` | Rules engine (`ScopaEnv`), feature encoders, unit tests |
| `models.py` | `AlphaNet` (MLP trunk, concat-MLP action scorer) and `BetaNet` (residual LayerNorm trunk, dot-product action scorer + prior) |
| `agents.py` | Network / heuristic / random policies and the batched lock-step match runner |
| `train.py` | PPO co-evolution loop, opponent pool, evaluation, logging, checkpoints |
| `analyze_strategies.py` | Behavioural metrics, charts, written report |
| `deep_analysis.py` | Can each agent predict the other's hand? What does each agent optimise (maratona, scopa, primiera ...)? |
| `render_game.py` | Pygame viewer with live decision inspector |
| `assets/carte_bergamasche/` | Optional card images (`README.md` there lists filenames and sizes) |

## Rules as implemented

All rules from the specification, including: 9+9 hands and 4 table cards with **no redeal** for 3-4 Aces; second deal of
9+9 after 18 plays; exact single match is mandatory when available (you choose the suit), otherwise every subset that sums
to the card's rank is a separate legal action, otherwise the card is placed; the Ace sweeps the table, captures
itself on an empty table and never makes a Scopa; clearing the table with the 36th card is no Scopa; leftover cards go to
the last capturer; scoring = coins, Maratona run (length L >= 3 scores L), **primiera** (most 7s; if tied most 6s; if tied most Aces; if still tied nobody), cards, Settebello, Scope (ties score 0);
match to 21 with sudden death while tied at >= 21.

**Interpretation choices you should know about**

1. *Starter rule.* The spec says the player who did **not** play last starts the next mano. With strict alternation
   that is always the same player who started the previous mano, so one seat leads every mano of a match (the seat is random per match).
   This is implemented literally. `ScopaEnv(rotate_starter=True)` alternates the leader instead.
2. An Ace played on an empty table counts as a capture for the "last capturer" cleanup rule.
3. If nobody captured in a whole mano, leftover table cards go to the player who played the last card (practically impossible).
4. Sudden death: after every mano, if `max(score) >= 21` and scores differ, the higher score wins; otherwise play on.

## RL design

* **Algorithm:** PPO (clipped surrogate, GAE, entropy bonus) with **invalid-action masking**. Each decision has a
  variable number of legal actions; every action is encoded as a feature row (card played, captured cards, tactical
  features such as "table sum left <= 10", probability the opponent can Scopa given unseen cards, coins/7s/6s/Aces/Settebello taken).
  The network scores each legal row and padded/illegal entries get a logit of `-inf`.
* **State:** own hand, table, both capture piles (public), unseen-card mask and count, scores relative to 21, deal phase,
  plays left, Scopa counts, coin/seven/card tallies, Maratona run progress, whether I play the last card of the mano, etc.
* **Rewards:** terminal +1/-1 at the end of the match plus `w * (my mano points - opp mano points)` at the end of every mano,
  `w` annealed linearly (0.08 -> 0.01).
* **Co-evolution:** Alpha and Beta have independent weights and optimisers. Each iteration mixes
  Alpha-vs-Beta (both learn), learner-vs-frozen-past-checkpoint of the other agent (`--p-pool`), and learner-vs-heuristic
  (`--p-heur`, keeps fundamentals from being forgotten). Snapshots are added to the pool every `--pool-every` iterations.
* **Logged** (`runs/train_log.csv`, TensorBoard): win rates vs beta / pool / heuristic, mano point differential, Scopas per mano,
  mean own-turn of Ace play, maratona completion rate, PPO losses/entropy/KL, and greedy evaluation every `--eval-every` iterations.

## Strategy analysis

`analyze_strategies.py` plays alpha-vs-beta, each vs the heuristic and each vs random, logging every decision, and writes to `results/`:
`01_results.png` (win rates, point sources), `02_ace_timing.png`, `03_scopa_defense.png`, `04_coin_priority.png`,
`05_score_adaptation.png`, `06_training.png`, `metrics.csv`, `analysis.json`, and `strategy_report.md` (a written breakdown generated from the numbers).
`deep_analysis.py` adds `deep_1..4_*.png`, `deep_analysis.json` and the hand-written `results/deep_report.md`.

Note on naming: the coin run 1-2-3... is called **maratona** (Bergamo name; "napola" elsewhere) throughout. Primiera = most 7s, then 6s, then Aces (see above).

## Viewer

Space pause/resume, Right Arrow single step, Up/Down speed, R new match, H show/hide Beta's hand. The inspector shows the acting
agent's probabilities over its legal moves *before* the move and its state value V(s). Because PPO learns a policy and a value
function (not per-action Q-values), the inspector displays policy probabilities rather than Q-values.
Without checkpoints the viewer still starts (with untrained weights and a warning); without card images it draws procedural cards.
