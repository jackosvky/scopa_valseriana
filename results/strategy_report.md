# Strategy report: Agent_Alpha vs Agent_Beta

Based on 1000 simulated matches per matchup (stochastic policies, sampled actions). Numbers below are from alpha-vs-beta play unless stated.

## Headline results

- **Alpha vs beta:** alpha wins 54.8% (avg mano-point margin per match +1.1)
- **Alpha vs heuristic:** alpha wins 67.1% (avg mano-point margin per match +4.8)
- **Beta vs heuristic:** beta wins 62.7% (avg mano-point margin per match +3.7)
- **Alpha vs random:** alpha wins 100.0% (avg mano-point margin per match +22.7)
- **Beta vs random:** beta wins 99.9% (avg mano-point margin per match +22.5)

## Style comparison (alpha / beta)

| metric | Alpha | Beta | verdict |
|---|---|---|---|
| Mean own-turn of Ace play (1-18) | 8.62 | 8.82 | converged |
| Cards on table when Ace is played | 2.01 | 2.00 | converged |
| Ace play rate when one is held | 0.306 | 0.292 | converged |
| Share of Aces played in part 2 | 0.50 | 0.50 | converged |
| Tables left with sum ≤ 10 | 0.363 | 0.356 | converged |
| Picks sum > 10 when a choice exists | 0.412 | 0.448 | converged |
| Scopas made / mano | 0.687 | 0.654 | converged |
| Scopas conceded / mano | 0.654 | 0.687 | converged |
| Maratona (>=3) rate / mano | 0.132 | 0.136 | converged |
| Coin-key capture rate (Asso/2/3/7 ori) | 0.977 | 0.956 | converged |
| Same-rank non-coin capture rate | 0.799 | 0.767 | converged |
| Coin / non-coin capture ratio | 1.22 | 1.25 | converged |

## Written breakdown

**Aces.** Both agents play Aces at nearly the same time (turn 8.6 vs 8.8) - this habit converged. Alpha sweeps tables holding 2.0 cards on average, Beta 2.0 (a larger number means the agent waits for a fuller table).
**Scopa defence.** Both leave scopa-able tables at a similar rate. When both kinds of move exist, Alpha picks a safe >10 table 41% of the time vs 45% for Beta; actual scopas conceded per mano: 0.654 vs 0.687.
**Coins.** Both prioritise key coins to a similar degree. Capture ratio coin / non-coin: 1.22 (Alpha) vs 1.25 (Beta); maratona completed in 13.2% vs 13.6% of manos.
**Score-dependent adaptation.**
- Alpha: entropy trailing 0.54 vs leading 0.59; scopa exposure left 0.011 vs 0.013; nothing-captured rate 0.53 vs 0.55 (sample sizes 9288 / 12222). Shows little risk adaptation to the score.
- Beta: entropy trailing 0.49 vs leading 0.62; scopa exposure left 0.012 vs 0.010; nothing-captured rate 0.55 vs 0.57 (sample sizes 12222 / 9288). Takes more risk when trailing.

*Caveats:* the report is generated from the numbers by simple thresholds ("converged" = metrics within 10% of each other). Read the charts alongside it; with short training runs most differences can be noise.
