# Strategy report: Agent_Alpha vs Agent_Beta

Based on 1000 simulated matches per matchup (stochastic policies, sampled actions). Numbers below are from alpha-vs-beta play unless stated.

## Headline results

- **Alpha vs beta:** alpha wins 54.1% (avg mano-point margin per match +1.0)
- **Alpha vs heuristic:** alpha wins 67.1% (avg mano-point margin per match +4.7)
- **Beta vs heuristic:** beta wins 64.0% (avg mano-point margin per match +3.7)
- **Alpha vs random:** alpha wins 100.0% (avg mano-point margin per match +23.2)
- **Beta vs random:** beta wins 100.0% (avg mano-point margin per match +22.4)

## Style comparison (alpha / beta)

| metric | Alpha | Beta | verdict |
|---|---|---|---|
| Mean own-turn of Ace play (1-18) | 9.91 | 9.17 | converged |
| Cards on table when Ace is played | 2.00 | 2.04 | converged |
| Ace play rate when one is held | 0.236 | 0.268 | Beta higher |
| Share of Aces played in part 2 | 0.50 | 0.50 | converged |
| Tables left with sum ≤ 10 | 0.355 | 0.420 | Beta higher |
| Picks sum > 10 when a choice exists | 0.480 | 0.362 | Alpha higher |
| Scopas made / mano | 0.890 | 0.608 | Alpha higher |
| Scopas conceded / mano | 0.608 | 0.890 | Beta higher |
| Coin-sequence (>=3) rate / mano | 0.126 | 0.145 | Beta higher |
| Coin-key capture rate (Asso/2/3/7 ori) | 0.984 | 0.978 | converged |
| Same-rank non-coin capture rate | 0.744 | 0.761 | converged |
| Coin / non-coin capture ratio | 1.32 | 1.28 | converged |

## Written breakdown

**Aces.** Both agents play Aces at nearly the same time (turn 9.9 vs 9.2) - this habit converged. Alpha sweeps tables holding 2.0 cards on average, Beta 2.0 (a larger number means the agent waits for a fuller table).
**Scopa defence.** Beta leaves scopa-able (sum ≤ 10) tables more often than Alpha. When both kinds of move exist, Alpha picks a safe >10 table 48% of the time vs 36% for Beta; actual scopas conceded per mano: 0.608 vs 0.890.
**Coins.** Both prioritise key coins to a similar degree. Capture ratio coin / non-coin: 1.32 (Alpha) vs 1.28 (Beta); coin sequences completed in 12.6% vs 14.5% of manos.
**Score-dependent adaptation.**
- Alpha: entropy trailing 0.44 vs leading 0.51; scopa exposure left 0.011 vs 0.012; nothing-captured rate 0.57 vs 0.57 (sample sizes 10386 / 12006). Shows little risk adaptation to the score.
- Beta: entropy trailing 0.50 vs leading 0.58; scopa exposure left 0.015 vs 0.015; nothing-captured rate 0.52 vs 0.53 (sample sizes 12006 / 10386). Shows little risk adaptation to the score.

*Caveats:* the report is generated from the numbers by simple thresholds ("converged" = metrics within 10% of each other). Read the charts alongside it; with short training runs most differences can be noise.
