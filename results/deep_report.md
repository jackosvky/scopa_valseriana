# Deep analysis: hand prediction and strategy identification (primiera rules)

Rules used: primiera = most 7s; if tied, most 6s; if tied, most Aces; if still tied nobody scores. The agents were retrained from scratch under these rules (300 iterations),
then profiled with `python deep_analysis.py --matches 500` (500 alpha-vs-beta matches, 250 alpha-vs-heuristic, ~170 random-vs-random).
Charts: `deep_1_hand_prediction.png`, `deep_2_revealed_preferences.png`, `deep_3_points_mix.png`, `deep_4_threat_avoidance.png`. Numbers: `deep_analysis.json`.
This is a short training run, so read everything as "what this particular pair of agents does", not as solved play.

How primiera gets decided in practice (400 alpha-vs-beta matches, 2,434 manos): the 7s decide 64.0%, the 6s 24.3%, the Aces 7.1%, and nobody scores in 4.5%.

## 1. Can Alpha predict Beta's hand (and vice versa)?

**Yes, mostly by card counting. Beyond counting they pick up only weak, style-based hints.**

Neither network has an opponent model; it only sees public information plus its own hand. In **part 2 of a mano the deck is empty, so the unseen cards are exactly the opponent's hand**
(true in 100% of decisions). Real uncertainty exists only in **part 1**, where the unseen set is the opponent's hand plus 18 deck cards.

Method: a linear probe reads the agent's hidden layer and guesses which unseen cards the opponent holds. It starts from the card-counting baseline
(each unseen card has probability hand-size / unseen-count), is trained on 70% of the matches and tested on the rest. Score = share of the opponent's cards found in the top-h guesses.

| Part 1 | Card counting (random among unseen) | Hidden-layer probe | Raw-input probe (control) | + opponent's last move (control) |
|---|---|---|---|---|
| Alpha predicting Beta | 19.9% | 25.1% (+5.2 pts, 95% CI 4.2 to 6.1) | 26.3% | 26.5% |
| Beta predicting Alpha | 20.1% | 24.7% (+4.7 pts, CI 3.7 to 5.8) | 25.8% | 26.3% |

* Both directions work about equally well. The gain over counting is real but small (log-loss improves about 1%).
* The hidden layer keeps about 80% of what can be decoded from the raw input, and adding the opponent's last move barely helps, so the gain is **style, not deduction**.
  Relative to chance, unseen 7s are more likely to sit in the opponent's hand (lift x1.18 for Alpha's view of Beta, x1.26 for Beta's view of Alpha; Settebello x1.10 and x1.11),
  while unseen Aces are *less* likely to still be there (x0.77 and x0.70) and so are face cards (x0.94, x0.93). 6s show no pattern (x1.02, x0.96). Both agents hold on to 7s and spend Aces and face cards earlier.
  (Lifts from a separate 400-match run.)
* Part 2: a plain linear probe (no counting prior) recovers 64% (Alpha) and 65% (Beta) of the opponent's cards from the hidden layer, against 12% for chance. The information is present but only partly linearly readable, so this is a lower bound.
* Probes show what is *decodable*, not what the agent *uses*. That is what the next test checks.

**Do they avoid leaving a table the opponent can actually clear?** (scored with the true opponent hand; only decisions where a safe and an unsafe move both exist)

| | Part 1: chose unsafe move | Random choice would | Part 2: chose unsafe move | Random choice would |
|---|---|---|---|---|
| Alpha | 18.1% | 35.6% | 2.9% | 33.0% |
| Beta | 17.9% | 35.4% | 3.6% | 33.2% |
| Heuristic | 37.6% | 36.4% | 15.1% | 34.5% |

In part 2 both agents almost never leave a table the opponent can clear, which is what agents that effectively know the opponent's hand would do. In part 1 they cut the danger roughly in half using probabilities only.
Caveat: the action features I give the network include the probability that the opponent can Scopa given the unseen cards, so card counting is handed to them, not discovered; what they learned is to act on it strongly.

## 2. Which strategy do they play?

Points per mano by category:

| | coins | maratona | primiera | cards | settebello | scopa | total |
|---|---|---|---|---|---|---|---|
| Alpha | 0.41 | 0.63 | 0.49 | 0.48 | 0.53 | 0.70 | 3.24 |
| Beta | 0.36 | 0.52 | 0.46 | 0.44 | 0.47 | 0.68 | 2.94 |
| Heuristic | 0.45 | 0.41 | **0.57** | 0.49 | 0.53 | 0.61 | 3.05 |
| Random play | 0.41 | 0.61 | 0.51 | 0.48 | 0.52 | 0.35 | 2.88 |

* **Maratona: not a target.** The agents complete one in about 13% of manos (Alpha 13.2%, Beta 13.6%) and their maratona points are at or below random play (0.63 and 0.52 versus 0.61).
  The weight on "captures the next maratona card" is slightly negative, so maratona points are a by-product of taking coins.
* **Primiera: also not maximised.** The agents win it less (0.49 and 0.46 points per mano) than random play (0.51) and clearly less than the hand-written heuristic (0.57), which explicitly chases 7s and 6s.
  They do value 7s (positive weight for capturing them, penalty for dumping one) but trade that off against safety. The 6s count only weakly and capturing Aces is slightly negative because it is bound up with *playing* an Ace, which they avoid.
  Since the 7s decide 64% of primiera, the 7s are the part that matters.
* **Scopa is where they beat the baselines:** 0.70 and 0.68 points per mano against 0.61 for the heuristic and 0.35 for random play. This comes from defence (below), not from hunting Scopas (weight on "makes a scopa" is small).

**What the move choices reveal** (conditional-logit fit on about 50k decisions per agent; it reproduces the agent's choice 57% (Alpha) / 50% (Beta) of the time against 23% for random; the hand-written heuristic's known preferences come out with the right signs, which validates the method. Overlapping features such as "settebello taken" or "leaves table sum <= 10" are not individually reliable):

1. **Scopa defence is the top priority for both.** Opponent-scopa risk has by far the largest weight for each agent.
2. **Reluctance to spend an Ace** is the second-largest penalty (they still play an Ace on about 30% of the turns they hold one, and, as above, spend them before the opponent does).
3. **Then take material:** cards taken and coins taken are the biggest positive weights, then 7s; placing a card without capturing and dumping the Settebello, a 7 or a low coin are penalised.
4. **Their styles converged this time.** Alpha leans a little more on coins (weight on coins about equal to cards) and Beta on bulk cards (cards well above coins), and Alpha wins the maratona and coins points slightly more often, but the Scopa and primiera numbers are close.
   Alpha beat Beta 282 to 218 in this run's 500 matches (54.8% in the separate 1,000-match analysis).
5. A new training run gives different details (the earlier agents, under the plain "most 7s" rule, showed a larger Alpha/Beta gap in Scopa points). Comparing several seeds would be needed to say which stylistic differences are stable.
