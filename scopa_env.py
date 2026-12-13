"""
scopa_env.py - Scopa d'Assi (Valseriana variant) rules engine for RL.

Pure Python + numpy (no torch).  Contains:
  * ScopaEnv        - deterministic (seeded) rules engine, one "match" = mani to 21
  * encode_state / encode_actions - feature encoders shared by training, analysis, viewer
  * unit tests (run:  python scopa_env.py   or   python -m unittest scopa_env -v)

Card ids: card = suit * 10 + (rank - 1), suit in {0:ori, 1:coppe, 2:spade, 3:bastoni},
rank in 1..10 (8 = Fante, 9 = Cavallo, 10 = Re).

Actions are tuples  (card_played, captured_table_cards)  where captured_table_cards is a
sorted tuple of table card ids.  An empty tuple means "card is placed on the table", except
for the Ace on an empty table, where () means "Ace captures itself".

Interpretation notes (where the spec is silent / ambiguous):
  * Starter of next mano = the player who did NOT play the last card (card #36) of the
    previous mano.  Because plays strictly alternate, that is always the same player who
    started the previous mano, i.e. one seat leads every mano (spec-literal).  Pass
    rotate_starter=True to alternate the leader per mano instead.
  * "Primiera" point: most 7s; tie -> most 6s; tie -> most Aces; still tied -> nobody.
  * An Ace played on an empty table counts as a "capture" for last-capturer purposes.
  * If nobody captured during a whole mano, leftover table cards go to the player who
    played the last card (practically impossible; keeps 40-card conservation).
  * Match ends after a mano when max(score) >= 21 and scores differ (sudden death = keep
    playing mani while the scores are tied at >= 21).
"""
from __future__ import annotations

import random
import unittest
from typing import List, NamedTuple, Optional, Tuple

import numpy as np

# --------------------------------------------------------------------------- constants
SUITS = ("ori", "coppe", "spade", "bastoni")
FACE_NAMES = {1: "Asso", 8: "Fante", 9: "Cavallo", 10: "Re"}
NUM_CARDS = 40
ORI = 0
TARGET = 21
HAND_SIZE = 9
PLAYS_PER_PART = 18          # 9 + 9 cards per deal
MANO_PLAYS = 36
SETTEBELLO = 6               # 7 of ori  (suit 0, rank 7)

Action = Tuple[int, Tuple[int, ...]]


def card_id(suit: int, rank: int) -> int:
    return suit * 10 + rank - 1


def rank_of(c: int) -> int:
    return c % 10 + 1


def suit_of(c: int) -> int:
    return c // 10


def card_name(c: int, short: bool = False) -> str:
    r, s = rank_of(c), suit_of(c)
    if short:
        return f"{r}{SUITS[s][0].upper()}"
    return f"{r} {SUITS[s]}"


def action_str(a: Action) -> str:
    card, cap = a
    if rank_of(card) == 1:
        return f"Asso {SUITS[suit_of(card)]} sweeps {len(cap)}" if cap else f"Asso {SUITS[suit_of(card)]} (empty table)"
    if not cap:
        return f"{card_name(card, True)} -> place"
    return f"{card_name(card, True)} x " + "+".join(card_name(c, True) for c in cap)


class StepInfo(NamedTuple):
    mano_over: bool
    match_over: bool
    mano_points: Optional[Tuple[int, int]]   # points scored in the mano that just ended


# --------------------------------------------------------------------------- scoring
def maratona_length(pile) -> int:
    """Maratona (Bergamo name; "napola" elsewhere): longest run of ori ranks 1,2,3,... held in `pile` (0 if no Ace of coins)."""
    n = 0
    for r in range(1, 11):
        if card_id(ORI, r) in pile:
            n = r
        else:
            break
    return n


def primiera_point(pile, opp_pile) -> int:
    """Primiera: most 7s; if tied, most 6s; if tied, most Aces; if still tied nobody scores."""
    for r in (7, 6, 1):
        a = sum(1 for c in pile if rank_of(c) == r)
        b = sum(1 for c in opp_pile if rank_of(c) == r)
        if a != b:
            return int(a > b)
    return 0


def score_components(pile, scopas: int, opp_pile) -> dict:
    """Points of one player for one mano, split by category."""
    coins = sum(1 for c in pile if suit_of(c) == ORI)
    opp_coins = sum(1 for c in opp_pile if suit_of(c) == ORI)
    L = maratona_length(pile)
    return {
        "coins": int(coins > opp_coins),
        "maratona": L if L >= 3 else 0,
        "primiera": primiera_point(pile, opp_pile),
        "cards": int(len(pile) > len(opp_pile)),
        "settebello": int(SETTEBELLO in pile),
        "scope": scopas,
    }


# --------------------------------------------------------------------------- environment
class ScopaEnv:
    def __init__(self, seed: Optional[int] = None, target: int = TARGET, rotate_starter: bool = False):
        self.target = target
        self.rotate_starter = rotate_starter
        self.rng = random.Random(seed)
        self.reset()

    # ------------------------------------------------------------------ setup
    def _make_deck(self) -> List[int]:
        deck = list(range(NUM_CARDS))
        self.rng.shuffle(deck)
        return deck

    def reset(self, seed: Optional[int] = None, starter: Optional[int] = None):
        if seed is not None:
            self.rng = random.Random(seed)
        self.scores = [0, 0]
        self.mano_number = 0
        self.winner: Optional[int] = None
        self.done = False
        self.mano_history: List[dict] = []
        self.starter = self.rng.randint(0, 1) if starter is None else starter
        self._deal_mano(self.starter)
        return self

    def _deal_mano(self, starter: int):
        deck = self._make_deck()
        self.hands = [sorted(deck[0:9]), sorted(deck[9:18])]
        self.table = deck[18:22]                    # NO redeal even with 3-4 Aces
        self.deck = deck[22:]                       # 18 cards for the second deal
        self.piles = [set(), set()]
        self.scopas = [0, 0]
        self.played = 0
        self.phase = 0                              # 0 = part 1, 1 = part 2
        self.turn = starter
        self.mano_starter = starter
        self.last_capturer: Optional[int] = None
        self.last_player: Optional[int] = None
        self.mano_number += 1
        self.mano_ace_plays: List[List[int]] = [[], []]

    def setup(self, hands, table, turn=0, played=0, piles=None, scopas=None, scores=None,
              deck=None, last_capturer=None):
        """Test / debugging helper: force an arbitrary position."""
        self.hands = [sorted(hands[0]), sorted(hands[1])]
        self.table = list(table)
        self.piles = [set(p) for p in (piles or ([], []))]
        self.scopas = list(scopas or (0, 0))
        if scores is not None:
            self.scores = list(scores)
        self.played = played
        self.phase = 1 if played >= PLAYS_PER_PART else 0
        self.turn = turn
        self.deck = list(deck) if deck is not None else []
        self.last_capturer = last_capturer
        self.done = False
        self.winner = None
        return self

    # ------------------------------------------------------------------ legal moves
    def _sum_subsets(self, target: int) -> List[Tuple[int, ...]]:
        items = sorted(self.table, key=lambda c: (rank_of(c), c))
        res: List[Tuple[int, ...]] = []
        chosen: List[int] = []

        def dfs(i: int, remaining: int):
            if remaining == 0:
                res.append(tuple(sorted(chosen)))
                return
            for j in range(i, len(items)):
                rj = rank_of(items[j])
                if rj > remaining:
                    break
                chosen.append(items[j])
                dfs(j + 1, remaining - rj)
                chosen.pop()

        dfs(0, target)
        return res

    def legal_actions(self) -> List[Action]:
        acts: List[Action] = []
        table = self.table
        for card in self.hands[self.turn]:
            r = rank_of(card)
            if r == 1:                                           # Asso piglia tutto
                acts.append((card, tuple(sorted(table))))
                continue
            singles = [t for t in table if rank_of(t) == r]
            if singles:                                          # exact match has priority
                acts.extend((card, (t,)) for t in sorted(singles))
                continue
            subs = self._sum_subsets(r)
            if subs:
                acts.extend((card, s) for s in subs)
            else:
                acts.append((card, ()))
        return acts

    # ------------------------------------------------------------------ transitions
    def step(self, action: Action, validate: bool = False) -> StepInfo:
        assert not self.done, "match is over"
        p = self.turn
        card, cap = action
        if validate:
            assert action in self.legal_actions(), f"illegal action {action}"
        self.hands[p].remove(card)

        if rank_of(card) == 1:
            self.mano_ace_plays[p].append(self.played)
            self.piles[p].update(self.table)
            self.piles[p].add(card)
            self.table = []
            self.last_capturer = p                               # never a scopa
        elif cap:
            for c in cap:
                self.table.remove(c)
            self.piles[p].update(cap)
            self.piles[p].add(card)
            self.last_capturer = p
            if not self.table and self.played != MANO_PLAYS - 1:  # last-card exception
                self.scopas[p] += 1
        else:
            self.table.append(card)

        self.played += 1
        self.last_player = p
        self.turn = 1 - p

        if self.played == PLAYS_PER_PART and self.phase == 0:    # second deal
            self.phase = 1
            self.hands = [sorted(self.deck[0:9]), sorted(self.deck[9:18])]
            self.deck = []

        if self.played == MANO_PLAYS:
            return self._end_mano()
        return StepInfo(False, False, None)

    def score_mano(self) -> Tuple[Tuple[int, int], List[dict]]:
        comps = [score_components(self.piles[i], self.scopas[i], self.piles[1 - i]) for i in (0, 1)]
        return (sum(comps[0].values()), sum(comps[1].values())), comps

    @staticmethod
    def resolve_match(scores, target: int = TARGET) -> Optional[int]:
        if max(scores) >= target and scores[0] != scores[1]:
            return 0 if scores[0] > scores[1] else 1
        return None

    def _end_mano(self) -> StepInfo:
        owner = self.last_capturer if self.last_capturer is not None else self.last_player
        self.piles[owner].update(self.table)                     # cleanup: never a scopa
        self.table = []
        pts, comps = self.score_mano()
        self.scores[0] += pts[0]
        self.scores[1] += pts[1]
        self.mano_history.append({
            "mano": self.mano_number, "points": pts, "components": comps,
            "scopas": tuple(self.scopas),
            "seq": tuple(maratona_length(self.piles[i]) for i in (0, 1)),
            "ace_plays": [list(x) for x in self.mano_ace_plays],
            "scores_after": tuple(self.scores),
            "piles": [sorted(self.piles[0]), sorted(self.piles[1])],
        })
        w = self.resolve_match(self.scores, self.target)
        if w is not None:
            self.winner, self.done = w, True
            return StepInfo(True, True, pts)
        nxt = (1 - self.last_player)                              # player who did not play last
        if self.rotate_starter:
            nxt = 1 - self.mano_starter
        self.starter = nxt
        self._deal_mano(nxt)
        return StepInfo(True, False, pts)

    # ------------------------------------------------------------------ convenience
    def unseen_cards(self, p: int) -> List[int]:
        known = set(self.hands[p]) | set(self.table) | self.piles[0] | self.piles[1]
        return [c for c in range(NUM_CARDS) if c not in known]

    def table_sum(self) -> int:
        return sum(rank_of(c) for c in self.table)

    def plays_last_card(self, p: int) -> bool:
        """True if player p plays card #36 of the current mano (strict alternation)."""
        return p == (self.mano_starter + 1) % 2


# --------------------------------------------------------------------------- encoders
SCALARS = 32
STATE_DIM = 40 * 5 + SCALARS
ACTION_DIM = 40 * 2 + 18


def _multi_hot(cards, out: np.ndarray):
    for c in cards:
        out[c] = 1.0


def encode_state(env: ScopaEnv, p: int) -> np.ndarray:
    """State from player p's point of view (all piles/scores are public)."""
    o = 1 - p
    v = np.zeros(STATE_DIM, dtype=np.float32)
    _multi_hot(env.hands[p], v[0:40])
    _multi_hot(env.table, v[40:80])
    _multi_hot(env.piles[p], v[80:120])
    _multi_hot(env.piles[o], v[120:160])
    unseen = env.unseen_cards(p)
    _multi_hot(unseen, v[160:200])
    t = env.target
    ms, os_ = env.scores[p], env.scores[o]
    tsum = env.table_sum()
    my_coins = sum(1 for c in env.piles[p] if suit_of(c) == ORI)
    op_coins = sum(1 for c in env.piles[o] if suit_of(c) == ORI)
    cnt = lambda pile, r: sum(1 for c in pile if rank_of(c) == r)
    my_7, op_7 = cnt(env.piles[p], 7), cnt(env.piles[o], 7)
    my_6, op_6 = cnt(env.piles[p], 6), cnt(env.piles[o], 6)
    my_a, op_a = cnt(env.piles[p], 1), cnt(env.piles[o], 1)
    opp_hand = len(env.hands[o])
    s = [
        ms / t, os_ / t, (ms - os_) / t, max(0, t - ms) / t, max(0, t - os_) / t,
        1.0 if env.phase == 0 else 0.0, 1.0 if env.phase == 1 else 0.0,
        (MANO_PLAYS - env.played) / MANO_PLAYS, len(env.hands[p]) / 9.0, opp_hand / 9.0,
        env.scopas[p] / 3.0, env.scopas[o] / 3.0,
        len(env.table) / 10.0, min(tsum, 40) / 40.0, 1.0 if 0 < tsum <= 10 else 0.0,
        my_coins / 10.0, op_coins / 10.0, my_7 / 4.0, op_7 / 4.0,
        len(env.piles[p]) / 40.0, len(env.piles[o]) / 40.0,
        maratona_length(env.piles[p]) / 5.0, maratona_length(env.piles[o]) / 5.0,
        my_6 / 4.0, op_6 / 4.0, my_a / 4.0, op_a / 4.0,
        1.0 if env.plays_last_card(p) else 0.0, min(env.mano_number, 10) / 10.0,
        len(unseen) / 40.0, 1.0 if os_ > ms else 0.0, 1.0 if max(ms, os_) >= t - 6 else 0.0,
    ]
    v[200:] = s
    return v


def encode_actions(env: ScopaEnv, p: int, actions: List[Action]) -> np.ndarray:
    """Feature matrix [len(actions), ACTION_DIM] for the candidate actions of player p."""
    n = len(actions)
    f = np.zeros((n, ACTION_DIM), dtype=np.float32)
    unseen = env.unseen_cards(p)
    unseen_rank = np.zeros(11, dtype=np.float32)
    for c in unseen:
        unseen_rank[rank_of(c)] += 1
    n_unseen = max(1, len(unseen))
    is_last = env.played == MANO_PLAYS - 1
    table = env.table
    for i, (card, cap) in enumerate(actions):
        row = f[i]
        row[card] = 1.0
        for c in cap:
            row[40 + c] = 1.0
        r = rank_of(card)
        ace = r == 1
        place = (not cap) and not ace
        sweep = ace and len(cap) > 0
        captured_all = list(cap) + ([card] if (cap or ace) else [])
        after = [c for c in table if c not in cap] if not ace else []
        if place:
            after = after + [card]
        a_sum = sum(rank_of(c) for c in after)
        scopa = (not ace) and bool(cap) and not after and not is_last
        risk = 0.0
        if after and not is_last:
            tr = rank_of(after[0]) if len(after) == 1 else a_sum
            if 2 <= tr <= 10:
                risk = unseen_rank[tr] / n_unseen
        k = 80
        row[k + 0] = float(place)
        row[k + 1] = float(sweep)
        row[k + 2] = float(scopa)
        row[k + 3] = len(cap) / 6.0
        row[k + 4] = sum(rank_of(c) for c in cap) / 10.0
        row[k + 5] = sum(1 for c in captured_all if suit_of(c) == ORI) / 5.0
        row[k + 6] = sum(1 for c in captured_all if rank_of(c) == 7) / 4.0
        row[k + 7] = float(SETTEBELLO in captured_all)
        row[k + 8] = len(captured_all) / 8.0
        row[k + 9] = len(after) / 10.0
        row[k + 10] = min(a_sum, 40) / 40.0
        row[k + 11] = float(0 < a_sum <= 10)
        row[k + 12] = float(not after)
        row[k + 13] = float(suit_of(card) == ORI)
        row[k + 14] = float(ace)
        row[k + 15] = risk
        row[k + 16] = sum(1 for c in captured_all if rank_of(c) == 6) / 4.0
        row[k + 17] = sum(1 for c in captured_all if rank_of(c) == 1) / 4.0
    return f


# --------------------------------------------------------------------------- tests
class _StackedEnv(ScopaEnv):
    """Env whose first deal is fixed: deck order given by `order` (hand0, hand1, table, rest)."""
    fixed_order: Optional[List[int]] = None

    def _make_deck(self):
        if self.fixed_order is not None and self.mano_number == 0:
            return list(self.fixed_order)
        return super()._make_deck()


class _ScriptedScoreEnv(ScopaEnv):
    """Env that returns scripted mano scores, to test the sudden-death logic."""
    script: List[Tuple[int, int]] = []

    def score_mano(self):
        pts = self.script.pop(0)
        return pts, [{}, {}]


def C(rank: int, suit: str) -> int:
    return card_id(SUITS.index(suit), rank)


class TestScopa(unittest.TestCase):
    def env(self, **kw):
        return ScopaEnv(seed=1).setup(**kw)

    # --- Ace behaviour --------------------------------------------------------------
    def test_ace_sweeps_table_no_scopa(self):
        e = self.env(hands=([C(1, "spade"), C(4, "ori")], [C(5, "ori")]),
                     table=[C(3, "coppe"), C(9, "ori"), C(2, "spade")], turn=0, played=10)
        acts = e.legal_actions()
        ace = [a for a in acts if rank_of(a[0]) == 1]
        self.assertEqual(len(ace), 1)
        self.assertEqual(len(ace[0][1]), 3)
        e.step(ace[0])
        self.assertEqual(e.table, [])
        self.assertEqual(len(e.piles[0]), 4)
        self.assertEqual(e.scopas[0], 0)            # sweep is never a scopa
        self.assertEqual(e.last_capturer, 0)

    def test_ace_on_empty_table_captures_itself(self):
        e = self.env(hands=([C(1, "ori"), C(4, "ori")], [C(5, "ori")]), table=[], turn=0, played=10)
        ace = [a for a in e.legal_actions() if rank_of(a[0]) == 1][0]
        e.step(ace)
        self.assertEqual(e.table, [])
        self.assertIn(C(1, "ori"), e.piles[0])
        self.assertEqual(e.scopas[0], 0)

    def test_three_or_four_aces_on_initial_table_no_redeal(self):
        aces = [C(1, s) for s in SUITS]
        rest = [c for c in range(40) if c not in aces]
        order = rest[:18] + aces + rest[18:]
        e = _StackedEnv(seed=0)
        _StackedEnv.fixed_order = order
        try:
            e.reset(seed=0, starter=0)
        finally:
            _StackedEnv.fixed_order = None
        self.assertEqual(sorted(e.table), sorted(aces))              # still there, no redeal
        self.assertEqual(len(e.deck), 18)
        # a 2 can capture two aces by summation: C(4,2) = 6 distinct actions
        e.hands[0] = sorted([C(2, "ori"), C(7, "ori")])
        twos = [a for a in e.legal_actions() if a[0] == C(2, "ori")]
        self.assertEqual(len(twos), 6)
        self.assertTrue(all(len(a[1]) == 2 for a in twos))
        # playing a 3 would take 1+1+1 (4 choose 3 = 4 subsets); and 4 -> the single 4 aces subset
        e.hands[0] = [C(3, "ori"), C(4, "coppe")]
        self.assertEqual(len([a for a in e.legal_actions() if a[0] == C(3, "ori")]), 4)
        self.assertEqual(len([a for a in e.legal_actions() if a[0] == C(4, "coppe")]), 1)
        # clearing 4 aces with a 4 is a legit scopa
        e.step([a for a in e.legal_actions() if a[0] == C(4, "coppe")][0])
        self.assertEqual(e.scopas[0], 1)

    # --- capture rules ----------------------------------------------------------------
    def test_exact_match_has_priority_over_sum(self):
        e = self.env(hands=([C(5, "ori")], [C(9, "ori")]),
                     table=[C(5, "coppe"), C(2, "ori"), C(3, "spade"), C(5, "bastoni")], turn=0, played=2)
        acts = e.legal_actions()
        self.assertEqual(sorted(acts), sorted([(C(5, "ori"), (C(5, "coppe"),)),
                                               (C(5, "ori"), (C(5, "bastoni"),))]))

    def test_sum_capture_each_subset_is_an_action(self):
        e = self.env(hands=([C(8, "ori")], [C(9, "ori")]),
                     table=[C(5, "coppe"), C(3, "ori"), C(4, "spade"), C(1, "coppe"), C(7, "spade")],
                     turn=0, played=2)
        caps = sorted(a[1] for a in e.legal_actions())
        expect = sorted(tuple(sorted(s)) for s in [
            (C(5, "coppe"), C(3, "ori")), (C(4, "spade"), C(3, "ori"), C(1, "coppe")),
            (C(7, "spade"), C(1, "coppe"))])
        self.assertEqual(caps, expect)

    def test_no_match_places_card(self):
        e = self.env(hands=([C(10, "ori")], [C(9, "ori")]), table=[C(2, "coppe"), C(3, "ori")], turn=0, played=2)
        self.assertEqual(e.legal_actions(), [(C(10, "ori"), ())])
        e.step(e.legal_actions()[0])
        self.assertIn(C(10, "ori"), e.table)

    def test_scopa_awarded_on_non_ace_clear(self):
        e = self.env(hands=([C(7, "ori"), C(2, "ori")], [C(9, "ori")]),
                     table=[C(3, "coppe"), C(4, "ori")], turn=0, played=4)
        e.step((C(7, "ori"), tuple(sorted((C(3, "coppe"), C(4, "ori"))))))
        self.assertEqual(e.scopas[0], 1)

    def test_last_card_clear_is_not_a_scopa_and_cleanup_goes_to_last_capturer(self):
        e = self.env(hands=([], [C(6, "coppe")]), table=[C(6, "ori")], turn=1, played=35, last_capturer=0,
                     deck=[])
        info = e.step((C(6, "coppe"), (C(6, "ori"),)))
        self.assertTrue(info.mano_over)
        h = e.mano_history[-1]
        self.assertEqual(h["scopas"], (0, 0))

    def test_cleanup_awards_leftover_to_last_capturer(self):
        e = self.env(hands=([], [C(10, "spade")]), table=[C(2, "ori"), C(3, "ori")], turn=1, played=35,
                     last_capturer=0, piles=([C(7, "coppe")], []))
        e.step((C(10, "spade"), ()))                                  # placed, no capture
        h = e.mano_history[-1]
        self.assertEqual(h["scopas"], (0, 0))
        self.assertIn(C(10, "spade"), h["piles"][0])                  # player 0 got the leftovers
        self.assertIn(C(2, "ori"), h["piles"][0])
        self.assertEqual(h["piles"][1], [])

    # --- scoring ------------------------------------------------------------------------
    def test_maratona_scoring(self):
        ori = lambda *rs: {C(r, "ori") for r in rs}
        self.assertEqual(maratona_length(ori(1, 2, 3)), 3)
        self.assertEqual(maratona_length(ori(1, 2, 3, 4, 5)), 5)
        self.assertEqual(maratona_length(ori(2, 3, 4, 5)), 0)
        self.assertEqual(maratona_length(ori(1, 2, 4, 5, 6)), 2)
        self.assertEqual(score_components(ori(1, 2, 3), 0, set())["maratona"], 3)
        self.assertEqual(score_components(ori(1, 2, 3, 4, 5), 0, set())["maratona"], 5)
        self.assertEqual(score_components(ori(2, 3, 4, 5), 0, set())["maratona"], 0)
        self.assertEqual(score_components(ori(1, 2), 0, set())["maratona"], 0)   # L < 3
        self.assertEqual(score_components(ori(*range(1, 11)), 0, set())["maratona"], 10)

    def test_strict_majority_categories_and_ties(self):
        a = {C(r, "ori") for r in range(1, 6)} | {C(1, "coppe"), C(7, "coppe")}   # 5 coins, 2 sevens (7 ori no)
        b = {C(r, "ori") for r in range(6, 11)} | {C(7, "spade"), C(7, "bastoni")}  # 5 coins
        ca, cb = score_components(a, 0, b), score_components(b, 0, a)
        self.assertEqual((ca["coins"], cb["coins"]), (0, 0))                       # 5 v 5 tie
        self.assertEqual((ca["primiera"], cb["primiera"]), (0, 1))                  # b has three 7s vs a's one
        full20 = set(range(0, 20))
        other20 = set(range(20, 40))
        self.assertEqual(score_components(full20, 0, other20)["cards"], 0)         # 20 v 20 tie
        self.assertEqual(score_components(full20 | {39}, 0, other20 - {39})["cards"], 1)

    def test_primiera_cascade(self):
        P = lambda *cs: {C(r, s) for r, s in cs}
        # 7s decide
        self.assertEqual(primiera_point(P((7, "ori"), (7, "coppe")), P((7, "spade"))), 1)
        self.assertEqual(primiera_point(P((7, "spade")), P((7, "ori"), (7, "coppe"))), 0)
        # 7s tied (1-1) -> 6s decide
        a, b = P((7, "ori"), (6, "ori"), (6, "coppe")), P((7, "spade"), (6, "spade"))
        self.assertEqual((primiera_point(a, b), primiera_point(b, a)), (1, 0))
        # 7s tied, 6s tied -> Aces decide (the 6s/7s of a 2-2-2 situation)
        a = P((7, "ori"), (6, "ori"), (1, "ori"), (1, "coppe"))
        b = P((7, "spade"), (6, "spade"), (1, "spade"))
        self.assertEqual((primiera_point(a, b), primiera_point(b, a)), (1, 0))
        # everything tied -> nobody scores (also 0-0 on all three)
        a = P((7, "ori"), (6, "ori"), (1, "ori"))
        b = P((7, "spade"), (6, "spade"), (1, "spade"))
        self.assertEqual((primiera_point(a, b), primiera_point(b, a)), (0, 0))
        self.assertEqual((primiera_point(set(), set()), primiera_point(set(), set())), (0, 0))
        # a 7 beats any number of 6s / Aces
        a = P((7, "ori"))
        b = P((6, "ori"), (6, "coppe"), (6, "spade"), (6, "bastoni"), (1, "ori"), (1, "coppe"))
        self.assertEqual((primiera_point(a, b), primiera_point(b, a)), (1, 0))
        # wired into the mano score
        self.assertEqual(score_components(P((7, "spade")), 0, set())["primiera"], 1)

    def test_settebello_and_scope_points(self):
        pile = {SETTEBELLO}
        c = score_components(pile, 2, set())
        self.assertEqual(c["settebello"], 1)
        self.assertEqual(c["scope"], 2)

    # --- match flow -----------------------------------------------------------------------
    def test_second_deal_and_card_conservation(self):
        e = ScopaEnv(seed=3).reset(starter=0)
        total = lambda: (sum(map(len, e.hands)) + len(e.table) + len(e.deck) + sum(map(len, e.piles)))
        self.assertEqual(total(), 40)
        self.assertEqual((len(e.hands[0]), len(e.hands[1]), len(e.table), len(e.deck)), (9, 9, 4, 18))
        for i in range(18):
            e.step(e.legal_actions()[0])
            self.assertEqual(total(), 40)
        self.assertEqual((len(e.hands[0]), len(e.hands[1]), len(e.deck)), (9, 9, 0))
        self.assertEqual(e.phase, 1)

    def test_next_mano_starter_is_player_who_did_not_play_last(self):
        e = ScopaEnv(seed=5, target=10 ** 6).reset(starter=1)
        for _ in range(36):
            last = e.turn
            info = e.step(e.legal_actions()[0])
        self.assertTrue(info.mano_over)
        self.assertEqual(e.turn, 1 - last)
        self.assertEqual(e.turn, 1)                                   # same leader (spec-literal)

    def test_sudden_death_tiebreak(self):
        self.assertIsNone(ScopaEnv.resolve_match((21, 21)))
        self.assertIsNone(ScopaEnv.resolve_match((22, 22)))
        self.assertIsNone(ScopaEnv.resolve_match((20, 15)))
        self.assertEqual(ScopaEnv.resolve_match((22, 21)), 0)
        self.assertEqual(ScopaEnv.resolve_match((21, 25)), 1)
        # full flow with scripted mano scores: 20-20 -> +1/+1 => 21-21 (continue) -> +1/+0 => 22-21 wins
        e = _ScriptedScoreEnv(seed=2)
        _ScriptedScoreEnv.script = [(1, 1), (0, 0), (1, 0)]
        e.reset(starter=0)
        e.scores = [20, 20]
        def play_mano():
            for _ in range(36):
                info = e.step(e.legal_actions()[0])
            return info
        info = play_mano()
        self.assertEqual(e.scores, [21, 21])
        self.assertFalse(info.match_over)                                # tied at >= 21 => keep playing
        info = play_mano()
        self.assertFalse(info.match_over)                                # still tied (0-0)
        info = play_mano()
        self.assertTrue(info.match_over)
        self.assertEqual(e.winner, 0)
        self.assertEqual(e.scores, [22, 21])

    def test_random_playouts_invariants(self):
        for seed in range(150):
            e = ScopaEnv(seed=seed).reset()
            rng = random.Random(seed)
            steps = 0
            while not e.done:
                acts = e.legal_actions()
                self.assertTrue(acts)
                info = e.step(rng.choice(acts), validate=True)
                steps += 1
                if info.mano_over:
                    h = e.mano_history[-1]
                    self.assertEqual(len(h["piles"][0]) + len(h["piles"][1]), 40)
                self.assertLess(steps, 5000)
            self.assertIn(e.winner, (0, 1))
            self.assertNotEqual(e.scores[0], e.scores[1])
            self.assertGreaterEqual(max(e.scores), 21)

    def test_encoders_shapes(self):
        e = ScopaEnv(seed=7).reset()
        acts = e.legal_actions()
        self.assertEqual(encode_state(e, e.turn).shape, (STATE_DIM,))
        self.assertEqual(encode_actions(e, e.turn, acts).shape, (len(acts), ACTION_DIM))


if __name__ == "__main__":
    unittest.main(verbosity=2)
