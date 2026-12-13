"""
agents.py - Policies (network / heuristic / random) and a lock-step batched match runner.

`run_matches` plays many matches in parallel.  On every tick it collects the pending
decision of every unfinished match, groups requests by policy and evaluates each network
once per tick on the whole batch.  Hooks:

    on_decision(i, p, env, req, decision)   called BEFORE the move is applied
    on_step(i, p, env, info)                called AFTER the move is applied
"""
from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Sequence

import numpy as np
import torch

from models import masked_log_probs, pad_batch
from scopa_env import (ScopaEnv, SETTEBELLO, Action, encode_actions, encode_state)


@dataclass
class Request:
    env_idx: int
    player: int
    actions: List[Action]
    state: np.ndarray
    feats: np.ndarray


@dataclass
class Decision:
    idx: int
    logp: float = 0.0
    value: float = 0.0
    probs: Optional[np.ndarray] = None       # policy probabilities over req.actions (if available)


# --------------------------------------------------------------------------- policies
class Policy:
    name = "policy"
    learn = False

    def decide(self, reqs: Sequence[Request]) -> List[Decision]:
        raise NotImplementedError


class NetPolicy(Policy):
    """Wraps a torch network. greedy=False samples from the masked softmax."""

    def __init__(self, net, name="net", greedy=False, learn=False, device="cpu", temperature=1.0):
        self.net, self.name, self.greedy, self.learn = net, name, greedy, learn
        self.device, self.temperature = device, temperature

    @torch.no_grad()
    def decide(self, reqs):
        states, act, mask = pad_batch([r.state for r in reqs], [r.feats for r in reqs], self.device)
        logits, value = self.net(states, act, mask)
        logp = masked_log_probs(logits / self.temperature if self.temperature != 1.0 else logits)
        probs = logp.exp()
        if self.greedy:
            idx = probs.argmax(-1)
        else:
            idx = torch.multinomial(probs, 1).squeeze(-1)
        chosen_logp = logp.gather(1, idx.unsqueeze(1)).squeeze(1)
        probs_np, idx_np = probs.cpu().numpy(), idx.cpu().numpy()
        lp, val = chosen_logp.cpu().numpy(), value.cpu().numpy()
        return [Decision(int(idx_np[i]), float(lp[i]), float(val[i]), probs_np[i, :len(r.actions)])
                for i, r in enumerate(reqs)]


class RandomPolicy(Policy):
    name = "random"

    def __init__(self, seed=None):
        self.rng = random.Random(seed)

    def decide(self, reqs):
        out = []
        for r in reqs:
            n = len(r.actions)
            out.append(Decision(self.rng.randrange(n), -float(np.log(n)), 0.0, np.full(n, 1.0 / n, np.float32)))
        return out


class HeuristicPolicy(Policy):
    """Hand-written baseline: greedy on card values, avoids leaving scopa-able tables."""
    name = "heuristic"

    def __init__(self, seed=None):
        self.rng = random.Random(seed)

    @staticmethod
    def score(row: np.ndarray) -> float:
        k = 80
        place, sweep, scopa = row[k], row[k + 1], row[k + 2]
        coins, sevens, sette = row[k + 5] * 5, row[k + 6] * 4, row[k + 7]
        sixes, aces = row[k + 16] * 4, row[k + 17] * 4
        taken = row[k + 8] * 8
        risk, is_coin, is_ace = row[k + 15], row[k + 13], row[k + 14]
        s = 1.0 * scopa + 0.35 * coins + 0.5 * sevens + 2.0 * sette + 0.12 * taken + 0.2 * sixes + 0.1 * aces
        s -= 1.2 * risk * (1.0 if not scopa else 0.0)
        if place:
            s -= 0.3 * is_coin + 0.25 * (row[6] + row[16] + row[26] + row[36]) \
                 + 2.5 * row[SETTEBELLO]                             # don't give away sevens / the settebello
            s -= 0.02 * (row[0:40] @ np.arange(40) % 10)           # prefer shedding low-value cards
        if is_ace:
            s -= 0.6                                                  # keep Aces for later
        return float(s)

    def decide(self, reqs):
        out = []
        for r in reqs:
            sc = np.array([self.score(r.feats[i]) for i in range(len(r.actions))]) + \
                 np.array([self.rng.random() * 1e-3 for _ in r.actions])
            e = np.exp(sc - sc.max())
            out.append(Decision(int(sc.argmax()), 0.0, 0.0, (e / e.sum()).astype(np.float32)))
        return out


# --------------------------------------------------------------------------- runner
def make_request(env: ScopaEnv, i: int) -> Request:
    p = env.turn
    acts = env.legal_actions()
    return Request(i, p, acts, encode_state(env, p), encode_actions(env, p, acts))


def run_matches(envs: Sequence[ScopaEnv], seat_policies: Sequence[Sequence[Policy]],
                on_decision: Optional[Callable] = None, on_step: Optional[Callable] = None,
                max_ticks: int = 100000):
    """Play every env to completion. seat_policies[i] = (policy for seat 0, policy for seat 1)."""
    active = [i for i, e in enumerate(envs) if not e.done]
    for _ in range(max_ticks):
        if not active:
            break
        groups: Dict[int, List[Request]] = {}
        pols: Dict[int, Policy] = {}
        for i in active:
            req = make_request(envs[i], i)
            pol = seat_policies[i][req.player]
            groups.setdefault(id(pol), []).append(req)
            pols[id(pol)] = pol
        decisions: Dict[int, tuple] = {}
        for key, reqs in groups.items():
            for req, dec in zip(reqs, pols[key].decide(reqs)):
                decisions[req.env_idx] = (req, dec)
        nxt = []
        for i in active:
            req, dec = decisions[i]
            env = envs[i]
            if on_decision:
                on_decision(i, req.player, env, req, dec)
            info = env.step(req.actions[dec.idx])
            if on_step:
                on_step(i, req.player, env, info)
            if not env.done:
                nxt.append(i)
        active = nxt


def play_match(env: ScopaEnv, pol0: Policy, pol1: Policy, **hooks):
    run_matches([env], [(pol0, pol1)], **hooks)
    return env
