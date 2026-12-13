"""
models.py - Policy/value networks for the two co-evolving agents.

Both networks share one interface so PPO / analysis / the viewer can treat them uniformly:

    logits, value = net(state[B, STATE_DIM], act[B, A, ACTION_DIM], mask[B, A])

`act` holds one feature row per *legal action* (card played + captured cards + engineered
tactical features); `mask` is True for real (non-padding) actions.  Padding / illegal
entries receive a logit of -inf (invalid-action masking), so softmax gives them probability 0.

  * AlphaNet - plain MLP trunk, action scored by an MLP over [state_emb ; action_emb].
  * BetaNet  - residual LayerNorm trunk, action scored by scaled dot-product attention-style
               matching between a state query and action keys, plus a learned per-action prior.

They have different inductive biases on purpose, so that the two agents can develop
different styles while training against each other.
"""
from __future__ import annotations

import math
from typing import Dict, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from scopa_env import ACTION_DIM, STATE_DIM

NEG_INF = float("-inf")


def _init(m: nn.Module, gain: float = math.sqrt(2)):
    if isinstance(m, nn.Linear):
        nn.init.orthogonal_(m.weight, gain)
        nn.init.zeros_(m.bias)


class AlphaNet(nn.Module):
    arch = "alpha_mlp"

    def __init__(self, state_dim: int = STATE_DIM, act_dim: int = ACTION_DIM, hidden: int = 256):
        super().__init__()
        self.state_enc = nn.Sequential(nn.Linear(state_dim, hidden), nn.ReLU(),
                                       nn.Linear(hidden, hidden), nn.ReLU())
        self.act_enc = nn.Sequential(nn.Linear(act_dim, 128), nn.ReLU(),
                                     nn.Linear(128, 128), nn.ReLU())
        self.policy_head = nn.Sequential(nn.Linear(hidden + 128, 128), nn.ReLU(), nn.Linear(128, 1))
        self.value_head = nn.Sequential(nn.Linear(hidden, 128), nn.ReLU(), nn.Linear(128, 1))
        self.apply(_init)
        _init(self.policy_head[-1], 0.01)
        _init(self.value_head[-1], 1.0)

    def embed(self, state):
        """Hidden state representation (used by probing analyses)."""
        return self.state_enc(state)

    def forward(self, state, act, mask):
        hs = self.state_enc(state)                                   # [B, H]
        ha = self.act_enc(act)                                       # [B, A, 128]
        z = torch.cat([hs.unsqueeze(1).expand(-1, ha.shape[1], -1), ha], dim=-1)
        logits = self.policy_head(z).squeeze(-1).masked_fill(~mask, NEG_INF)
        value = self.value_head(hs).squeeze(-1)
        return logits, value


class _ResBlock(nn.Module):
    def __init__(self, d: int):
        super().__init__()
        self.net = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, d), nn.GELU(), nn.Linear(d, d))

    def forward(self, x):
        return x + self.net(x)


class BetaNet(nn.Module):
    arch = "beta_resattn"

    def __init__(self, state_dim: int = STATE_DIM, act_dim: int = ACTION_DIM, hidden: int = 192, d_key: int = 96):
        super().__init__()
        self.inp = nn.Linear(state_dim, hidden)
        self.blocks = nn.Sequential(_ResBlock(hidden), _ResBlock(hidden), _ResBlock(hidden))
        self.norm = nn.LayerNorm(hidden)
        self.query = nn.Linear(hidden, d_key)
        self.act_enc = nn.Sequential(nn.Linear(act_dim, 128), nn.GELU(), nn.LayerNorm(128))
        self.key = nn.Linear(128, d_key)
        self.prior = nn.Linear(128, 1)
        self.value_head = nn.Sequential(nn.Linear(hidden, 96), nn.GELU(), nn.Linear(96, 1))
        self.d_key = d_key
        self.apply(lambda m: _init(m, 1.0))
        _init(self.query, 0.1)
        _init(self.key, 0.1)
        _init(self.prior, 0.01)
        _init(self.value_head[-1], 1.0)

    def embed(self, state):
        return self.norm(self.blocks(self.inp(state)))

    def forward(self, state, act, mask):
        h = self.norm(self.blocks(self.inp(state)))                  # [B, H]
        ha = self.act_enc(act)                                       # [B, A, 128]
        q = self.query(h).unsqueeze(1)                               # [B, 1, K]
        k = self.key(ha)                                             # [B, A, K]
        logits = (q * k).sum(-1) / math.sqrt(self.d_key) + self.prior(ha).squeeze(-1)
        logits = logits.masked_fill(~mask, NEG_INF)
        value = self.value_head(h).squeeze(-1)
        return logits, value


ARCHS: Dict[str, type] = {AlphaNet.arch: AlphaNet, BetaNet.arch: BetaNet}
AGENT_ARCH = {"alpha": AlphaNet.arch, "beta": BetaNet.arch}


def build_model(arch: str) -> nn.Module:
    return ARCHS[arch]()


def masked_log_probs(logits: torch.Tensor) -> torch.Tensor:
    """log-softmax that is safe for -inf entries (masked actions get -inf, prob 0)."""
    return F.log_softmax(logits, dim=-1)


def masked_entropy(logits: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    logp = masked_log_probs(logits)
    p = logp.exp()
    safe = logp.masked_fill(~mask, 0.0)          # avoid 0 * -inf = nan (also in the backward pass)
    return -(p * safe).sum(-1)


def pad_batch(states, feats_list, device="cpu") -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """states: list[np.ndarray(S)], feats_list: list[np.ndarray(a_i, F)] -> padded tensors."""
    import numpy as np
    B = len(states)
    A = max(f.shape[0] for f in feats_list)
    act = np.zeros((B, A, feats_list[0].shape[1]), dtype=np.float32)
    mask = np.zeros((B, A), dtype=bool)
    for i, f in enumerate(feats_list):
        act[i, :f.shape[0]] = f
        mask[i, :f.shape[0]] = True
    return (torch.from_numpy(np.stack(states)).to(device),
            torch.from_numpy(act).to(device),
            torch.from_numpy(mask).to(device))


def save_checkpoint(path: str, net: nn.Module, **meta):
    torch.save({"arch": net.arch, "state_dict": net.state_dict(), **meta}, path)


def load_checkpoint(path: str, map_location="cpu") -> Tuple[nn.Module, dict]:
    ck = torch.load(path, map_location=map_location, weights_only=False)
    net = build_model(ck["arch"])
    net.load_state_dict(ck["state_dict"])
    net.eval()
    return net, ck
