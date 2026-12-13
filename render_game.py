"""
render_game.py - Watch Agent_Alpha (bottom) vs Agent_Beta (top) play a Valseriana Scopa d'Assi match to 21.

Controls
    Space        pause / resume          Right Arrow  play exactly one card (works while paused or running)
    Up / Down    faster / slower         R            new match
    H            show / hide Beta's (top) hand        Esc / Q  quit

Cards are loaded from ./assets/carte_bergamasche/<suit>_<rank>.png (+ back.png); any missing card is drawn
procedurally, so the viewer runs with zero assets.  See README.md for filenames / sizes.
The right-hand "Decision Inspector" shows, before each move, the acting agent's policy probability for its top
legal moves (PPO policy; masked softmax over legal actions) and its state-value estimate V(s).

    python render_game.py                       # sampled actions
    python render_game.py --greedy              # argmax actions
    python render_game.py --demo-moves 60 --screenshot shot.png   # headless smoke test
"""
import argparse
import math
import os
import random
import sys

if "--demo-moves" in sys.argv:
    os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
import pygame

from agents import NetPolicy, Request, make_request
from models import AlphaNet, BetaNet, load_checkpoint
from scopa_env import (FACE_NAMES, ORI, SETTEBELLO, SUITS, ScopaEnv, action_str, card_id, maratona_length,
                       rank_of, suit_of)

W, H = 1360, 820
PANEL_X = 985
CARD_W, CARD_H = 82, 126
ASSET_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "assets", "carte_bergamasche")
SUIT_COL = [(196, 140, 10), (190, 40, 40), (40, 90, 170), (40, 130, 60)]       # ori, coppe, spade, bastoni
BG, FELT, INK, DIM = (22, 60, 48), (30, 84, 66), (240, 240, 235), (170, 190, 180)
AGENT_COL = {"Alpha": (80, 150, 240), "Beta": (245, 130, 70)}
SPEEDS = [0.25, 0.5, 1, 2, 4, 8, 16, 40]


# ------------------------------------------------------------------------------------------ cards
class CardArt:
    """Loads PNG/JPG assets when present, else draws procedural cards. Surfaces are cached."""
    def __init__(self):
        self.cache = {}
        self.images = {}
        self.fonts = {}
        found = 0
        for s, sname in enumerate(SUITS):
            for r in range(1, 11):
                for ext in ("png", "jpg", "jpeg"):
                    p = os.path.join(ASSET_DIR, f"{sname}_{r}.{ext}")
                    if os.path.exists(p):
                        try:
                            self.images[card_id(s, r)] = pygame.image.load(p).convert_alpha(); found += 1
                        except pygame.error:
                            pass
                        break
        self.back_img = None
        for ext in ("png", "jpg", "jpeg"):
            p = os.path.join(ASSET_DIR, f"back.{ext}")
            if os.path.exists(p):
                try:
                    self.back_img = pygame.image.load(p).convert_alpha()
                except pygame.error:
                    pass
                break
        self.n_images = found

    def font(self, size, bold=False):
        k = (size, bold)
        if k not in self.fonts:
            f = pygame.font.Font(None, size)
            f.set_bold(bold)
            self.fonts[k] = f
        return self.fonts[k]

    @staticmethod
    def icon(surf, suit, cx, cy, s):
        col = SUIT_COL[suit]
        if suit == 0:                                                   # coin
            pygame.draw.circle(surf, col, (cx, cy), s)
            pygame.draw.circle(surf, (250, 220, 120), (cx, cy), int(s * 0.72), max(2, s // 8))
            pygame.draw.circle(surf, col, (cx, cy), int(s * 0.3))
        elif suit == 1:                                                 # cup
            pygame.draw.polygon(surf, col, [(cx - s, cy - s), (cx + s, cy - s), (cx + int(s * .55), cy + int(s * .25)),
                                            (cx - int(s * .55), cy + int(s * .25))])
            pygame.draw.rect(surf, col, (cx - s // 7, cy + int(s * .2), s // 3, int(s * .6)))
            pygame.draw.rect(surf, col, (cx - int(s * .6), cy + int(s * .75), int(s * 1.2), max(3, s // 5)), border_radius=3)
        elif suit == 2:                                                 # sword
            pygame.draw.polygon(surf, col, [(cx, cy - s), (cx + s // 4, cy + int(s * .35)), (cx - s // 4, cy + int(s * .35))])
            pygame.draw.rect(surf, col, (cx - int(s * .7), cy + int(s * .3), int(s * 1.4), max(3, s // 5)))
            pygame.draw.rect(surf, col, (cx - s // 8, cy + int(s * .45), s // 4, int(s * .5)))
        else:                                                           # club / baton
            pygame.draw.line(surf, col, (cx - int(s * .7), cy + int(s * .8)), (cx + int(s * .5), cy - int(s * .6)), max(5, s // 3))
            pygame.draw.circle(surf, col, (cx + int(s * .55), cy - int(s * .7)), int(s * .42))
            for i in range(3):
                pygame.draw.circle(surf, (230, 230, 200), (cx - int(s * .5) + i * int(s * .45), cy + int(s * .6) - i * int(s * .5)), max(2, s // 9))

    def _procedural(self, card, w, h):
        r, s = rank_of(card), suit_of(card)
        surf = pygame.Surface((w, h), pygame.SRCALPHA)
        pygame.draw.rect(surf, (250, 245, 228), (0, 0, w, h), border_radius=9)
        pygame.draw.rect(surf, SUIT_COL[s], (0, 0, w, h), 3, border_radius=9)
        big, small = self.font(int(h * .30), True), self.font(int(h * .13), True)
        txt = big.render(str(r), True, SUIT_COL[s])
        surf.blit(txt, (8, 4))
        self.icon(surf, s, w // 2, int(h * .46), int(w * .26))
        nm = FACE_NAMES.get(r, "")
        if nm:
            t = small.render(nm.upper(), True, (60, 50, 40)); surf.blit(t, ((w - t.get_width()) // 2, int(h * .70)))
        t = small.render(SUITS[s].upper(), True, SUIT_COL[s]); surf.blit(t, ((w - t.get_width()) // 2, int(h * .83)))
        return surf

    def get(self, card, w=CARD_W, h=CARD_H):
        k = (card, w, h)
        if k not in self.cache:
            if card in self.images:
                self.cache[k] = pygame.transform.smoothscale(self.images[card], (w, h))
            else:
                self.cache[k] = self._procedural(card, w, h)
        return self.cache[k]

    def back(self, w=CARD_W, h=CARD_H):
        k = ("back", w, h)
        if k not in self.cache:
            if self.back_img:
                self.cache[k] = pygame.transform.smoothscale(self.back_img, (w, h))
            else:
                s = pygame.Surface((w, h), pygame.SRCALPHA)
                pygame.draw.rect(s, (120, 30, 40), (0, 0, w, h), border_radius=9)
                pygame.draw.rect(s, (230, 200, 120), (0, 0, w, h), 3, border_radius=9)
                for i in range(6, w - 6, 12):
                    for j in range(6, h - 6, 12):
                        pygame.draw.circle(s, (170, 70, 80), (i, j), 3)
                self.cache[k] = s
        return self.cache[k]


# ------------------------------------------------------------------------------------------ game wrapper
class Game:
    def __init__(self, policies, seed=None):
        self.policies = policies                      # [alpha, beta] -> seats 0, 1
        self.rng = random.Random(seed)
        self.new_match()

    def new_match(self):
        self.env = ScopaEnv(seed=self.rng.randrange(10 ** 9))
        self.last_move = None
        self.mano_msgs = []
        self.moves = 0
        self.plan()

    def plan(self):
        """Compute the acting agent's decision (shown in the inspector BEFORE the move is made)."""
        self.req = None
        if self.env.done:
            return
        self.req = make_request(self.env, 0)
        self.dec = self.policies[self.req.player].decide([self.req])[0]

    def execute(self):
        if self.env.done or self.req is None:
            return
        p, act = self.req.player, self.req.actions[self.dec.idx]
        before = list(self.env.table)
        n_mano = len(self.env.mano_history)
        info = self.env.step(act)
        self.moves += 1
        self.last_move = (p, act, before)
        if info.mano_over:
            h = self.env.mano_history[-1]
            self.mano_msgs = [f"Mano {h['mano']} ended: Alpha +{h['points'][0]}  Beta +{h['points'][1]}"]
            for i, nm in enumerate(("Alpha", "Beta")):
                comp = ", ".join(f"{k} {v}" for k, v in h["components"][i].items() if v)
                self.mano_msgs.append(f"  {nm}: {comp or '-'}")
        self.plan()


# ------------------------------------------------------------------------------------------ drawing
def text(screen, art, s, pos, size=22, col=INK, bold=False, center=False, right=False):
    t = art.font(size, bold).render(s, True, col)
    r = t.get_rect()
    if center:
        r.center = pos
    elif right:
        r.topright = pos
    else:
        r.topleft = pos
    screen.blit(t, r)
    return r


def draw_pile_box(screen, art, g, p, x, y, w=205, h=225):
    env = g.env
    nm = "Alpha" if p == 0 else "Beta"
    pile = env.piles[p]
    pygame.draw.rect(screen, (18, 48, 38), (x, y, w, h), border_radius=10)
    border = AGENT_COL[nm] if (env.turn == p and not env.done) else (60, 100, 85)
    pygame.draw.rect(screen, border, (x, y, w, h), 3, border_radius=10)
    text(screen, art, f"{nm.upper()}  {env.scores[p]} / 21", (x + 10, y + 8), 26, AGENT_COL[nm], True)
    coins = sum(1 for c in pile if suit_of(c) == ORI)
    n7, n6, nA = (sum(1 for c in pile if rank_of(c) == r) for r in (7, 6, 1))
    L = maratona_length(pile)
    rows = [f"Cards   {len(pile):2d} / 40", f"Coins   {coins:2d}", f"Primiera 7/6/A: {n7}/{n6}/{nA}", f"Scope   {env.scopas[p]}",
            f"Settebello: {'YES' if SETTEBELLO in pile else 'no'}", f"Maratona run: {L}" + (" (+%d)" % L if L >= 3 else "")]
    for i, r in enumerate(rows):
        text(screen, art, r, (x + 10, y + 42 + i * 22), 21, INK if i != 4 or SETTEBELLO in pile else DIM)
    text(screen, art, "coins 1..10 captured:", (x + 10, y + 42 + 6 * 22 + 2), 17, DIM)
    run = maratona_length(pile)
    for r in range(1, 11):
        have = card_id(ORI, r) in pile
        rx = x + 10 + (r - 1) * 19
        ry = y + h - 30
        col = (230, 190, 40) if have and r <= run else ((150, 130, 60) if have else (40, 70, 58))
        pygame.draw.rect(screen, col, (rx, ry, 17, 20), border_radius=3)
        text(screen, art, str(r), (rx + 8, ry + 10), 15, (20, 20, 20) if have else DIM, center=True)


def layout_row(n, area_x, area_w, y, w=CARD_W, gap=10, max_step=None):
    if n == 0:
        return []
    step = min(w + gap, (area_w - w) / max(1, n - 1)) if n > 1 else 0
    total = (n - 1) * step + w
    x0 = area_x + (area_w - total) / 2
    return [(int(x0 + i * step), y) for i in range(n)]


def draw_all(screen, art, g, show_top, paused, speed, fps_note=""):
    env = g.env
    screen.fill(BG)
    AX, AW = 225, 740
    pygame.draw.rect(screen, FELT, (AX - 5, 75, AW + 10, 670), border_radius=16)
    # header
    text(screen, art, f"VALSERIANA SCOPA D'ASSI  -  Mano {env.mano_number}  -  deal {env.phase + 1}/2  -  card {min(env.played + 1, 36)}/36",
         (AX + AW // 2, 24), 26, INK, True, center=True)
    text(screen, art, f"Alpha {env.scores[0]}   -   {env.scores[1]} Beta      (first to 21, tie-break: sudden death)",
         (AX + AW // 2, 54), 22, DIM, center=True)
    # hands
    hand_y = {1: 92, 0: 600}
    for p in (1, 0):
        cards = env.hands[p]
        nm = "Alpha" if p == 0 else "Beta"
        pos = layout_row(len(cards), AX, AW, hand_y[p])
        visible = (p == 0) or show_top
        picked = g.req.actions[g.dec.idx][0] if (g.req and g.req.player == p) else None
        for c, (cx, cy) in zip(cards, pos):
            dy = -14 if (c == picked and not env.done) else 0
            screen.blit(art.get(c) if visible else art.back(), (cx, cy + dy))
            if c == picked and not env.done:
                pygame.draw.rect(screen, AGENT_COL[nm], (cx - 2, cy + dy - 2, CARD_W + 4, CARD_H + 4), 3, border_radius=10)
        label = f"{nm} hand" + ("" if visible else " (hidden - press H)")
        text(screen, art, label, (AX + 8, hand_y[p] - 20 if p == 1 else hand_y[p] + CARD_H + 6), 20, DIM)
    # table
    text(screen, art, f"TABLE  ({len(env.table)} cards, sum {env.table_sum()})", (AX + AW // 2, 262), 22, DIM, center=True)
    tcards = sorted(env.table, key=lambda c: (rank_of(c), c))
    per_row = 9
    rows = [tcards[i:i + per_row] for i in range(0, len(tcards), per_row)] or [[]]
    marked = set(g.req.actions[g.dec.idx][1]) if g.req else set()
    for ri, row in enumerate(rows):
        for c, (cx, cy) in zip(row, layout_row(len(row), AX, AW, 285 + ri * 142)):
            screen.blit(art.get(c), (cx, cy))
            if c in marked:
                pygame.draw.rect(screen, (255, 240, 90), (cx - 3, cy - 3, CARD_W + 6, CARD_H + 6), 4, border_radius=10)
    if not env.table:
        text(screen, art, "(empty)", (AX + AW // 2, 350), 28, DIM, center=True)
    # piles
    draw_pile_box(screen, art, g, 1, 10, 80)
    draw_pile_box(screen, art, g, 0, 10, 520)
    # last move strip
    if g.last_move:
        p, act, _ = g.last_move
        nm = "Alpha" if p == 0 else "Beta"
        text(screen, art, f"Last move - {nm}: {action_str(act)}", (AX, 752), 24, AGENT_COL[nm], True)
    text(screen, art, f"[Space] {'RESUME' if paused else 'PAUSE'}   [Right] step   [Up/Down] speed {speed}/s   [R] new match   [H] hide/show Beta hand",
         (AX, 785), 20, DIM)
    draw_inspector(screen, art, g)
    if env.done:
        w = "Alpha" if env.winner == 0 else "Beta"
        pygame.draw.rect(screen, (10, 25, 20), (AX + 120, 400, AW - 240, 110), border_radius=14)
        pygame.draw.rect(screen, AGENT_COL[w], (AX + 120, 400, AW - 240, 110), 4, border_radius=14)
        text(screen, art, f"{w.upper()} WINS  {env.scores[0]} - {env.scores[1]}", (AX + AW // 2, 440), 46, AGENT_COL[w], True, center=True)
        text(screen, art, "press R for a new match", (AX + AW // 2, 485), 24, INK, center=True)


def draw_inspector(screen, art, g):
    x, y, w = PANEL_X, 10, W - PANEL_X - 10
    pygame.draw.rect(screen, (16, 30, 28), (x - 5, y, w + 5, H - 20), border_radius=12)
    text(screen, art, "DECISION INSPECTOR", (x + 8, y + 8), 28, INK, True)
    if g.req is None:
        text(screen, art, "match finished", (x + 8, y + 50), 24, DIM)
    else:
        nm = "Alpha" if g.req.player == 0 else "Beta"
        text(screen, art, f"{nm} to move", (x + 8, y + 42), 30, AGENT_COL[nm], True)
        text(screen, art, f"V(s) = {g.dec.value:+.3f}   (expected match outcome, -1..+1)", (x + 8, y + 74), 19, INK)
        text(screen, art, f"{len(g.req.actions)} legal actions - policy probabilities:", (x + 8, y + 96), 19, DIM)
        probs = g.dec.probs
        order = sorted(range(len(probs)), key=lambda i: -probs[i])
        show = order[:10]
        if g.dec.idx not in show:
            show = show[:9] + [g.dec.idx]
        for r, i in enumerate(show):
            yy = y + 124 + r * 34
            chosen = i == g.dec.idx
            if chosen:
                pygame.draw.rect(screen, (50, 80, 70), (x + 2, yy - 2, w - 6, 32), border_radius=6)
            text(screen, art, action_str(g.req.actions[i])[:34], (x + 8, yy), 20, INK if chosen else (200, 210, 205), chosen)
            pygame.draw.rect(screen, (40, 60, 55), (x + 8, yy + 20, w - 70, 6), border_radius=3)
            pygame.draw.rect(screen, AGENT_COL[nm], (x + 8, yy + 20, max(2, int((w - 70) * float(probs[i]))), 6), border_radius=3)
            text(screen, art, f"{probs[i] * 100:5.1f}%", (x + w - 8, yy + 2), 20, INK, chosen, right=True)
    # mano results
    yy = y + 480
    text(screen, art, "LAST MANO RESULT", (x + 8, yy), 22, INK, True)
    for i, m in enumerate(g.mano_msgs[:3] or ["(none yet)"]):
        text(screen, art, m[:46], (x + 8, yy + 28 + i * 22), 19, DIM)
    yy += 110
    text(screen, art, "MATCH HISTORY (mano points)", (x + 8, yy), 22, INK, True)
    for i, h in enumerate(g.env.mano_history[-7:]):
        text(screen, art, f"Mano {h['mano']:2d}:  Alpha +{h['points'][0]:<2d}  Beta +{h['points'][1]:<2d}   -> {h['scores_after'][0]}-{h['scores_after'][1]}",
             (x + 8, yy + 28 + i * 21), 19, DIM)


# ------------------------------------------------------------------------------------------ main
def load_policies(alpha_path, beta_path, greedy):
    pols, untrained = [], []
    for name, path, cls in (("alpha", alpha_path, AlphaNet), ("beta", beta_path, BetaNet)):
        if os.path.exists(path):
            net, _ = load_checkpoint(path)
        else:
            net = cls(); net.eval(); untrained.append(name)
        pols.append(NetPolicy(net, name, greedy=greedy))
    return pols, untrained


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--alpha", default="checkpoints/alpha_latest.pt")
    ap.add_argument("--beta", default="checkpoints/beta_latest.pt")
    ap.add_argument("--greedy", action="store_true")
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--speed", type=int, default=2, help="index into speed list (0-7)")
    ap.add_argument("--demo-moves", type=int, default=0, help="headless: auto-play N moves, then exit")
    ap.add_argument("--screenshot", default=None)
    args = ap.parse_args()

    pygame.init()
    pygame.display.set_caption("Scopa d'Assi - Valseriana - Alpha vs Beta")
    screen = pygame.display.set_mode((W, H))
    art = CardArt()
    pols, untrained = load_policies(args.alpha, args.beta, args.greedy)
    g = Game(pols, args.seed)
    print(f"card art: {art.n_images}/40 image files found" + (" (procedural fallback for the rest)" if art.n_images < 40 else ""))
    if untrained:
        print("WARNING: no checkpoint for", untrained, "- using untrained weights (run train.py first)")
    paused, speed_i, clock = False, max(0, min(7, args.speed)), pygame.time.Clock()
    show_top, since, step_req = True, 0.0, False
    demo = args.demo_moves

    running = True
    while running:
        dt = clock.tick(60) / 1000.0
        for e in pygame.event.get():
            if e.type == pygame.QUIT:
                running = False
            elif e.type == pygame.KEYDOWN:
                if e.key in (pygame.K_ESCAPE, pygame.K_q):
                    running = False
                elif e.key == pygame.K_SPACE:
                    paused = not paused
                elif e.key == pygame.K_RIGHT:
                    step_req = True
                elif e.key == pygame.K_UP:
                    speed_i = min(len(SPEEDS) - 1, speed_i + 1)
                elif e.key == pygame.K_DOWN:
                    speed_i = max(0, speed_i - 1)
                elif e.key == pygame.K_h:
                    show_top = not show_top
                elif e.key == pygame.K_r:
                    g.new_match(); since = 0.0
        if demo:
            if g.moves < demo and not g.env.done:
                g.execute()
            else:
                draw_all(screen, art, g, show_top, paused, SPEEDS[speed_i])
                if args.screenshot:
                    pygame.image.save(screen, args.screenshot); print("saved", args.screenshot)
                break
        else:
            since += dt
            if step_req:
                g.execute(); since = 0.0; step_req = False
            elif not paused and since >= 1.0 / SPEEDS[speed_i]:
                g.execute(); since = 0.0
        draw_all(screen, art, g, show_top, paused, SPEEDS[speed_i])
        if untrained:
            text(screen, art, "UNTRAINED WEIGHTS: " + ",".join(untrained), (W // 2 - 100, 4), 20, (255, 120, 120), True)
        pygame.display.flip()
    pygame.quit()


if __name__ == "__main__":
    main()
