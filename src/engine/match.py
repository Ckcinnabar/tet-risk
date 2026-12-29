"""Two-player turn-based match: both sides place one piece, then the turn is settled as described in docs/design.md."""

import numpy as np
from numba import njit

from .bag import fill_bag, garbage_state, piece_state, rand_below
from .board import HEIGHT, WIDTH, add_garbage_row, clear_lines, fits, full_garbage, lock
from .placements import SPAWN_X, SPAWN_Y, enumerate_turn
from .rules import B2B, COMBO, INFO_SIZE, OUT, SOURCES, load_rules, score, settle

PREVIEW = 5
GARBAGE_CAP = 8
MAX_BATCHES = 64

PLAYER = np.dtype([
    ("board", np.int64, (HEIGHT,)),
    ("queue", np.int64, (14,)),  # index 0 is the current piece; always holds at least 7
    ("q_len", np.int64),
    ("hold", np.int64),  # -1 means empty
    ("b2b", np.int64),
    ("combo", np.int64),
    ("g_amount", np.int64, (MAX_BATCHES,)),  # incoming garbage, oldest first
    ("g_hole", np.int64, (MAX_BATCHES,)),
    ("g_count", np.int64),
    ("piece_rng", np.int64, (1,)),
    ("garbage_rng", np.int64, (1,)),
    ("dead", np.int64),
    ("pieces", np.int64),
    ("lines", np.int64),
    ("attack", np.int64),
    ("garbage_in", np.int64),
    ("g_rows", np.int64),  # garbage rows at the bottom of the board
    ("sent", np.int64),
])

INFO = ("kind", "lines", "spin", "attack", "sent", "garbage_in")


@njit(cache=True)
def _pop(p):
    kind = p["queue"][0]
    p["queue"][:13] = p["queue"][1:].copy()
    p["queue"][13] = 0
    p["q_len"] -= 1
    if p["q_len"] < 7:
        fill_bag(p["queue"], p["q_len"], p["piece_rng"])
        p["q_len"] += 7
    return kind


@njit(cache=True)
def _drop_batch(p):
    p["g_amount"][:-1] = p["g_amount"][1:].copy()
    p["g_hole"][:-1] = p["g_hole"][1:].copy()
    p["g_amount"][-1] = 0
    p["g_hole"][-1] = 0
    p["g_count"] -= 1


@njit(cache=True)
def _receive(p, amount):
    hole = rand_below(p["garbage_rng"], WIDTH)
    n = p["g_count"]
    if n == MAX_BATCHES:  # when the queue is full, merge into the last batch so no lines are lost
        p["g_amount"][n - 1] += amount
        return
    p["g_amount"][n] = amount
    p["g_hole"][n] = hole
    p["g_count"] = n + 1


@njit(cache=True)
def _place(p, move, params, info, parts):
    """Steps 1-3: lock, clear, attack, cancel, garbage entry. Writes the batches to send into parts."""
    kind = _pop(p)
    if move[0]:
        held = p["hold"]
        p["hold"] = kind
        kind = _pop(p) if held < 0 else held
    board = p["board"]
    lock(board, kind, move[1], move[2], move[3])
    garbage_lines = full_garbage(board, p["g_rows"])
    p["g_rows"] -= garbage_lines
    lines = clear_lines(board)
    out = np.zeros(OUT, dtype=np.int64)
    score(params, kind, lines, move[4], garbage_lines, p["b2b"], p["combo"], lines > 0 and not board.any(), out)
    p["b2b"] = out[B2B]
    p["combo"] = out[COMBO]
    attack = out[:B2B].sum()

    pending = p["g_amount"].sum()
    cancel = pending - settle(params, out, p["pieces"], p["sent"], pending, parts)
    left = parts.sum()
    while cancel > 0:
        used = min(cancel, p["g_amount"][0])
        cancel -= used
        p["g_amount"][0] -= used
        if p["g_amount"][0] == 0:
            _drop_batch(p)

    entered = 0
    if lines == 0:
        while entered < GARBAGE_CAP and p["g_count"] > 0:
            if add_garbage_row(board, p["g_hole"][0]):
                p["dead"] = 1
            entered += 1
            p["g_amount"][0] -= 1
            if p["g_amount"][0] == 0:
                _drop_batch(p)

    p["pieces"] += 1
    p["lines"] += lines
    p["attack"] += attack
    p["garbage_in"] += entered
    p["g_rows"] = min(HEIGHT, p["g_rows"] + entered)
    p["sent"] += left
    info[0] = kind
    info[1] = lines
    info[2] = move[4]
    info[3] = attack
    info[4] = left
    info[5] = entered
    info[6:INFO_SIZE] = out[:B2B]


@njit(cache=True)
def step_kernel(players, moves, params, info):
    """Settle one turn. moves is int64[2, 5] and must hold legal placements."""
    parts = np.zeros((2, 5), dtype=np.int64)
    for side in range(2):
        _place(players[side], moves[side], params, info[side], parts[side])
    for side in range(2):
        for amount in parts[side]:
            if amount:
                _receive(players[1 - side], amount)
    for side in range(2):
        p = players[side]
        if not fits(p["board"], p["queue"][0], 0, SPAWN_X, SPAWN_Y):
            p["dead"] = 1


@njit(cache=True)
def bag_rest(p):
    """Pieces of the current bag still to come after the preview (bit k = kind k). Kinds only, no order."""
    rest = 0
    for i in range(1 + PREVIEW, p["q_len"]):
        rest |= 1 << p["queue"][i]
    return rest


def new_players(seed):
    players = np.zeros(2, dtype=PLAYER)
    for p in players:
        p["hold"] = -1
        p["piece_rng"] = piece_state(seed)
        p["garbage_rng"] = garbage_state(seed)
        fill_bag(p["queue"], 0, p["piece_rng"])
        p["q_len"] = 7
    return players


class Match:
    """One match. Placement format: (hold, rotation, x, y, spin)."""

    def __init__(self, seed, rules="tetrio"):
        if not isinstance(seed, (int, np.integer)) or not 0 <= seed < 2**32:
            raise ValueError("seed must be an integer from 0 to 2^32-1")
        self.seed = int(seed)
        self.rules = load_rules(rules)
        self.players = new_players(self.seed)
        self.moves = []

    def legal(self, side):
        p = self.players[side]
        found = enumerate_turn(p["board"], p["queue"][0], p["hold"], p["queue"][1],
                               self.rules.all_spin)
        return [tuple(row) for row in found.tolist()]

    def view(self, side):
        """What the player can see."""
        p = self.players[side]
        return {
            "board": p["board"].copy(),
            "current": int(p["queue"][0]),
            "preview": p["queue"][1:1 + PREVIEW].tolist(),
            "hold": int(p["hold"]),
            "b2b": int(p["b2b"]),
            "combo": int(p["combo"]),
            "pending": int(p["g_amount"].sum()),
            "bag_rest": [k for k in range(7) if int(bag_rest(p)) >> k & 1],
        }

    @property
    def result(self):
        """None while running, otherwise (1, -1), (-1, 1) or (0, 0) for the two sides."""
        a, b = self.players["dead"].tolist()
        return (b - a, a - b) if a or b else None

    def step(self, move0, move1):
        if self.result is not None:
            raise ValueError("the match is over")
        moves = tuple(tuple(int(v) for v in m) for m in (move0, move1))
        for side, move in enumerate(moves):
            if move not in self.legal(side):
                raise ValueError(f"illegal placement for player {side}: {move}")
        info = np.zeros((2, INFO_SIZE), dtype=np.int64)
        step_kernel(self.players, np.array(moves, dtype=np.int64), self.rules.params, info)
        self.moves.append(moves)
        return [dict(zip(INFO, row), sources=dict(zip(SOURCES, row[6:]))) for row in info.tolist()]

    def replay(self):
        """Replay data that can be stored as JSON."""
        return {"seed": self.seed, "rules": self.rules.name, "moves": self.moves}

    @classmethod
    def from_replay(cls, data):
        match = cls(data["seed"], data["rules"])
        for a, b in data["moves"]:
            match.step(a, b)
        return match
