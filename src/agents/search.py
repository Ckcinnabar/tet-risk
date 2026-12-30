"""Beam search over the visible pieces, scored by a trained value network.

A path is worth the discounted attack reward of its placements plus the discounted value of its last state, so
depth 1 equals the network without search. Uses only what a player can see: pieces beyond the preview enter as
probabilities, garbage holes are guessed without looking at the real ones, and the opponent is assumed to stand still.
"""

import re

import numpy as np
from numba import njit, prange

from engine.board import HEIGHT, WIDTH, add_garbage_row, clear_lines, fits, full_garbage, lock
from engine.match import GARBAGE_CAP, PREVIEW, bag_rest
from engine.pieces import I
from engine.placements import SPAWN_X, SPAWN_Y, enumerate_turn
from engine.rules import B2B, COMBO, OUT, score, settle

from .encode import COUNT, MAX_MOVES, NAMES, WHOLE, encode, look_at
from .features import heights
from .net import Model

READY, READY_I = NAMES.index("ready_rows"), NAMES.index("ready_and_i")
SPIN, SPIN_NEXT = NAMES.index("spin_I"), NAMES.index("spin_next")
HOLD, CURRENT, NEXT = NAMES.index("hold_I"), NAMES.index("current_I"), NAMES.index("next_I")
LATER, REST, ORDER = NAMES.index("later_I"), NAMES.index("rest_I"), NAMES.index("later0_I")
# node: queue index of the piece to place, hold, b2b, combo, incoming, garbage rows, sent, first move, cleared a line
FIRST, HELD, CHAIN, RUN, INCOMING, GARBAGE, SENT, ROOT, CLEARED, FIELDS = range(10)


@njit(cache=True)
def _guess_unseen(out, first, rest):
    """Fill in the pieces beyond the preview with their probabilities. rest is the bag after the preview."""
    left = 0
    for k in range(7):
        left += (rest >> k) & 1
    unseen = first - 1  # pieces drawn beyond the preview by the time queue[first] is the current piece
    for j in range(unseen):
        slot = PREVIEW + 1 + j - first  # 1 = next piece, 2.. = later pieces
        for k in range(7):
            chance = ((rest >> k) & 1) / left if j < left else 1 / 7
            if slot == 1:
                out[NEXT + k] = chance
                if k != 1:  # O cannot spin and has no spin feature
                    out[SPIN_NEXT] += chance * out[SPIN + k - (k > 1)]
                if k == I and out[HOLD + I] == 0 and out[CURRENT + I] == 0:
                    out[READY_I] = chance * out[READY]
            else:
                out[LATER + k] += 0.5 * chance
                out[ORDER + (slot - 2) * 7 + k] = chance
    for k in range(7):
        if unseen < left:
            out[REST + k] = ((rest >> k) & 1) * (left - unseen) / left
        else:
            out[REST + k] = ((7 - (unseen - left) % 7) % 7) / 7


@njit(cache=True)
def _open(board, node, ply, queue, hole):
    """Let the garbage of the previous turn enter, in place. Returns False if the player is dead."""
    if ply == 0:
        return True
    alive = True
    if not node[CLEARED]:
        entered = min(GARBAGE_CAP, node[INCOMING])
        for _ in range(entered):
            alive &= not add_garbage_row(board, hole)
        node[INCOMING] -= entered
        node[GARBAGE] = min(HEIGHT, node[GARBAGE] + entered)
    return alive and fits(board, queue[node[FIRST]], 0, SPAWN_X, SPAWN_Y)


@njit(cache=True)
def _moves(board, node, queue, params):
    at = node[FIRST]
    return enumerate_turn(board, queue[at], node[HELD], queue[at + 1], params.all_spin)


@njit(cache=True)
def _place_all(board, node, moves, ply, queue, rest, pieces, rival_height, rival_pending, base_sent, seen, params,
               new_boards, new_nodes, attacks, features):
    """Write the child of every move of one node."""
    out = np.zeros(OUT, dtype=np.int64)
    parts = np.zeros(5, dtype=np.int64)
    at, hold, b2b, combo, pending, g_rows, sent, root, _ = node
    opener = max(0, params.opener - pieces - ply - 1)
    for i in range(len(moves)):
        use, rot, x, y, spin = moves[i]
        kind, new_hold, first = queue[at], hold, at + 1
        if use:
            kind = queue[at + 1] if hold < 0 else hold
            first = at + 2 if hold < 0 else at + 1
            new_hold = queue[at]
        b = new_boards[i]
        b[:] = board
        lock(b, kind, rot, x, y)
        garbage_lines = full_garbage(b, g_rows)
        lines = clear_lines(b)
        score(params, kind, lines, spin, garbage_lines, b2b, combo, lines > 0 and not b.any(), out)
        left = settle(params, out, pieces + ply, sent, pending, parts)
        total = sent + parts.sum()
        encode(b, new_hold, queue, first, out[B2B], out[COMBO], left, rest, rival_height,
               rival_pending + total - base_sent, g_rows - garbage_lines, opener, params, features[i])
        features[i, WHOLE:] = seen
        if ply > 0:
            _guess_unseen(features[i], first, rest)
        child = new_nodes[i]
        child[FIRST], child[HELD], child[CHAIN], child[RUN] = first, new_hold, out[B2B], out[COMBO]
        child[INCOMING], child[GARBAGE], child[SENT] = left, g_rows - garbage_lines, total
        child[ROOT], child[CLEARED] = i if ply == 0 else root, lines > 0
        attacks[i] = out[:B2B].sum()


@njit(cache=True)
def _expand(boards, nodes, ply, queue, rest, pieces, hole, rival_height, rival_pending, base_sent, seen, params):
    """Place the next piece in every node. Returns parents, boards, nodes, attacks, and features of the children."""
    size = 0
    capacity = len(nodes) * MAX_MOVES
    new_boards = np.empty((capacity, HEIGHT), dtype=np.int64)
    new_nodes = np.empty((capacity, FIELDS), dtype=np.int64)
    parents = np.empty(capacity, dtype=np.int64)
    attacks = np.empty(capacity, dtype=np.int64)
    features = np.empty((capacity, COUNT), dtype=np.float32)
    for n in range(len(nodes)):
        board, node = boards[n].copy(), nodes[n].copy()
        if not _open(board, node, ply, queue, hole):
            continue
        moves = _moves(board, node, queue, params)
        end = size + len(moves)
        _place_all(board, node, moves, ply, queue, rest, pieces, rival_height, rival_pending, base_sent, seen, params,
                   new_boards[size:end], new_nodes[size:end], attacks[size:end], features[size:end])
        parents[size:end] = n
        size = end
    return parents[:size], new_boards[:size], new_nodes[:size], attacks[:size], features[:size]


@njit(cache=True, parallel=True)
def _expand_many(boards, nodes, widths, ply, queues, rests, pieces, holes, rival_heights, rival_pendings, base_sent,
                 seen, params):
    """_expand for many seats at once. offsets[s]:offsets[s + 1] are the children of seat s."""
    seats, beam = nodes.shape[:2]
    counts = np.zeros((seats, beam), dtype=np.int64)
    buffer = np.empty((seats, beam, MAX_MOVES, 5), dtype=np.int64)
    for s in prange(seats):
        for n in range(widths[s]):
            if _open(boards[s, n], nodes[s, n], ply, queues[s], holes[s]):
                found = _moves(boards[s, n], nodes[s, n], queues[s], params)
                counts[s, n] = len(found)
                buffer[s, n, :len(found)] = found
    offsets = np.zeros(seats + 1, dtype=np.int64)
    for s in range(seats):
        offsets[s + 1] = offsets[s] + counts[s].sum()
    total = offsets[seats]
    parents = np.empty(total, dtype=np.int64)
    new_boards = np.empty((total, HEIGHT), dtype=np.int64)
    new_nodes = np.empty((total, FIELDS), dtype=np.int64)
    attacks = np.empty(total, dtype=np.int64)
    features = np.empty((total, COUNT), dtype=np.float32)
    for s in prange(seats):
        a = offsets[s]
        for n in range(widths[s]):
            z = a + counts[s, n]
            _place_all(boards[s, n], nodes[s, n], buffer[s, n, :counts[s, n]], ply, queues[s], rests[s], pieces[s],
                       rival_heights[s], rival_pendings[s], base_sent[s], seen[s], params,
                       new_boards[a:z], new_nodes[a:z], attacks[a:z], features[a:z])
            parents[a:z] = n
            a = z
    return offsets, parents, new_boards, new_nodes, attacks, features


@njit(cache=True, parallel=True)
def _select_many(offsets, parents, new_boards, new_nodes, rewards, values, boards, nodes, gains, widths, best):
    """Keep the best children of every seat, in place. rewards are already discounted, values too."""
    beam = nodes.shape[1]
    for s in prange(len(widths)):
        a, z = offsets[s], offsets[s + 1]
        if a == z:  # every path is dead: keep the earlier choice and stop
            widths[s] = 0
            continue
        total = gains[s][parents[a:z]] + rewards[a:z]
        keep = _best(total + values[a:z], total, new_boards[a:z], new_nodes[a:z], beam)
        widths[s] = len(keep)
        for j in range(len(keep)):
            boards[s, j] = new_boards[a + keep[j]]
            nodes[s, j] = new_nodes[a + keep[j]]
            gains[s, j] = total[keep[j]]
        best[s] = nodes[s, 0, ROOT]


@njit(cache=True)
def _best(values, gains, boards, nodes, beam):
    """Indices of the best distinct children, best first."""
    keep = np.empty(beam, dtype=np.int64)
    size = 0
    for i in np.argsort(-values, kind="mergesort"):
        same = False
        for j in keep[:size]:  # different orders can reach the same state
            if (gains[i] == gains[j] and np.array_equal(nodes[i, :ROOT], nodes[j, :ROOT])
                    and np.array_equal(boards[i], boards[j])):
                same = True
                break
        if not same:
            keep[size] = i
            size += 1
            if size == beam:
                break
    return keep[:size]


def start(p):
    """Everything the search may know about a player: (board, node, queue padded with -1, rest of the bag)."""
    queue = np.full(PREVIEW + 3, -1, dtype=np.int64)
    queue[:PREVIEW + 1] = p["queue"][:PREVIEW + 1]
    node = np.array([[0, p["hold"], p["b2b"], p["combo"], p["g_amount"].sum(), p["g_rows"], p["sent"], 0, 0]],
                    dtype=np.int64)
    return p["board"][None].copy(), node, queue, int(bag_rest(p))


@njit(cache=True, parallel=True)
def _look(players, params):
    seats = len(players)
    tall, seen = np.empty(seats, dtype=np.int64), np.empty((seats, COUNT - WHOLE), dtype=np.float32)
    for s in prange(seats):
        tall[s] = heights(players[s]["board"]).max()
        seen[s] = look_at(players[s], params)
    return tall, seen


def search_many(players, params, value, attack_reward, gamma, depth, beam, holes):
    """Search for every seat; each adjacent pair in players is one game. Returns the chosen move index per seat.

    value(features, offsets) scores states, where offsets split the rows by seat. holes is int[seats, depth].
    """
    seats = len(players)
    boards = np.zeros((seats, beam, HEIGHT), dtype=np.int64)
    nodes = np.zeros((seats, beam, FIELDS), dtype=np.int64)
    queues, rests = np.empty((seats, PREVIEW + 3), dtype=np.int64), np.empty(seats, dtype=np.int64)
    for s, p in enumerate(players):
        board, node, queues[s], rests[s] = start(p)
        boards[s, 0], nodes[s, 0] = board[0], node[0]
    gains, widths, best = np.zeros((seats, beam)), np.ones(seats, dtype=np.int64), np.zeros(seats, dtype=np.int64)
    rival = np.arange(seats) ^ 1
    tall, seen = _look(players, params)
    pending = players["g_amount"].sum(axis=1)
    limit = np.where(players["hold"] >= 0, depth, min(depth, PREVIEW - 1))
    for ply in range(depth):
        widths[limit <= ply] = 0
        offsets, parents, new_boards, new_nodes, attacks, x = _expand_many(
            boards, nodes, widths, ply, queues, rests, players["pieces"].copy(), holes[:, ply].copy(),
            tall[rival], pending[rival], players["sent"].copy(), seen[rival], params)
        scale = gamma ** ply
        _select_many(offsets, parents, new_boards, new_nodes, scale * attack_reward * attacks,
                     scale * value(x, offsets).astype(np.float64), boards, nodes, gains, widths, best)
    return best


def grade_many(players, picks, params, value, attack_reward, gamma, depth, beam, holes, loss=-1.0):
    """What each placement is worth after looking depth pieces ahead, the placement itself included.

    players holds one pair per question: the player to grade and the opponent. picks are their move indices.
    Returns the discounted reward after the placement plus the discounted value of the last state, which is what the
    value network should answer for the state right after the placement. A path that always dies ends in loss.
    """
    seats = len(players)
    boards = np.zeros((seats, beam, HEIGHT), dtype=np.int64)
    nodes = np.zeros((seats, beam, FIELDS), dtype=np.int64)
    queues, rests = np.empty((seats, PREVIEW + 3), dtype=np.int64), np.empty(seats, dtype=np.int64)
    for s, p in enumerate(players):
        board, node, queues[s], rests[s] = start(p)
        boards[s, 0], nodes[s, 0] = board[0], node[0]
    mine = np.arange(0, seats, 2)
    gains, best = np.zeros((seats, beam)), np.zeros(seats, dtype=np.int64)
    widths = (np.arange(seats) % 2 == 0).astype(np.int64)
    rival = np.arange(seats) ^ 1
    tall, seen = _look(players, params)
    pending = players["g_amount"].sum(axis=1)
    limit = np.where(players["hold"] >= 0, depth, min(depth, PREVIEW - 1))
    grades = np.zeros(seats)
    for ply in range(depth):
        widths[limit <= ply] = 0
        offsets, parents, new_boards, new_nodes, attacks, x = _expand_many(
            boards, nodes, widths, ply, queues, rests, players["pieces"].copy(), holes[:, ply].copy(),
            tall[rival], pending[rival], players["sent"].copy(), seen[rival], params)
        if ply == 0:
            at = offsets[mine] + picks
            if (at >= offsets[mine + 1]).any():
                raise ValueError("there is no such placement")
            boards[mine, 0], nodes[mine, 0] = new_boards[at], new_nodes[at]
            grades[mine] = value(x[at], np.arange(len(at) + 1))
            continue
        scale = gamma ** ply
        dead = (widths > 0) & (np.diff(offsets) == 0)
        grades[dead] = gains[dead, 0] + scale * loss
        rewards, values = scale * attack_reward * attacks, scale * value(x, offsets).astype(np.float64)
        alive = np.flatnonzero(np.diff(offsets))
        if len(alive):
            seat = np.repeat(np.arange(seats), np.diff(offsets))
            grades[alive] = np.maximum.reduceat(gains[seat, parents] + rewards + values, offsets[alive])
        _select_many(offsets, parents, new_boards, new_nodes, rewards, values, boards, nodes, gains, widths, best)
    return grades[mine]


class SearchAgent:
    def __init__(self, rules, path, depth=5, beam=16):
        if not 1 <= depth <= PREVIEW or beam < 1:
            raise ValueError(f"search depth must be 1-{PREVIEW} and the beam at least 1")
        self.rules, self.model, self.depth, self.beam = rules, Model(path), depth, beam
        self.attack_reward = self.model.meta["attack_reward"]
        self.gamma = self.model.meta.get("gamma", 0.98)
        self.rng = np.random.default_rng(0)

    @classmethod
    def parse(cls, rules, name):
        """name is search<depth>x<beam>:MODEL_FILE."""
        found = re.fullmatch(r"search(\d+)x(\d+):(.+)", name)
        if not found:
            raise ValueError(f"expected search<depth>x<beam>:MODEL_FILE, got {name}")
        return cls(rules, found[3], int(found[1]), int(found[2]))

    def reset(self, seed):
        self.rng = np.random.default_rng(0)  # never derived from the match seed

    def choose(self, players, side):
        p, rival = players[side], players[1 - side]
        boards, nodes, queue, rest = start(p)
        holes = self.rng.integers(0, WIDTH, self.depth)
        rival_height, rival_pending = int(heights(rival["board"]).max()), int(rival["g_amount"].sum())
        seen = look_at(rival, self.rules.params)
        # with an empty hold the first swap uses two pieces, so one fewer placement is fully visible
        depth = self.depth if p["hold"] >= 0 else min(self.depth, PREVIEW - 1)
        gains, best = np.zeros(1), 0
        for ply in range(depth):
            parents, new_boards, new_nodes, attacks, x = _expand(
                boards, nodes, ply, queue, rest, int(p["pieces"]), int(holes[ply]),
                rival_height, rival_pending, int(p["sent"]), seen, self.rules.params)
            if not len(parents):  # every path is dead: keep the choice from the previous ply
                break
            value = self.model.value(x)
            if ply == 0:  # same arithmetic as the network without search
                gains = self.attack_reward * attacks
                values = gains + value
            else:
                gains = gains[parents] + self.gamma ** ply * self.attack_reward * attacks
                values = gains + self.gamma ** ply * value
            keep = _best(values, gains, new_boards, new_nodes, self.beam)
            boards, nodes, gains = new_boards[keep], new_nodes[keep], gains[keep]
            best = int(nodes[0, ROOT])
        return enumerate_turn(p["board"], p["queue"][0], p["hold"], p["queue"][1], self.rules.all_spin)[best]
