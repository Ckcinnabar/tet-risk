"""Attack rules. All values come from configs/rules/<name>.toml."""

import tomllib
from collections import namedtuple
from pathlib import Path

import numpy as np
from numba import njit

from .pieces import T

RULES_DIR = Path(__file__).resolve().parents[2] / "configs" / "rules"
SOURCES = ("normal", "tetris", "spin", "b2b", "combo", "perfect_clear", "surge", "garbage")
B2B, COMBO, OUT = len(SOURCES), len(SOURCES) + 1, len(SOURCES) + 2  # layout of the out array
INFO_SIZE = 6 + len(SOURCES)

Params = namedtuple(
    "Params", "table combo combo_multiplier b2b surge_from surge_base split_attack perfect_clear "
              "perfect_clear_b2b garbage_bonus opener all_spin")
Score = namedtuple("Score", "attack sources b2b combo")


@njit(cache=True)
def stored_surge(params, b2b):
    """Lines stored after b2b consecutive difficult clears, released when a normal clear breaks the chain."""
    if params.surge_from == 0 or b2b < params.surge_from:
        return 0
    return params.surge_base + b2b - params.surge_from


@njit(cache=True)
def score(params, kind, lines, spin, garbage_lines, b2b, combo, perfect, out):
    """Writes out[OUT]: each attack source, the new B2B, and the new combo.

    garbage_lines: how many of the cleared lines were garbage.
    b2b: previous consecutive difficult clears (0 = broken). combo: previous consecutive clears.
    """
    out[:] = 0
    if lines == 0:
        out[B2B] = b2b
        return
    row = 3 if spin == 2 and kind != T else spin
    if lines == 4 and params.table[row, 4] == 0:  # four lines always count as a Tetris under these rules
        spin = row = 0
    base = params.table[row, lines]
    out[2 if spin else 1 if lines == 4 else 0] = base
    difficult = spin > 0 or lines == 4
    if difficult or (perfect and params.perfect_clear_b2b):
        out[3] = params.b2b[min(b2b, len(params.b2b) - 1)]
        out[B2B] = b2b + (params.perfect_clear_b2b if perfect and params.perfect_clear_b2b else 1)
    else:
        out[6] = stored_surge(params, b2b)
    if params.combo_multiplier > 0:
        flat = base + out[3]
        total = flat * (1 + params.combo_multiplier * combo)
        if combo > 1:
            total = max(total, np.log1p(1.25 * combo))
        out[4] = int(total) - flat
    else:
        out[4] = params.combo[min(combo, len(params.combo) - 1)]
    if perfect:
        out[5] = params.perfect_clear
    if difficult and garbage_lines > 0:
        out[7] = params.garbage_bonus
    out[COMBO] = combo + 1


@njit(cache=True)
def settle(params, out, pieces, sent, pending, parts):
    """Cancel incoming garbage with this attack. Writes the outgoing batches to parts[5] and returns the lines still incoming.

    pieces and sent are the counts before this piece.
    """
    parts[:] = 0
    attack = out[:B2B].sum()
    if params.split_attack:
        third = (2 * out[6] + 3) // 6  # one third, rounded to nearest
        parts[0] = parts[1] = third
        parts[2] = out[6] - 2 * third
        parts[4] = out[5]
        parts[3] = attack - out[6] - out[5]
    else:
        parts[0] = attack
    for i in range(5):
        if pending == 0:
            break
        power = parts[i]
        double = pieces < params.opener and pending >= sent
        parts[i] = max(0, power - pending)
        pending = max(0, pending - (2 * power if double else power))
    return pending


class Rules:
    def __init__(self, name, config):
        self.name = name
        self.all_spin = 2 if config.get("tetrio_pieces") else int(config["all_spin"])
        table = np.array([config["attack"][k] for k in ("normal", "mini", "full", "full_other")], dtype=np.int64)
        if table.shape != (4, 5):
            raise ValueError(f"{name}: each row of the attack table needs 5 entries")
        self.params = Params(
            table, np.array(config["combo"], dtype=np.int64), float(config.get("combo_multiplier", 0)),
            np.array(config["b2b"], dtype=np.int64), config["surge_from"],
            config.get("surge_base", config["surge_from"]), config.get("split_attack", False),
            config["perfect_clear"], config.get("perfect_clear_b2b", 0), config.get("garbage_bonus", 0),
            config.get("opener", 0), self.all_spin)

    def score(self, lines, spin, b2b, combo, perfect, kind=T, garbage_lines=0):
        out = np.zeros(OUT, dtype=np.int64)
        score(self.params, kind, lines, spin, garbage_lines, b2b, combo, perfect, out)
        v = out.tolist()
        return Score(sum(v[:B2B]), dict(zip(SOURCES, v)), v[B2B], v[COMBO])


def load_rules(name):
    with open(RULES_DIR / f"{name}.toml", "rb") as f:
        return Rules(name, tomllib.load(f))
