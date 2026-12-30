"""Record games and build a replay page that opens directly in a browser.

Usage: uv run python -m eval.record planner attacker --seeds 5000000 5000001 --open
"""

import argparse
import json
import webbrowser
from pathlib import Path

import numpy as np

from agents import make_agent
from engine.board import FULL_ROW, WIDTH
from engine.match import new_players, step_kernel
from engine.pieces import CELLS, KINDS
from engine.placements import find_path
from engine.rules import INFO_SIZE, SOURCES, load_rules, stored_surge

from .arena import MAX_TURNS

ROOT = Path(__file__).resolve().parents[2]
TEMPLATE = ROOT / "web" / "viewer.html"
SLOT = "/*GAMES*/[]"
TRAINING_SLOT = "/*TRAINING*/null"


def _bits(rows):
    return [sum(1 << x for x, c in enumerate(row) if c != ".") for row in rows]


def _apply(rows, kind, pose, board, entered):
    """Update the colored board (strings from bottom to top) and check it against the engine's board."""
    grid = [list(r) for r in rows]
    rot, x, y = pose
    for dx, dy in CELLS[kind, rot].tolist():
        while len(grid) <= y + dy:
            grid.append(["."] * WIDTH)
        grid[y + dy][x + dx] = KINDS[kind]
    grid = [r for r in grid if "." in r]
    garbage = [["." if not int(board[i]) >> x & 1 else "G" for x in range(WIDTH)]
               for i in range(entered)]
    grid = garbage + grid
    while grid and all(c == "." for c in grid[-1]):
        grid.pop()
    out = ["".join(r) for r in grid]
    if _bits(out[:len(board)]) != board[:len(out)].tolist() or board[len(out):].any():
        raise RuntimeError("replay board does not match the engine")
    return out


def record_game(seed, a, b, rules="tetrio", max_turns=MAX_TURNS):
    """Record one game: for each turn and side, the piece, path, resulting board, attack, and state."""
    rules = load_rules(rules)
    agents = [make_agent(n, rules) for n in (a, b)]
    for agent in agents:
        agent.reset(seed)
    players = new_players(seed)
    info = np.zeros((2, INFO_SIZE), dtype=np.int64)
    rows, turns = [[], []], []
    while len(turns) < max_turns and not players["dead"].any():
        moves = np.stack([agents[s].choose(players, s) for s in (0, 1)])
        turn = []
        for s in (0, 1):
            p, m = players[s], moves[s]
            queue, hold = p["queue"][:6].tolist(), int(p["hold"])
            kind = (queue[1] if hold < 0 else hold) if m[0] else queue[0]
            path = find_path(p["board"], kind, m[1:], rules.all_spin)
            turn.append({
                "kind": KINDS[kind],
                "next": "".join(KINDS[k] for k in queue[1:]),
                "holdBefore": KINDS[hold] if hold >= 0 else "",
                "path": path.tolist(),
                "keptB2B": int(p["b2b"]),
                "keptSurge": int(stored_surge(rules.params, p["b2b"])),
            })
        step_kernel(players, moves, rules.params, info)
        for s, t in enumerate(turn):
            p, m = players[s], moves[s]
            kind, lines, spin, attack, sent, entered, *sources = info[s].tolist()
            rows[s] = _apply(rows[s], kind, m[1:4].tolist(), p["board"], entered)
            t.update({
                "hold": KINDS[p["hold"]] if p["hold"] >= 0 else "",
                "rows": rows[s], "lines": lines, "spin": spin, "attack": attack, "sent": sent,
                "garbage": entered, "sources": dict(zip(SOURCES, sources)),
                "b2b": int(p["b2b"]), "surge": int(stored_surge(rules.params, p["b2b"])), "combo": int(p["combo"]),
                "pending": int(p["g_amount"].sum()), "dead": int(p["dead"]),
            })
        turns.append(turn)
    dead = players["dead"].tolist()
    result = "draw" if all(dead) else "unfinished" if not any(dead) else ("1" if dead[0] else "0")
    return {"seed": seed, "names": [a, b], "rules": rules.name, "result": result, "turns": turns}


def write_page(games, out, training=None):
    page = TEMPLATE.read_text(encoding="utf-8")
    if page.count(SLOT) != 1 or page.count(TRAINING_SLOT) != 1:
        raise RuntimeError("viewer.html is missing its data slots")

    def embed(value):
        return json.dumps(value, separators=(",", ":"), ensure_ascii=False).replace("</", "<\\/")
    out = Path(out).resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    page = page.replace(TRAINING_SLOT, embed(training)).replace(SLOT, embed(games))
    out.write_text(page, encoding="utf-8")
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("players", nargs="+", help="agents in pairs; several pairs are allowed")
    p.add_argument("--seeds", type=int, nargs="+", default=[5_000_000])
    p.add_argument("--rules", default="tetrio")
    p.add_argument("--max-turns", type=int, default=MAX_TURNS)
    p.add_argument("--out", default=str(ROOT / "runs" / "viewer.html"))
    p.add_argument("--open", action="store_true", help="open the page in a browser when done")
    args = p.parse_args()
    if len(args.players) % 2:
        p.error("agents must come in pairs")
    pairs = zip(args.players[::2], args.players[1::2])
    games = [record_game(seed, a, b, args.rules, args.max_turns)
             for a, b in pairs for seed in args.seeds]
    out = write_page(games, args.out)
    for g in games:
        print(f"seed {g['seed']} {g['names'][0]} vs {g['names'][1]}: {len(g['turns'])} turns, result {g['result']}")
    print(out)
    if args.open:
        webbrowser.open(out.as_uri())


if __name__ == "__main__":
    main()
