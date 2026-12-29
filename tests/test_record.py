import json

import pytest

from eval.arena import play_game
from eval.record import SLOT, record_game, write_page


@pytest.mark.parametrize("a,b", [("planner", "attacker"), ("beam3", "random")])
def test_recording_matches_evaluation(a, b):
    """The recording must be the very game the evaluation plays; _apply checks every step against the engine."""
    g = record_game(5_000_000, a, b, max_turns=80)
    r = play_game(5_000_000, a, b, max_turns=80)
    assert len(g["turns"]) == r["turns"]
    for s in (0, 1):
        assert sum(t[s]["attack"] for t in g["turns"]) == r["sides"][s]["attack"]
        assert all(len(t[s]["next"]) == 5 and len(t[s]["path"]) > 1 for t in g["turns"])


def test_page_embeds_the_games(tmp_path):
    g = record_game(5_000_000, "attacker", "random", max_turns=5)
    page = write_page([g], tmp_path / "v.html").read_text(encoding="utf-8")
    assert SLOT not in page
    line = next(x for x in page.splitlines() if x.startswith("const GAMES = "))
    assert json.loads(line[len("const GAMES = "):-1]) == [g]
