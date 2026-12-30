"""Common agent interface: reset(seed) and choose(players, side) -> int64[5] placement.

choose must not modify players, nor use pieces beyond the preview, garbage hole positions, or the environment's RNG.
"""

import tomllib
from pathlib import Path

import numpy as np

from engine.bag import piece_state
from engine.rules import load_rules

from .baselines import (AttackerWeights, ClassicWeights, choose_attacker, choose_classic,
                        choose_random)
from .beam import choose_beam
from .planner import PlannerWeights, choose_planner

ALIASES = {"tetrio8": f"search5x32:{Path(__file__).resolve().parents[2] / 'models' / 'tetrio4.npz'}"}  # same network as tetrio4
CONFIG_DIR = Path(__file__).resolve().parents[2] / "configs" / "agents"
_AGENT_SALT = 0x5EEDC0DE  # keeps agent randomness apart from the piece and garbage RNGs


def load_config(name):
    with open(CONFIG_DIR / f"{name}.toml", "rb") as f:
        return tomllib.load(f)


class Agent:
    def __init__(self, rules):
        self.rules = rules

    def reset(self, seed):
        pass


class Random(Agent):
    def reset(self, seed):
        self.state = piece_state(seed ^ _AGENT_SALT)

    def choose(self, players, side):
        return choose_random(players[side], self.rules.all_spin, self.state)


class Classic(Agent):
    def __init__(self, rules):
        super().__init__(rules)
        self.weights = ClassicWeights(**load_config("classic"))

    def choose(self, players, side):
        return choose_classic(players[side], self.rules.all_spin, self.weights)


class Attacker(Agent):
    def __init__(self, rules):
        super().__init__(rules)
        config = {k: float(v) for k, v in load_config("attacker").items()}
        self.weights = AttackerWeights(**config)

    def choose(self, players, side):
        return choose_attacker(players[side], self.rules.all_spin, self.rules.params, self.weights)


class Beam3(Agent):
    def __init__(self, rules):
        super().__init__(rules)
        config = load_config("beam3")
        self.weights = np.array(config["weights"])
        self.beam, self.discount = config["beam"], config["discount"]

    def choose(self, players, side):
        return choose_beam(players[side], self.rules.all_spin, self.weights, self.beam, self.discount)


class Planner(Agent):
    def __init__(self, rules):
        super().__init__(rules)
        config = load_config("planner")
        self.depth, self.beam = config["depth"], config["beam"]
        self.weights = PlannerWeights(**{k: float(v) for k, v in config["weights"].items()})

    def choose(self, players, side):
        return choose_planner(players[side], self.rules.all_spin, self.rules.params, self.weights,
                              self.depth, self.beam)


AGENTS = {"random": Random, "classic": Classic, "attacker": Attacker, "beam3": Beam3, "planner": Planner}


def make_agent(name, rules="tetrio"):
    name = ALIASES.get(name, name)
    if isinstance(rules, str):
        rules = load_rules(rules)
    if name.startswith("net:"):
        from .net import NetAgent
        return NetAgent(rules, name[4:])
    if name.startswith("search"):
        from .search import SearchAgent
        return SearchAgent.parse(rules, name)
    if name not in AGENTS:
        raise ValueError(f"Unknown agent: {name} (available: {', '.join([*AGENTS, *ALIASES])}, net:MODEL_FILE, or search5x16:MODEL_FILE)")
    return AGENTS[name](rules)
