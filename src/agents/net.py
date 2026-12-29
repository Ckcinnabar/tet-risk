"""Choose placements with a trained value network (NumPy only, so evaluation workers need not load PyTorch)."""

import json

import numpy as np

from .encode import NAMES, expand_one


def save_model(path, layers, attack_reward, meta):
    arrays = {}
    for i, (w, b) in enumerate(layers):
        arrays[f"w{i}"], arrays[f"b{i}"] = np.asarray(w, np.float32), np.asarray(b, np.float32)
    info = {"attack_reward": attack_reward, "features": NAMES[:len(arrays["w0"])], **meta}
    np.savez(path, meta=json.dumps(info, ensure_ascii=False), **arrays)


class Model:
    def __init__(self, path):
        with np.load(path, allow_pickle=False) as data:
            self.meta = json.loads(str(data["meta"]))
            n = sum(k.startswith("w") for k in data.files)
            self.layers = [(data[f"w{i}"], data[f"b{i}"]) for i in range(n)]
        self.inputs = len(self.layers[0][0])
        if self.meta["features"] != NAMES[:self.inputs]:
            raise ValueError(f"{path}: features do not match the current code")

    def value(self, x):
        x = x[:, :self.inputs]
        for i, (w, b) in enumerate(self.layers):
            x = x @ w + b
            if i < len(self.layers) - 1:
                np.maximum(x, 0, out=x)
        return x[:, 0]


class NetAgent:
    def __init__(self, rules, path):
        self.rules, self.model = rules, Model(path)
        self.attack_reward = self.model.meta["attack_reward"]

    def reset(self, seed):
        pass

    def choose(self, players, side):
        moves, attack, x = expand_one(players[side], players[1 - side], self.rules.params)
        return moves[int(np.argmax(self.attack_reward * attack + self.model.value(x)))]
