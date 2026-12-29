"""TD(lambda) targets."""

import numpy as np

RUNNING, FINISHED, TRUNCATED = 0, 1, 2


def td_targets(rewards, values, status, outcomes, gamma, lam):
    """rewards, values, outcomes: [T, games, 2]; status: [T, games]. Returns (targets, trainable mask).

    V(s_t) excludes the attack of piece t itself:
        G_t = γ [ r_{t+1} + (1-λ) V(s_{t+1}) + λ G_{t+1} ]
    When the game is decided, G_t is the outcome. At a truncation or the end of a rollout there is no successor: V(s_t) feeds the previous step and is not trained on.
    """
    targets = np.array(values, copy=True)
    usable = np.zeros(values.shape, dtype=bool)
    for t in range(len(values) - 1, -1, -1):
        if t + 1 < len(values):
            ahead = gamma * (rewards[t + 1] + (1 - lam) * values[t + 1] + lam * targets[t + 1])
            running = status[t] == RUNNING
            targets[t][running] = ahead[running]
            usable[t][running] = True
        finished = status[t] == FINISHED
        targets[t][finished] = outcomes[t][finished]
        usable[t][finished] = True
    return targets, usable
