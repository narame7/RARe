"""Compute reference (random / expert) episode reward for each grid env.

Random: average undiscounted episode reward across N random-policy rollouts.
Expert: BFS shortest-path length from start to goal avoiding pits, then -L
        (since each step costs -1 and goal terminates with -1).

Usage:
    python measure_refs.py [--n_random 200]
"""
import argparse
import sys
from collections import deque

import numpy as np

sys.path.insert(0, "/home/uoscisai/Experiments/RL/rare/code/RARe/code")
from utils.grid_worlds import ENVS_REGISTRY


def random_score(env, n_episodes=200, seed=0):
    rng = np.random.default_rng(seed)
    rewards = []
    for ep in range(n_episodes):
        obs, _ = env.reset(seed=int(rng.integers(1 << 30)))
        done = False
        total = 0.0
        while not done:
            a = int(rng.integers(env.action_size))
            obs, r, term, trunc, _ = env.step(a)
            total += r
            done = term or trunc
        rewards.append(total)
    return float(np.mean(rewards))


def bfs_shortest_path(env):
    """Length of shortest grid path from each start to each goal avoiding pits."""
    pits = set(map(tuple, env.pits))
    H, W = env.shape
    actions = list(env.ACT_DICT.values())
    best = float("inf")
    for start in env.start_idices:
        for goal in env.goal_idices:
            if tuple(start) == tuple(goal):
                continue
            visited = {tuple(start)}
            queue = deque([(tuple(start), 0)])
            while queue:
                pos, d = queue.popleft()
                if pos == tuple(goal):
                    best = min(best, d)
                    break
                for dr, dc in actions:
                    nxt = (pos[0] + dr, pos[1] + dc)
                    if (
                        0 <= nxt[0] < H
                        and 0 <= nxt[1] < W
                        and nxt not in pits
                        and nxt not in visited
                    ):
                        visited.add(nxt)
                        queue.append((nxt, d + 1))
    return best


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--n_random", type=int, default=200)
    args = parser.parse_args()

    print(f"{'env':<10} {'random':>10} {'expert_path':>12} {'expert':>10}")
    label_to_key = {
        "Cliff": "CliffWalking",
        "Bridge": "Bridge",
        "ZigZag": "ZigZag",
        "RZigZag": "RZigZag",
    }
    for label, key in label_to_key.items():
        cls = ENVS_REGISTRY[key]
        env = cls()
        rand = random_score(env, n_episodes=args.n_random)
        path = bfs_shortest_path(env)
        expert = -float(path)
        print(f"{label:<10} {rand:>10.3f} {path:>12d} {expert:>10.3f}")
