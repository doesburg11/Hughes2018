"""Can Harvest's apples be exhausted? Scripted agents that always walk to the nearest apple.

An exploratory check without any learning. It shows whether one greedy policy
depletes this map within an episode, and when. It does not show whether Harvest
is a commons dilemma at a given length: that needs a comparison with restraint.

    python check_harvest_greedy.py
"""

from __future__ import annotations

import argparse

import numpy as np

from hughes2018.envs.grid_engine import (
    APPLE,
    STAY,
    STEP_BACKWARD,
    STEP_FORWARD,
    STEP_LEFT,
    STEP_RIGHT,
    WALL,
    GridWorldConfig,
    move_delta,
)
from hughes2018.envs.harvest import HarvestEnv

MOVES = (STEP_FORWARD, STEP_BACKWARD, STEP_LEFT, STEP_RIGHT)


def greedy_action(env, agent, rng: np.random.Generator, target_type: int = APPLE) -> int:
    """One step towards a nearest apple (whole map visible, ties broken at random)."""
    targets = np.argwhere(env.grid == target_type)
    if len(targets) == 0:
        return STAY
    distance = np.abs(targets - [agent.row, agent.col]).sum(axis=1)
    target = targets[rng.choice(np.flatnonzero(distance == distance.min()))]
    others = {(a.row, a.col) for a in env.agents.values() if a is not agent}
    best, best_distance = [STAY], np.inf
    for move in MOVES:
        dr, dc = move_delta(agent.orientation, move)
        r, c = agent.row + dr, agent.col + dc
        if env.grid[r, c] == WALL or (r, c) in others:
            continue
        d = abs(r - target[0]) + abs(c - target[1])
        if d < best_distance:
            best, best_distance = [move], d
        elif d == best_distance:
            best.append(move)
    return int(rng.choice(best))


def run_episode(seed: int, num_agents: int = 5, length: int = 1000) -> tuple[np.ndarray, int]:
    """Collective reward per step, and the number of apples left at the end."""
    rng = np.random.default_rng(seed)
    config = GridWorldConfig(height=16, width=22, episode_length=length)  # HarvestEnv's own map size
    env = HarvestEnv(num_agents, config, rng=np.random.default_rng(1000 + seed))
    rewards = np.zeros(length)
    for t in range(length):
        _, reward, _, _ = env.step({i: greedy_action(env, a, rng) for i, a in env.agents.items()})
        rewards[t] = sum(reward.values())
    return rewards, int((env.grid == APPLE).sum())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--num-agents", type=int, default=5)
    parser.add_argument("--episodes", type=int, default=200)
    args = parser.parse_args()
    results = [run_episode(s, args.num_agents) for s in range(args.episodes)]
    rewards = np.array([r for r, _ in results])
    print(f"collective return over 1,000 steps: {rewards.sum(axis=1).mean():.0f} (at most {1000 * args.num_agents})")
    print("per 200 steps:", rewards.reshape(len(results), 5, 200).sum(axis=2).mean(axis=0).round().astype(int))
    print(f"apples left at the end: {np.mean([left for _, left in results]):.0f} of 280")


if __name__ == "__main__":
    main()
