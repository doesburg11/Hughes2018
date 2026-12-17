"""What does cleaning pay in Cleanup? Scripted cleaners and foragers, no learning.

Shows what the group earns with 0 to 5 cleaners, and what one agent of each
kind earns: the scripted version of the paper's Schelling diagram (Fig. 2A).

    python check_cleanup_scripted.py
"""

from __future__ import annotations

import argparse

import numpy as np

from check_harvest_greedy import greedy_action
from hughes2018.envs.cleanup import CleanupEnv
from hughes2018.envs.grid_engine import CLEAN, TURN_LEFT, TURN_RIGHT, WALL, WASTE, beam_lines


def waste_in_beam(env: CleanupEnv, agent, orientation: int) -> int:
    """How many waste cells the cleaning beam would clear (at most one per line)."""
    cleared = 0
    for line in beam_lines(agent.row, agent.col, orientation, env.grid.shape):
        for cell in line:
            if env.grid[cell] == WALL:
                break
            if env.grid[cell] == WASTE:
                cleared += 1
                break
    return cleared


def cleaner_action(env: CleanupEnv, agent, rng: np.random.Generator) -> int:
    """Clean if the beam reaches waste, else turn to it, else walk to the nearest waste."""
    hits = [waste_in_beam(env, agent, o) for o in range(4)]
    if hits[agent.orientation]:
        return CLEAN
    if any(hits):
        turn = (int(np.argmax(hits)) - agent.orientation) % 4
        return TURN_LEFT if turn == 3 else TURN_RIGHT
    return greedy_action(env, agent, rng, target_type=WASTE)


def run_episode(cleaners: int, seed: int, num_agents: int = 5) -> tuple[np.ndarray, int]:
    """Each agent's return (the cleaners come first) and the number of waste cells cleared."""
    rng = np.random.default_rng(seed)
    env = CleanupEnv(num_agents, rng=np.random.default_rng(1000 + seed))
    returns = np.zeros(num_agents)
    for _ in range(env.cfg.episode_length):
        actions = {
            aid: (cleaner_action if i < cleaners else greedy_action)(env, agent, rng)
            for i, (aid, agent) in enumerate(env.agents.items())
        }
        _, rewards, _, _ = env.step(actions)
        returns += [rewards[aid] for aid in env.agents]
    return returns, env.waste_cleared


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--episodes", type=int, default=20)
    args = parser.parse_args()
    print("cleaners  group return  per cleaner  per forager  waste cleared")
    for k in range(6):
        results = [run_episode(k, seed) for seed in range(args.episodes)]
        returns = np.mean([r for r, _ in results], axis=0)
        cleaner = f"{returns[:k].mean():.0f}" if k else "-"
        forager = f"{returns[k:].mean():.0f}" if k < 5 else "-"
        print(f"{k:8d}  {returns.sum():12.0f}  {cleaner:>11s}  {forager:>11s}  {np.mean([w for _, w in results]):13.0f}")


if __name__ == "__main__":
    main()
