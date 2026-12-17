import numpy as np

from check_harvest_greedy import greedy_action, run_episode
from hughes2018.envs.grid_engine import APPLE, EMPTY
from hughes2018.envs.harvest import HarvestEnv


def test_greedy_agent_eats_an_adjacent_apple():
    for orientation in range(4):
        env = HarvestEnv(1, rng=np.random.default_rng(0))
        env.grid[1:-1, 1:-1] = EMPTY
        agent = env.agents["agent-0"]
        agent.row, agent.col, agent.orientation = 5, 5, orientation
        env.grid[5, 6] = APPLE
        _, reward, _, _ = env.step({"agent-0": greedy_action(env, agent, np.random.default_rng(0))})
        assert reward["agent-0"] == 1.0


def test_greedy_agents_earn_much_less_late_in_the_episode():
    rewards, _ = run_episode(seed=0)
    assert rewards.max() <= 5  # at most one apple per agent per step
    assert rewards[-200:].sum() < 0.6 * rewards[:200].sum()
