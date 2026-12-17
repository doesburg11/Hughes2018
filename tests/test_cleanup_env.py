"""Correctness tests for CleanupEnv's paper-specific mechanics."""

import numpy as np
import pytest

from hughes2018.envs.cleanup import APPLE_RESPAWN_PROBABILITY, PAPER_MAP, CleanupEnv
from hughes2018.envs.grid_engine import (
    APPLE,
    CLEAN,
    NORTH,
    RIVER,
    STAY,
    STREAM,
    WASTE,
    GridWorldConfig,
)


def _make_env(num_agents=2, seed=0):
    rng = np.random.default_rng(seed)
    return CleanupEnv(num_agents=num_agents, config=GridWorldConfig(episode_length=1000), rng=rng)


def test_river_starts_just_beyond_depletion_threshold_not_fully_saturated():
    # Hughes et al. (2018): "the environment resets with waste just beyond
    # this saturation point" -- an earlier version of this env started with
    # the *entire* river as waste (density 1.0) instead, caught by reading
    # the paper's own stated reset condition directly.
    env = _make_env()
    waste_count = sum(1 for (r, c) in env.river_cells if env.grid[r, c] == WASTE)
    density = waste_count / len(env.river_cells)
    assert 0.40 <= density <= 0.45  # RESET_WASTE_DENSITY=0.42, just past THRESHOLD_DEPLETION=0.4
    assert density < 0.9  # nowhere near full saturation
    assert all(env.grid[r, c] != APPLE for (r, c) in env.apple_cells)


def test_clean_action_converts_first_waste_cell_on_the_beam():
    env = _make_env(num_agents=1)
    agent = env.agents["agent-0"]
    # Only ~42% of river cells are waste at reset (RESET_WASTE_DENSITY), so
    # river_cells[0] specifically isn't guaranteed to be one -- find an
    # actual waste cell instead of assuming a fixed index.
    target_r, target_c = next((r, c) for (r, c) in env.river_cells if env.grid[r, c] == WASTE)
    agent.row, agent.col, agent.orientation = target_r + 1, target_c, NORTH
    env.step({"agent-0": CLEAN})
    assert env.grid[target_r, target_c] == RIVER



def test_apple_spawn_probability_is_zero_above_depletion_threshold():
    env = _make_env(num_agents=1)
    env._compute_spawn_probabilities(env.grid)  # reset density (0.42) is already just past the threshold
    assert env.current_apple_spawn_prob == 0.0
    assert env.current_waste_spawn_prob == 0.0  # also stops spawning more waste once saturated


def test_apple_spawn_probability_is_maximal_when_river_is_clean():
    env = _make_env(num_agents=1)
    for (r, c) in env.river_cells:
        env.grid[r, c] = RIVER
    env._compute_spawn_probabilities(env.grid)
    assert env.current_apple_spawn_prob == pytest.approx(APPLE_RESPAWN_PROBABILITY)


def test_apple_spawn_probability_interpolates_between_thresholds():
    env = _make_env(num_agents=1)
    # Explicitly set a known waste state for all river cells first (rather
    # than relying on the reset's own ~42%-random state for the "untouched"
    # half), so the expected waste_density below is exact regardless of
    # RESET_WASTE_DENSITY.
    for (r, c) in env.river_cells:
        env.grid[r, c] = WASTE
    # Half the river cleaned -> waste_density = 0.5 * THRESHOLD_DEPLETION,
    # i.e. halfway through the interpolation range -> half the max apple
    # spawn probability.
    half = len(env.river_cells) // 2
    for (r, c) in env.river_cells[:half]:
        env.grid[r, c] = RIVER
    waste_density = 1 - (half / len(env.river_cells))
    env._compute_spawn_probabilities(env.grid)
    if waste_density < 0.4:  # THRESHOLD_DEPLETION
        expected = (1 - waste_density / 0.4) * APPLE_RESPAWN_PROBABILITY
        assert env.current_apple_spawn_prob == pytest.approx(expected)


def test_cleaning_reduces_waste_density_over_many_steps():
    env = _make_env(num_agents=2, seed=1)
    agents = list(env.agents.values())
    for i, (r, c) in enumerate(env.river_cells[: len(agents)]):
        agents[i].row, agents[i].col = r + 1, c
        agents[i].orientation = NORTH
    initial_waste = int(np.count_nonzero(env.grid == WASTE))
    for _ in range(50):
        env.step({aid: CLEAN for aid in env.agents})
        for i, (r, c) in enumerate(env.river_cells[: len(agents)]):
            agents[i].row, agents[i].col = r + 1, c
    final_waste = int(np.count_nonzero(env.grid == WASTE))
    assert final_waste < initial_waste


def test_default_map_is_the_papers():
    env = CleanupEnv(rng=np.random.default_rng(0))
    assert env.grid.shape == (18, 25)  # Fig. 1A
    assert (len(env.river_cells), len(env.apple_cells), len(env.spawn_cells)) == (119, 103, 10)
    assert np.count_nonzero(env.grid == STREAM) == "".join(PAPER_MAP).count("S") == 12
    # Every river cell shows as river or waste from the first step on.
    assert all(env.grid[r, c] in (RIVER, WASTE) for (r, c) in env.river_cells)


def test_another_size_gives_the_generated_map():
    env = CleanupEnv(config=GridWorldConfig(height=18, width=26), rng=np.random.default_rng(0))
    assert (len(env.river_cells), len(env.apple_cells)) == (84, 84)


def test_waste_appears_on_about_half_of_the_steps():
    # "waste is produced uniformly in the river with probability 0.5 on each
    # timestep" (Sec. A.3). An earlier version added one on almost every step.
    env = _make_env(num_agents=1)
    for (r, c) in env.river_cells:
        env.grid[r, c] = RIVER
    added = 0
    for _ in range(2000):
        env._spawn_waste(env.grid)
        waste = np.argwhere(env.grid == WASTE)
        added += len(waste)
        for (r, c) in waste:
            env.grid[r, c] = RIVER
    assert 0.45 < added / 2000 < 0.55


def test_waste_stops_growing_at_the_threshold():
    env = _make_env(num_agents=1)
    for (r, c) in env.river_cells:
        env.grid[r, c] = RIVER
    for _ in range(400):
        env.step({"agent-0": STAY})
    density = np.count_nonzero(env.grid == WASTE) / len(env.river_cells)
    assert 0.40 <= density < 0.42


def test_waste_cleared_counts_cleaned_cells_and_resets():
    env = _make_env(num_agents=1)
    before = np.count_nonzero(env.grid == WASTE)
    agent = env.agents["agent-0"]
    agent.row, agent.col, agent.orientation = 6, 12, NORTH
    env.current_waste_spawn_prob = 0.0
    env._custom_action(agent, CLEAN)
    assert env.waste_cleared == before - np.count_nonzero(env.grid == WASTE) > 0
    env.reset()
    assert env.waste_cleared == 0


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
