"""Cleanup: Hughes et al. (2018)'s public-goods intertemporal social dilemma.

Apples give reward but only regrow in proportion to how clean a shared river
is; cleaning the river costs travel time away from the orchard and yields no
direct reward. An agent that never cleans free-rides on whoever does.

Apple regrowth vs. river pollution follows the paper's own piecewise-linear
relationship (also transcribed, independently, in Vinitsky et al.'s port and
in McKee et al. 2023's reuse of this same environment -- these are the
paper's stated dynamics, not an implementation detail borrowed from either):
apples stop regrowing entirely once waste covers >= `THRESHOLD_DEPLETION` of
the river's potential waste area, and regrow at the maximum rate once waste
coverage is at `THRESHOLD_RESTORATION` (0), linearly interpolated between.

Map: by default the paper's own (Fig. 1A), see `PAPER_MAP`. Any other size
gets a simple generated map: a river region on the left, an orchard on the
right, and an open floor strip between them where agents spawn.
"""

from __future__ import annotations

import numpy as np

from hughes2018.envs.grid_engine import (
    APPLE,
    CLEAN,
    EMPTY,
    NUM_ACTIONS_CLEANUP,
    RIVER,
    STREAM,
    WALL,
    WASTE,
    GridWorldConfig,
    GridWorldEnv,
    beam_lines,
)

THRESHOLD_DEPLETION = 0.4
THRESHOLD_RESTORATION = 0.0
WASTE_SPAWN_PROBABILITY = 0.5
# The paper's Sec. A.3 reads "apples spawn in the field with probability
# 0.125x". That agrees with 0.05 if x is how far the waste is below the 0.4
# threshold: 0.125 * (0.4 - waste) = 0.05 * (1 - waste / 0.4), the formula in
# _compute_spawn_probabilities(). An earlier version of this env used 0.125
# as the maximum. Two reference implementations use 0.05: DeepMind's dmlab2d
# (github.com/google-deepmind/lab2d/tree/main/dmlab2d/lib/game_scripts/levels/clean_up,
# simulation.lua's `appleRespawnProbability`) and Eugene Vinitsky et al.'s
# independent, paper-contemporaneous port
# (github.com/eugenevinitsky/sequential_social_dilemma_games,
# social_dilemmas/envs/cleanup.py's `appleRespawnProbability`) -- both agree
# with the paper's text on every *other* checkable constant here
# (thresholdDepletion=0.4, thresholdRestoration=0.0, mudSpawnProbability=0.5)
# too. (Not to be confused with Melting Pot's own `clean_up` substrate, a
# *different*, later, 7-player, timeout-beam variant that only shares the
# name/citation with this paper -- not used as evidence anywhere in this repo.)
APPLE_RESPAWN_PROBABILITY = 0.05

# Hughes et al. (2018), Sec. 2.4: "At the start of each episode, the
# environment resets with waste just beyond this saturation point" -- i.e.
# just past THRESHOLD_DEPLETION, not fully saturated. An earlier version of
# this env filled the *entire* river with waste at reset (density 1.0),
# requiring far more cleaning before any apple could possibly spawn than the
# paper's own design; caught by reading the primary source directly. The
# paper doesn't give an exact margin past the threshold, so 0.42 (a modest,
# documented margin above 0.4) is this repo's own interpretation of "just
# beyond", not a verified reproduction of a specific unstated number.
RESET_WASTE_DENSITY = 0.42

# A post-reset waste-growth grace period (dmlab2d's `dirtGrowthStartTime`)
# and beam cooldowns were both added here, then reverted -- see the
# README's "What's matched vs. simplified" section for the full reasoning
# (dmlab2d has them, but Vinitsky et al.'s independent, paper-contemporaneous
# port has neither, and the paper's own prose is silent either way; unlike
# APPLE_RESPAWN_PROBABILITY above, there was no second source to corroborate
# dmlab2d here).

# The paper's map (Fig. 1A): river on top, a stream down the middle, orchard
# at the bottom. The screenshot does not show every orchard and spawn cell;
# those follow CLEANUP_MAP in Vinitsky et al.'s port (MIT licence), which is
# this map turned by 90 degrees. R = river, S = stream, B = orchard, P = spawn.
PAPER_MAP = (
    "@@@@@@@@@@@@@@@@@@@@@@@@@",
    "@RRRRRRRRRRRRRRRRRRRRRRR@",
    "@RRRRRRRRRRRRRRRRRRRRRRR@",
    "@RRRRRRRRRRRRRRRRRRRRRRR@",
    "@RRRRRRRRRRRRRRRRRRRRRRR@",
    "@ RRR RRR RRRRRRRRRRRRRR@",
    "@          RR  RR    RRR@",
    "@              SS       @",
    "@      P   P   SS   P   @",
    "@        P   PPSS       @",
    "@      P       SS  P    @",
    "@           P PSS       @",
    "@B B B B B B B SSB B B B@",
    "@BBBBBBBBBBBBBBBBBBBBBBB@",
    "@BBBBBBBBBBBBBBBBBBBBBBB@",
    "@BBBBBBBBBBBBBBBBBBBBBBB@",
    "@BBBBBBBBBBBBBBBBBBBBBBB@",
    "@@@@@@@@@@@@@@@@@@@@@@@@@",
)


class CleanupEnv(GridWorldEnv):
    """The default size (18x25) gives the paper's map. Any other size gives a
    generated map: river left, orchard right, spawn strip between them. Until
    2026-12-17 that generated map, at 18x26, was the default."""

    num_actions = NUM_ACTIONS_CLEANUP

    def __init__(self, num_agents: int = 5, config: GridWorldConfig | None = None, rng=None):
        self.river_cells: list[tuple[int, int]] = []
        self.apple_cells: list[tuple[int, int]] = []
        self.spawn_cells: list[tuple[int, int]] = []
        super().__init__(num_agents, config or GridWorldConfig(), rng)

    def _static_grid(self) -> np.ndarray:
        cfg = self.cfg
        if (cfg.height, cfg.width) == (len(PAPER_MAP), len(PAPER_MAP[0])):
            cells = np.array([list(row) for row in PAPER_MAP])
            self.river_cells, self.apple_cells, self.spawn_cells = (
                [(int(r), int(c)) for r, c in np.argwhere(cells == symbol)] for symbol in "RBP"
            )
            grid = np.full(cells.shape, EMPTY, dtype=np.int8)
            grid[cells == "@"] = WALL
            grid[cells == "S"] = STREAM
            return grid

        grid = np.full((cfg.height, cfg.width), EMPTY, dtype=np.int8)
        grid[0, :] = WALL
        grid[-1, :] = WALL
        grid[:, 0] = WALL
        grid[:, -1] = WALL

        # River (left), orchard (right), and a spawn strip between them --
        # sized proportionally to cfg.width (roughly a quarter each for
        # river/orchard, the remainder for spawning) rather than fixed
        # column offsets, so a smaller custom GridWorldConfig (e.g. for a
        # fast test) doesn't silently produce an empty/inverted spawn zone.
        interior_width = cfg.width - 2  # excluding the two wall columns
        zone_width = max(3, interior_width // 4)
        min_interior = 2 * zone_width + 1  # river + orchard + >=1 spawn column
        if interior_width < min_interior:
            raise ValueError(
                f"cfg.width={cfg.width} is too narrow for CleanupEnv's river/spawn/orchard "
                f"layout (needs interior width >= {min_interior}, got {interior_width})"
            )
        river_cols = range(1, 1 + zone_width)
        apple_cols = range(cfg.width - 1 - zone_width, cfg.width - 1)
        spawn_cols = range(1 + zone_width, cfg.width - 1 - zone_width)
        rows = range(2, cfg.height - 2)
        if not rows:
            raise ValueError(f"cfg.height={cfg.height} is too short for CleanupEnv (needs >= 5)")

        self.river_cells = [(r, c) for r in rows for c in river_cols]
        self.apple_cells = [(r, c) for r in rows for c in apple_cols]
        self.spawn_cells = [(r, c) for r in rows for c in spawn_cols]
        return grid

    def _spawn_points(self) -> list[tuple[int, int]]:
        return self.spawn_cells

    def _reset_cells(self, grid: np.ndarray) -> None:
        # Waste starts at RESET_WASTE_DENSITY (see its docstring) -- just
        # beyond THRESHOLD_DEPLETION, not the whole river -- matching the
        # paper's own stated reset condition. The orchard starts empty
        # either way, since current_apple_spawn_prob starts at 0 regardless
        # (apples can't spawn above THRESHOLD_DEPLETION, which this reset
        # density is chosen to just exceed).
        num_waste_cells = round(RESET_WASTE_DENSITY * len(self.river_cells))
        cells = list(self.river_cells)
        self.rng.shuffle(cells)
        for (r, c) in cells[:num_waste_cells]:
            grid[r, c] = WASTE
        for (r, c) in cells[num_waste_cells:]:
            grid[r, c] = RIVER
        self.waste_cleared = 0  # this episode; the paper's contribution to the public good (Sec. A.4)
        self.potential_waste_area = len(self.river_cells)
        self.current_apple_spawn_prob = 0.0
        self.current_waste_spawn_prob = WASTE_SPAWN_PROBABILITY

    def _custom_action(self, agent, action: int) -> float:
        if action != CLEAN:
            return 0.0
        lines = beam_lines(agent.row, agent.col, agent.orientation, self.grid.shape)
        for line in lines:
            for (r, c) in line:
                if self.grid[r, c] == WALL:
                    break
                if self.grid[r, c] == WASTE:
                    self.grid[r, c] = RIVER
                    self.waste_cleared += 1
                    break  # the cleaning beam stops at the first waste cell it clears
        return 0.0  # cleaning itself has no direct extrinsic reward

    def _map_update(self, grid: np.ndarray) -> None:
        self._compute_spawn_probabilities(grid)
        self._spawn_waste(grid)
        self._spawn_apples(grid)

    def _compute_spawn_probabilities(self, grid: np.ndarray) -> None:
        waste_count = int(np.count_nonzero(grid == WASTE))
        waste_density = waste_count / self.potential_waste_area if self.potential_waste_area else 0.0
        if waste_density >= THRESHOLD_DEPLETION:
            self.current_apple_spawn_prob = 0.0
            self.current_waste_spawn_prob = 0.0
        else:
            self.current_waste_spawn_prob = WASTE_SPAWN_PROBABILITY
            if waste_density <= THRESHOLD_RESTORATION:
                self.current_apple_spawn_prob = APPLE_RESPAWN_PROBABILITY
            else:
                span = THRESHOLD_DEPLETION - THRESHOLD_RESTORATION
                self.current_apple_spawn_prob = (
                    1 - (waste_density - THRESHOLD_RESTORATION) / span
                ) * APPLE_RESPAWN_PROBABILITY

    def _spawn_waste(self, grid: np.ndarray) -> None:
        # One draw per step, then a random clean cell: "waste is produced
        # uniformly in the river with probability 0.5 on each timestep" (Sec.
        # A.3; same in dmlab2d). Until 2026-12-17 the draw was repeated for
        # each clean cell until one succeeded (as in Vinitsky et al.'s port),
        # which gave a new waste cell on almost every step.
        if self.rng.random() >= self.current_waste_spawn_prob:
            return
        candidates = [(r, c) for (r, c) in self.river_cells if grid[r, c] != WASTE]
        grid[candidates[self.rng.integers(len(candidates))]] = WASTE

    def _spawn_apples(self, grid: np.ndarray) -> None:
        if np.isclose(self.current_apple_spawn_prob, 0.0):
            return
        occupied = {(a.row, a.col) for a in self.agents.values()}
        for (r, c) in self.apple_cells:
            if grid[r, c] == EMPTY and (r, c) not in occupied and self.rng.random() < self.current_apple_spawn_prob:
                grid[r, c] = APPLE
