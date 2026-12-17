"""Registered analysis of the long Cleanup run (PREREG_CLEANUP.md).

    python analyze_cleanup_run.py scores  --run-dir output/cleanup_paper_length --at 34_000_000    # no verdict
    python analyze_cleanup_run.py halfway --run-dir output/cleanup_paper_length --at 85_000_000    # stop rule
    python analyze_cleanup_run.py final   --run-dir output/cleanup_paper_length --at 170_000_000   # T1-T3

`halfway` exits with code 3 when the registered stop rule applies, so that the
queue does not start the second half. `final` also needs `replay.json`.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
from itertools import combinations
from pathlib import Path

import numpy as np

SEEDS = (100, 200, 300, 400, 500, 600)
ARMS = ("baseline", "advantageous_only")
WINDOW = 0.10  # a run's score: mean over the last 10% of the trained steps up to --at
ITERATION = re.compile(r"^iter .*?trained=([0-9.]+)\s+plain_return_mean=(\S+)")
START = "=== Training"
RESUMED = re.compile(r"^Resumed from .*steps_(\d+)")
STOP_EXIT_CODE = 3


def read_curve(log: Path) -> np.ndarray:
    """Rows of (trained steps, plain return).

    A restart continues from a checkpoint, so whatever the crashed process did
    after that checkpoint is dropped.
    """
    rows: list[tuple[float, float]] = []
    continues_at = 0
    for line in log.read_text().splitlines():
        if line.startswith(START):
            continues_at = 0  # unless the next line names a checkpoint
        elif m := RESUMED.match(line):
            continues_at = int(m[1])
        elif m := ITERATION.match(line):
            if continues_at is not None:
                rows = [r for r in rows if r[0] <= continues_at]
                continues_at = None
            rows.append((float(m[1]), float(m[2]) if m[2] != "None" else math.nan))
    return np.array(rows).reshape(-1, 2)


def score(curve: np.ndarray, at: float) -> float:
    """Mean plain return over the window that ends at `at`; iterations without a finished episode are skipped."""
    if len(curve) == 0 or curve[-1, 0] < at:
        return math.nan
    inside = (curve[:, 0] > at * (1 - WINDOW)) & (curve[:, 0] <= at)
    return float(np.nanmean(curve[inside, 1]))


def mann_whitney_p(higher: list[float], lower: list[float]) -> float:
    """Exact one-sided p that `higher` is not larger, by listing every split of the pooled values."""

    def u(a, b):
        return sum((x > y) + 0.5 * (x == y) for x in a for y in b)

    pooled, n = [*higher, *lower], len(higher)
    observed = u(higher, lower)
    splits = list(combinations(range(len(pooled)), n))
    extreme = sum(
        u([pooled[i] for i in s], [pooled[i] for i in range(len(pooled)) if i not in s]) >= observed for s in splits
    )
    return extreme / len(splits)


def passes_size_bar(guilt: float, base: float) -> bool:
    """T2. The bar of 50 matters when the baseline is negative: losing less is not cooperation."""
    return guilt >= 50 and guilt >= 2 * base and guilt - base >= 50


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("check", choices=["scores", "halfway", "final"])
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--at", type=int, required=True)
    args = parser.parse_args()

    scores = {a: [score(read_curve(args.run_dir / f"{a}_seed{s}.log"), args.at) for s in SEEDS] for a in ARMS}
    for arm in ARMS:
        print(f"{arm:18s} {' '.join(f'{x:8.1f}' for x in scores[arm])}   mean {np.mean(scores[arm]):8.1f}")
    if any(math.isnan(x) for arm in ARMS for x in scores[arm]):
        sys.exit("INCOMPLETE: a run has no score at this point; no check made")
    if args.check == "scores":
        return
    base, guilt = np.mean(scores["baseline"]), np.mean(scores["advantageous_only"])

    if args.check == "halfway":
        stop = guilt <= base
        print(f"HALFWAY: {'STOP (guilt not ahead on average)' if stop else 'CONTINUE'}")
        sys.exit(STOP_EXIT_CODE if stop else 0)

    p_return = mann_whitney_p(scores["advantageous_only"], scores["baseline"])
    replay = json.loads((args.run_dir / "replay.json").read_text())
    by_run = {(r["condition"], r["seed"]): r for r in replay}
    assert len(replay) == len(by_run) == len(ARMS) * len(SEEDS)
    replayed = {
        m: {a: [by_run[a, s][m] for s in SEEDS] for a in ARMS}
        for m in ("waste_cleared", "apples_eaten", "fines", "plain_return", "penalised_return")
    }
    for measure, values in replayed.items():
        for arm in ARMS:
            print(f"{measure:17s}{arm:18s} {' '.join(f'{x:8.1f}' for x in values[arm])}   mean {np.mean(values[arm]):8.1f}")
    p_waste, p_apples = (
        mann_whitney_p(replayed[m]["advantageous_only"], replayed[m]["baseline"])
        for m in ("waste_cleared", "apples_eaten")
    )
    void = base >= 1100
    t1 = p_return <= 0.05
    t2 = passes_size_bar(guilt, base)
    t3 = p_waste <= 0.05 and p_apples <= 0.05
    print(f"VALID  baseline does not solve the game itself: mean {base:.1f} < 1100: {not void}")
    print(f"T1     guilt earns more: exact one-sided p = {p_return:.4f} <= 0.05: {t1}")
    print(f"T2     and enough to matter: at least 50, twice the baseline and 50 more: {t2}")
    print(
        f"T3     guilt cleans more (p = {p_waste:.4f}) and eats more apples (p = {p_apples:.4f}), "
        f"both <= 0.05: {t3}"
    )
    print("VERDICT:", "VOID" if void else "REPRODUCED" if t1 and t2 and t3 else "NOT REPRODUCED")


if __name__ == "__main__":
    main()
