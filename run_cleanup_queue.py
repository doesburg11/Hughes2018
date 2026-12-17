"""Queue for the registered long Cleanup run (PREREG_CLEANUP.md).

Trains all runs to the halfway point, makes the registered halfway check, and
only then trains them to the full length, replays the final policies and runs
the registered tests. Safe to start again after a crash or reboot: finished
work is skipped and every run continues from its newest checkpoint.

    python run_cleanup_queue.py --run-dir /absolute/path/output/cleanup_paper_length
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import threading
import time
from pathlib import Path

from analyze_cleanup_run import ARMS, SEEDS, STOP_EXIT_CODE, read_curve

HERE = Path(__file__).resolve().parent
AGENT_SUMMED, HALFWAY, FULL = 34_000_000, 85_000_000, 170_000_000
SEEDS_AT_ONCE = 2  # times two arms = four runs side by side
MAX_TRIES_WITHOUT_PROGRESS = 2


def say(run_dir: Path, text: str) -> None:
    line = f"{time.strftime('%Y-%m-%d %H:%M:%S')}  {text}"
    print(line, flush=True)
    with open(run_dir / "queue.log", "a") as f:
        f.write(line + "\n")


def newest_step(run_dir: Path, tag: str) -> int:
    return max((int(p.name[6:]) for p in (run_dir / tag).glob("steps_*")), default=0)


def train(run_dir: Path, arm: str, seed: int, target: int, failed: list[str], stop: threading.Event) -> None:
    tag = f"{arm}_seed{seed}"
    command = [
        sys.executable, "run_rllib_train.py", "--env", "cleanup", "--algorithm", "IMPALA",
        "--condition", arm, "--seed", str(seed), "--episode-length", "1000",
        "--num-env-runners", "6", "--num-envs-per-env-runner", "8",
        "--total-steps", str(target), "--checkpoint-every", "17000000",
        "--checkpoint-dir", str(run_dir / tag),
    ]  # fmt: skip
    without_progress = 0
    while newest_step(run_dir, tag) < target:
        if stop.is_set():
            return
        before = newest_step(run_dir, tag)
        say(run_dir, f"START {tag} from {before:,} to {target:,}")
        with open(run_dir / f"{tag}.log", "a") as log:
            code = subprocess.run(command, cwd=HERE, stdout=log, stderr=subprocess.STDOUT).returncode
        after = newest_step(run_dir, tag)
        say(run_dir, f"END   {tag} exit {code} at {after:,}")
        without_progress = 0 if after > before else without_progress + 1
        if without_progress >= MAX_TRIES_WITHOUT_PROGRESS:
            failed.append(tag)
            stop.set()  # no new starts; runs under way finish


def train_all(run_dir: Path, target: int) -> None:
    for i in range(0, len(SEEDS), SEEDS_AT_ONCE):
        failed: list[str] = []
        stop = threading.Event()
        threads = []
        for seed in SEEDS[i : i + SEEDS_AT_ONCE]:
            for arm in ARMS:
                threads.append(threading.Thread(target=train, args=(run_dir, arm, seed, target, failed, stop)))
                threads[-1].start()
                time.sleep(10)  # let one Ray cluster settle before the next
        for t in threads:
            t.join()
        if failed:
            say(run_dir, f"QUEUE STOPPED, no progress in: {', '.join(failed)}")
            sys.exit(1)


def analyse(run_dir: Path, check: str, at: int) -> int:
    out = subprocess.run(
        [sys.executable, "analyze_cleanup_run.py", check, "--run-dir", str(run_dir), "--at", str(at)],
        cwd=HERE, capture_output=True, text=True,
    )  # fmt: skip
    (run_dir / f"analysis_{check}.txt").write_text(out.stdout + out.stderr)
    say(run_dir, f"ANALYSIS {check} at {at:,}: exit {out.returncode}\n{out.stdout}{out.stderr}")
    return out.returncode


def replay(run_dir: Path) -> None:
    final = run_dir / "final"
    final.mkdir(exist_ok=True)
    for arm in ARMS:
        for seed in SEEDS:
            tag = f"{arm}_seed{seed}"
            link = final / tag
            link.unlink(missing_ok=True)
            link.symlink_to(run_dir / tag / f"steps_{newest_step(run_dir, tag):09d}")
    subprocess.run(
        [
            sys.executable, "evaluate_plain_return.py", "--env", "cleanup", "--episode-length", "1000",
            "--episodes", "200", "--conditions", *ARMS, "--seeds", *map(str, SEEDS),
            "--checkpoint-root", str(final), "--name", "{condition}_seed{seed}",
            "--workers", "6", "--out", str(run_dir / "replay.json"),
        ],
        cwd=HERE, check=True,
    )  # fmt: skip


def status(run_dir: Path) -> None:
    for seed in SEEDS:
        for arm in ARMS:
            log = run_dir / f"{arm}_seed{seed}.log"
            curve = read_curve(log) if log.exists() else []
            if len(curve):
                print(f"{arm:18s} seed {seed}  trained {curve[-1][0] / 1e6:6.1f}M  last plain return {curve[-5:, 1]}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--status", action="store_true", help="Only print how far each run is.")
    args = parser.parse_args()
    run_dir = args.run_dir.resolve()
    if args.status:
        return status(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)

    train_all(run_dir, HALFWAY)
    analyse(run_dir, "scores", AGENT_SUMMED)
    code = analyse(run_dir, "halfway", HALFWAY)
    if code == STOP_EXIT_CODE:
        return say(run_dir, "DONE: stopped at the halfway check")
    if code != 0:
        sys.exit(code)
    train_all(run_dir, FULL)
    replay(run_dir)
    if analyse(run_dir, "final", FULL) != 0:
        sys.exit(1)
    say(run_dir, "DONE")


if __name__ == "__main__":
    main()
