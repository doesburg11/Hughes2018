"""Replay saved run_rllib_train.py policies and measure the plain collective return.

RLlib's `episode_return_mean` is computed from the reward *after* the inequity
penalty, so for every condition except `baseline` it is the collective return
minus the envy/guilt penalties. The paper, and this repo's own
hughes2018/training/loop.py, compare the plain (extrinsic) collective return.
This script reports both, so the penalised figure can be checked against the
training log. It is needed for runs from before 2026-12-17; since then
`run_rllib_train.py` also logs the plain return itself (`plain_return_mean`).

    python evaluate_plain_return.py --env harvest --episode-length 200 \\
        --name 'harvest_fullscale_{condition}_seed{seed}'

Policies act stochastically, as in training. No learning takes place.
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
from pathlib import Path

import numpy as np

CONDITIONS = ["baseline", "advantageous_only", "disadvantageous_only"]
EVAL_SEED_OFFSET = 900_000  # keeps evaluation episodes apart from the training workers' seeds


class PlainRewardRecorder:
    """Wraps a GridWorldRLlibEnv's inner env to keep each step's reward before the penalty."""

    def __init__(self, rllib_env):
        self.last: dict[str, float] = {}
        inner = rllib_env._env
        original_step = inner.step

        def step(actions):
            out = original_step(actions)
            self.last = dict(out[1])
            return out

        inner.step = step


def evaluate(job: dict) -> dict:
    import torch
    from ray.rllib.core.rl_module.rl_module import RLModule

    from run_rllib_train import ENV_FACTORIES, build_env_config, build_inequity_kwargs

    torch.set_num_threads(1)
    n, length, seed = job["episodes"], job["episode_length"], job["seed"]
    ids = [f"agent-{i}" for i in range(job["num_agents"])]
    modules_dir = Path(job["checkpoint"]) / "learner_group" / "learner" / "rl_module"
    modules = {a: RLModule.from_checkpoint(modules_dir / a) for a in ids}
    inequity = build_inequity_kwargs(job["condition"], ids, job["trace_lambda"])
    envs = [
        ENV_FACTORIES[job["env"]](
            {
                "num_agents": len(ids),
                "env_config": build_env_config(job["env"], len(ids), length),
                "inequity_kwargs": inequity,
                "observe_trace": True,
                "seed": EVAL_SEED_OFFSET + seed * 1000 + k,
            }
        )
        for k in range(n)
    ]
    recorders = [PlainRewardRecorder(e) for e in envs]
    plain, penalised = np.zeros((n, length)), np.zeros((n, length))
    obs = [e.reset()[0] for e in envs]
    torch.manual_seed(12345 + seed)
    state = {
        a: {
            k: torch.as_tensor(np.asarray(v), dtype=torch.float32).reshape(1, 1, -1).expand(n, 1, -1).clone()
            for k, v in modules[a].get_initial_state().items()
        }
        for a in ids
    }
    with torch.no_grad():
        for t in range(length):
            actions = {}
            for a in ids:
                batch = torch.as_tensor(np.stack([o[a] for o in obs]))[:, None]
                out = modules[a].forward_exploration({"obs": batch, "state_in": state[a]})
                state[a] = out["state_out"]
                actions[a] = torch.distributions.Categorical(logits=out["action_dist_inputs"][:, -1]).sample().numpy()
            for k, e in enumerate(envs):
                obs[k], rewards, _, _, _ = e.step({a: int(actions[a][k]) for a in ids})
                plain[k, t] = sum(recorders[k].last.values())
                penalised[k, t] = sum(rewards.values())
    totals = plain.sum(axis=1)
    return {
        **job,
        "plain_return": float(totals.mean()),
        "plain_return_standard_error": float(totals.std(ddof=1) / np.sqrt(n)),
        "penalised_return": float(penalised.sum(axis=1).mean()),
        # Cleanup only: the paper's contribution to the public good (Sec. A.4).
        "waste_cleared": float(np.mean([getattr(e._env, "waste_cleared", np.nan) for e in envs])),
        # Per episode, all agents together: plain return = apples_eaten - 51 * fines.
        "apples_eaten": float(np.mean([e._env.apples_eaten for e in envs])),
        "fines": float(np.mean([e._env.fines for e in envs])),
        "plain_return_by_fifth": [float(x) for x in plain.reshape(n, 5, -1).sum(axis=2).mean(axis=0)],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--env", choices=["cleanup", "harvest"], required=True)
    parser.add_argument("--name", required=True, help="Checkpoint folder name with {condition} and {seed}.")
    parser.add_argument("--checkpoint-root", default="output/rllib_checkpoints")
    parser.add_argument("--conditions", nargs="+", choices=CONDITIONS, default=CONDITIONS)
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    parser.add_argument("--episode-length", type=int, required=True, help="Must be a multiple of 5.")
    parser.add_argument("--episodes", type=int, default=200, help="Per checkpoint; at least 2.")
    parser.add_argument("--num-agents", type=int, default=5)
    parser.add_argument("--trace-lambda", type=float, default=0.95, help="As used in training.")
    parser.add_argument("--workers", type=int, default=min(9, os.cpu_count() or 1))
    parser.add_argument("--out", default=None, help="Optional JSON file for the results.")
    args = parser.parse_args()
    if args.episode_length % 5 or args.episodes < 2:
        parser.error("--episode-length must be a multiple of 5 and --episodes at least 2")

    root = Path(args.checkpoint_root).resolve()
    jobs = [
        {
            "env": args.env,
            "condition": c,
            "seed": s,
            "checkpoint": str(root / args.name.format(condition=c, seed=s)),
            "episode_length": args.episode_length,
            "episodes": args.episodes,
            "num_agents": args.num_agents,
            "trace_lambda": args.trace_lambda,
        }
        for c in args.conditions
        for s in args.seeds
    ]
    os.environ["OMP_NUM_THREADS"] = "1"
    with mp.get_context("spawn").Pool(args.workers, maxtasksperchild=1) as pool:
        results = pool.map(evaluate, jobs, chunksize=1)

    for c in args.conditions:
        rows = [r for r in results if r["condition"] == c]
        for r in rows:
            print(
                f"{c:21s} seed {r['seed']}  plain {r['plain_return']:8.1f} (s.e. {r['plain_return_standard_error']:.1f})"
                f"  penalised {r['penalised_return']:8.1f}  apples {r['apples_eaten']:7.1f}"
                f"  fines {r['fines']:6.2f}  waste cleared {r['waste_cleared']:6.1f}"
            )
        print(
            f"{c:21s} mean    plain {np.mean([r['plain_return'] for r in rows]):8.1f}"
            f"             penalised {np.mean([r['penalised_return'] for r in rows]):8.1f}"
        )
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(results, indent=1))


if __name__ == "__main__":
    main()
