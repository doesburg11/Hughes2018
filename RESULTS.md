# Results

Results of registered runs. Earlier, unregistered rounds are described in the README under ["Known gaps from the paper"](README.md#known-gaps-from-the-paper).

## Cleanup at the paper's training length: stopped early, no verdict (2026-12-17)

**Question:** does guilt (advantageous inequity aversion) make learning agents cooperate in Cleanup, as in Fig. 3A-B of Hughes et al. (2018)? Design, tests and predictions: [PREREG_CLEANUP.md](PREREG_CLEANUP.md).

**Outcome:** the user stopped the run after 1 hour and 40 minutes, when 4 of the 12 runs had trained for about 19 of 170 million steps. None of the registered tests was carried out, and neither was the halfway check. The paper's claim remains **untested** here: this is not a failed replication.

### Why it was stopped

This was a judgement made after looking at partial results, not a registered stop rule.

- The saved agents at 17 million steps were replayed. The guilt agents cleared less waste and ate fewer apples than the baseline agents (table below), while the registered test T3 needs more of both.
- After seeing this, the estimated chance of REPRODUCED was lowered from 30% to about 10%.
- A miss would not have changed what happens next, because the line was to end after this run anyway. The run needed about 42 more hours on nearly all processor cores.

### What the partial results show

Replay of the agents saved at 17 million steps, 50 episodes of 1,000 steps per run, all five agents together, averages per episode:

| Condition | Seed | Return before penalty | Apples eaten | Agents fined | Waste cleared |
|---|---|---|---|---|---|
| Baseline | 100 | -34.7 | 42.9 | 1.5 | 146.5 |
| Baseline | 200 | -11.1 | 47.0 | 1.1 | 140.0 |
| Guilt | 100 | 26.3 | 26.3 | 0.0 | 82.4 |
| Guilt | 200 | 31.4 | 31.4 | 0.0 | 83.9 |

The training logs give the return before the penalty, averaged over blocks of 2 million steps. The last block is not complete:

| Run | 0-2 | 2-4 | 4-6 | 6-8 | 8-10 | 10-12 | 12-14 | 14-16 | 16-18 | 18-19 |
|---|---|---|---|---|---|---|---|---|---|---|
| Baseline, seed 100 | -1700 | -736 | -492 | -333 | -211 | -144 | -91 | -66 | -32 | -18 |
| Baseline, seed 200 | -1042 | -496 | -345 | -228 | -159 | -131 | -87 | -49 | -21 | -4 |
| Guilt, seed 100 | -562 | -60 | 30 | 51 | 55 | 50 | 34 | 28 | 27 | 26 |
| Guilt, seed 200 | -1039 | -155 | 0 | 41 | 54 | 63 | 43 | 32 | 27 | 24 |

- Guilt had the higher return in both pairs. At 17 million steps that lead came from fines: the baseline agents still fined each other and the guilt agents did not.
- The lead was shrinking when the run was stopped.
- All four groups were far below the best scripted group (2,213 per episode, two cleaners), so none had learned to solve the game.

### What this does not show

- It does not show that guilt fails. There were two runs per condition, at about a tenth of the planned length. In the paper most of guilt's lead appears after about 80 million steps, so a later rise was still possible.
- Why the guilt agents cleaned less was not studied.

### Predictions and outcome

| | Registered | At the stop | Outcome |
|---|---|---|---|
| Passes the halfway check | 80% | about 45% | not reached |
| T1, guilt earns more | 45% | not estimated again | not tested |
| REPRODUCED | 30% | about 10% | not tested |
| Void | 3% | not estimated again | not tested |

These predictions cannot be scored. The registration put the chance that a success would help the main project (cooperation that spreads from rare, or resists defectors) at only about 5%. That was a reason to question a run of 40 hours before starting it.

### Where everything is

- **Code:** commit `42fa5ca`. **Started** 2026-12-17 15:16, **stopped** 16:55.
- **Command:** `OMP_NUM_THREADS=1 python run_cleanup_queue.py --run-dir <repo>/output/cleanup_paper_length`, from a frozen copy of that commit.
- **Output (local, not in git):** `output/cleanup_paper_length/`: training logs, `queue.log`, the agents saved at 17 million steps and the replay in `peek_17M/replay.json`.
- The same command would continue these four runs from 17 million steps. Restarting needs the user's approval, and a new registration would have to say that these results were seen.

**Line closed** (2026-12-17, the user's decision).
