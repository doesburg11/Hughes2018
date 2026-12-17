# Pre-registration: Cleanup at the paper's training length

Written 2026-12-17, before any run below was started. Approved by the user the same day.

**Status (added 2026-12-17, after the start):** stopped early by the user at about 19 of 170 million steps, before the halfway check; no test was carried out. See [RESULTS.md](RESULTS.md). The text below is unchanged.

## Question

Does guilt (advantageous inequity aversion) make a group of learning agents cooperate in Cleanup, as Hughes et al. (2018) report in Fig. 3A-B? Earlier runs here could not answer this: they had about 4.3 million steps where the paper has about 170 million.

This tests a published claim about learning. Nothing evolves here, so no outcome shows that cooperation can spread from rare or resist invading defectors.

## What was wrong before, and is corrected for this run

Checking the design against the paper turned up five more differences. All earlier Cleanup runs had them.

| | Paper | Earlier runs | This run |
|---|---|---|---|
| Guilt weight β | 0.05 (Sec. 3.1) | 0.010 to 0.012 | 0.05 |
| New waste | on half of the steps (Sec. A.3) | on almost every step | on half of the steps |
| Beam that hits nobody | free (Sec. A.3) | costs 1 | free |
| Map | Fig. 1A | own map: river and orchard 12 cells apart, agents see 7 cells | Fig. 1A, with details from Vinitsky et al.'s port |
| Clean river cells at the start | shown as river | shown as empty floor | shown as river |

DeepMind's own later Cleanup code (dmlab2d) agrees with the paper on the waste rate and the free miss. Because several things changed at once, this run is not comparable with the earlier ones. Only the two conditions within it are compared.

## Is the game a dilemma that can be solved?

Scripted agents, no learning (`check_cleanup_scripted.py`, 20 episodes each):

| Cleaners (of 5) | Group return | Per cleaner | Per forager |
|---|---|---|---|
| 0 | 0 | - | 0 |
| 1 | 1602 | 0 | 400 |
| 2 | 2213 | 0 | 738 |
| 3 | 1636 | 0 | 818 |
| 4 | 882 | 0 | 882 |
| 5 | 0 | 0 | - |

With these agents the group does best with two cleaners, and a forager always earns more than a cleaner.

## Design

- **Conditions:** `baseline` (no inequity aversion) and `advantageous_only` (guilt, β = 0.05, α = 0, all five agents).
- **Seeds:** 100, 200, 300, 400, 500 and 600 in each condition, 12 runs. Network weights start at random in every run and are not set by the seed, so a run cannot be repeated exactly.
- **Length:** 170 million environment steps per run that the learner has trained on. The paper says "agent steps". If it adds up its five agents, its runs had 34 million environment steps, and this run passes that point on the way.
- **Episodes:** 1,000 steps, as in the paper.
- **Training:** `run_rllib_train.py`, IMPALA, 6 env-runners with 8 environments each, learning rate 1e-4, entropy coefficient 0.01, discount 0.99, trace decay λ = 0.95, other settings as in the script.
- **Order:** four runs at a time, two seeds in both conditions, so both conditions share the same machine load. All runs go to 85 million steps first, then the halfway check, then all to 170 million.
- **Code:** a frozen copy of the commit named in the results, so that later edits cannot reach the runs.

## Measures

- **Score of a run:** the mean of `plain_return_mean` (collective return *before* the guilt penalty) over the last 10% of its steps.
- **Cleaning and apples:** waste cells cleared and apples eaten per episode, all agents together, from replaying each final policy for 200 episodes. Waste cleared is the paper's contribution to the public good (Fig. 3B); apples are what that good yields. The score mixes apples with fines: it equals apples eaten minus 51 for every agent fined.

## Tests

Run by `analyze_cleanup_run.py`.

- **Validity:** if the baseline's mean score is 1,100 or more (half of the best scripted group), the learners solve the game without guilt and the comparison is **void**.
- **T1, guilt earns more:** exact one-sided Mann-Whitney test on the six scores per condition, p ≤ 0.05.
- **T2, enough to matter:** guilt's mean score is at least 50, at least twice the baseline's, and at least 50 higher. (In the paper it ends about six times as high.) The first bar counts when the baseline is below zero: only losing less is not cooperation.
- **T3, with more cleaning and more apples:** guilt clears more waste *and* eats more apples, each by an exact one-sided Mann-Whitney test, p ≤ 0.05. Needed because in a pilot guilt earned more only by causing fewer fines.

**REPRODUCED** if T1, T2 and T3 all pass. Otherwise **NOT REPRODUCED**. If T1 and T2 pass without T3, the results say so: a higher return, but not shown to go with more cooperation.

## Halfway check and stop rules

- **Halfway (85 million steps, all 12 runs):** stop for good if guilt's mean score is not above the baseline's. The paper has guilt at about three times the baseline by then, so a pass at the end would be unlikely.
- **Failure:** a run that crashes continues from its newest checkpoint. What it did after that checkpoint does not count. If it twice makes no progress, the queue stops.
- **Hard stop:** after this run the line ends, whatever the outcome. More needs the user's approval.

## Also reported, without a verdict

- The same scores at 34 million steps, the paper's length if it adds up its agents.
- Fines and the return after the penalty, from the replays.
- How many guilt runs take off, since the paper's own runs vary widely.

## What a result would and would not show

- **T3 shows that more cleaning goes with more apples, not that it causes them.** In this game apples only grow when the river is clean enough, so that is the likely link, but no run here blocks it.
- **The two conditions differ in two things.** Guilty agents pay the penalty and also see everyone's smoothed rewards; the baseline sees zeros there. The paper gives its inequity-averse agents the same extra information. A pass would not say which of the two matters.
- **Remaining differences from the paper:** IMPALA instead of A3C, a network without a convolutional layer, and values the paper does not state (λ, learning rate, entropy). With λ = 0.95 an apple eaten alone costs about 0.84 in guilt; another λ would change that. So a miss would mean "not reproduced in this rebuild", not "the paper is wrong".

## Pilot

Two runs (seed 900, one per condition, about 5 million trained steps) tested the code, restarting after a kill, and speed. They were looked at. Replayed: guilt 33 and baseline -390 per episode, with about the same number of apples (56 and 59) and of cleared waste cells (182 and 180). The difference was fines (0.5 against 8.8). This led to T3. The pilot's seed is not used in the tests.

Two rehearsals then tested the whole queue in small: all 12 runs to 0.25 million steps, and seeds 100 and 200 to 1.4 million, with one run killed on purpose. They were looked at too. In the second, guilt stood at -327 and the baseline at -1,004, again only through fewer fines (6.5 against 19.6): the baseline ate more apples and cleared more waste. No test, bar or setting was changed after seeing this. The registered runs start again from zero with new random networks.

## Predictions

| | Chance |
|---|---|
| Passes the halfway check | 80% |
| T1 passes | 45% |
| REPRODUCED (T1, T2 and T3) | 30% |
| Void | 3% |

Basis: the paper reports a large effect, and the settings it states are now followed. Against it: the different learning algorithm, the unknown λ, and the paper's own wide spread between runs. If reproduced, the chance that this moves the main project closer to its goal (cooperation that spreads from rare, or that resists defectors, in PredPreyGrass) is about 5%, because nothing evolves here.

Expected duration: about 40 hours (12 runs of 170 million steps at about 14,100 trained steps per second in total).
