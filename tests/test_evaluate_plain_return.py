"""The evaluation script must report the reward before the inequity penalty."""

import numpy as np
import pytest

pytest.importorskip("ray.rllib")

from evaluate_plain_return import PlainRewardRecorder  # noqa: E402
from hughes2018.envs.rllib_wrappers import GridWorldRLlibEnv  # noqa: E402


class _Cfg:
    view_radius = 1


class _FakeEnv:
    """Two agents; agent-0 always earns 3, agent-1 always earns 1."""

    num_actions = 2

    def __init__(self):
        self.cfg = _Cfg()
        self.agents = {"agent-0": None, "agent-1": None}

    def _obs(self):
        return {a: np.zeros((3, 3, 3), dtype=np.uint8) for a in self.agents}

    def reset(self):
        return self._obs()

    def step(self, actions):
        return self._obs(), {"agent-0": 3.0, "agent-1": 1.0}, {"__all__": False}, {}


def test_recorder_keeps_reward_before_penalty():
    kwargs = {"alpha": {"agent-0": 0.0, "agent-1": 2.0}, "beta": {"agent-0": 0.5, "agent-1": 0.0}}
    env = GridWorldRLlibEnv(_FakeEnv, inequity_kwargs=kwargs, observe_trace=True)
    recorder = PlainRewardRecorder(env)
    env.reset()
    _, rewards, _, _, _ = env.step({"agent-0": 0, "agent-1": 0})
    assert recorder.last == {"agent-0": 3.0, "agent-1": 1.0}
    # First step: the trace gap is 2, so guilt costs 0.5 * 2 and envy 2 * 2.
    assert rewards == pytest.approx({"agent-0": 2.0, "agent-1": -3.0})


def test_recorder_equals_reward_without_penalty():
    env = GridWorldRLlibEnv(_FakeEnv, inequity_kwargs=None, observe_trace=True)
    recorder = PlainRewardRecorder(env)
    env.reset()
    _, rewards, _, _, _ = env.step({"agent-0": 0, "agent-1": 0})
    assert rewards == recorder.last
