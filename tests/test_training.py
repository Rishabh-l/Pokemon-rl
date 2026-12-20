"""
Tests that run without the ROM: a fake environment mimics PokemonRedEnv's
frame stacking, episode limits and smart-unstick action override.

    pytest -q
"""

import os
import sys
from collections import deque

import numpy as np
import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import train_dqn  # noqa: E402
from replay_buffer import FrameReplayBuffer  # noqa: E402
from model import DoubleDQN  # noqa: E402


class FakeEnv:
    """Same observation/stacking contract as PokemonRedEnv, random frames."""

    def __init__(self, max_steps=20, stack=4, seed=0, override_every=0, **_):
        self.max_steps = max_steps
        self.stack = stack
        self.rng = np.random.default_rng(seed)
        self.buf = deque(maxlen=stack)
        self.override_every = override_every
        self.t = 0

        class _Space:
            n = 7
            def sample(s):  # noqa: N805
                return int(self.rng.integers(0, 7))
        self.action_space = _Space()

        class _Screen:
            image = None
        class _PyBoy:
            screen = _Screen()
        self.pyboy = _PyBoy()

    def _frame(self):
        return self.rng.integers(0, 256, (84, 84), dtype=np.uint8)

    def _obs(self):
        while len(self.buf) < self.stack:
            self.buf.append(self.buf[-1] if self.buf else self._frame())
        return np.stack(list(self.buf), axis=-1)

    def _info(self, action=-1):
        return dict(unique_coords=1, max_level=6, badges=0, map_id=0,
                    player_x=0, player_y=0, xp=0, avg_revisits=1.0,
                    furthest_north=-1, action=action)

    def reset(self, seed=None, options=None):
        self.buf.clear()
        self.t = 0
        return self._obs(), self._info()

    def step(self, action):
        self.t += 1
        executed = action
        if self.override_every and self.t % self.override_every == 0:
            executed = (action + 1) % 7  # pretend smart-unstick kicked in
        self.buf.append(self._frame())
        trunc = self.t >= self.max_steps
        return self._obs(), float(executed), False, trunc, self._info(executed)

    def close(self):
        pass


def _fill(buffer, env, n_steps, naive, slot_map=None):
    obs, _ = env.reset()
    buffer.start_episode(obs)
    for _ in range(n_steps):
        a = env.action_space.sample()
        nxt, r, term, trunc, info = env.step(a)
        if slot_map is not None:
            slot_map[buffer.pos] = len(naive)  # slot this transition lands in
        buffer.push(info["action"], r, nxt, term)
        naive.append((obs.copy(), info["action"], r, nxt.copy(), float(term)))
        obs = nxt
        if term or trunc:
            obs, _ = env.reset()
            buffer.start_episode(obs)


@pytest.mark.parametrize("capacity,steps", [(500, 300), (97, 400)])  # no wrap / wrap
def test_frame_buffer_rebuilds_exact_stacks(capacity, steps):
    env = FakeEnv(max_steps=13, seed=1)
    buf = FrameReplayBuffer(capacity, seed=0)
    naive, slot_map = [], {}
    _fill(buf, env, steps, naive, slot_map)
    # reset entries overwrite slots too
    for i in range(buf.size):
        if not buf.has_transition[i]:
            slot_map.pop(i, None)

    checked = 0
    for i in range(buf.size):
        if not buf._is_valid(i):
            continue
        s, a, r, ns, d = naive[slot_map[i]]
        assert np.array_equal(buf._stack_ending_at((i - 1) % capacity), s)
        assert np.array_equal(buf._stack_ending_at(i), ns)
        assert buf.actions[i] == a and buf.rewards[i] == r and buf.dones[i] == d
        checked += 1
    assert checked > 0


def test_sample_shapes_and_memory():
    env = FakeEnv(max_steps=50)
    buf = FrameReplayBuffer(1000, seed=0)
    _fill(buf, env, 200, [])
    s, a, r, ns, d = buf.sample(32)
    assert s.shape == ns.shape == (32, 84, 84, 4) and s.dtype == np.uint8
    assert a.shape == r.shape == d.shape == (32,)
    # ~7 KB per transition instead of ~56 KB
    assert buf.frames.nbytes / buf.capacity == 84 * 84


def test_truncation_is_not_terminal():
    env = FakeEnv(max_steps=5)
    buf = FrameReplayBuffer(100, seed=0)
    _fill(buf, env, 30, [])
    assert buf.dones[buf.has_transition].sum() == 0


def test_executed_action_is_stored():
    env = FakeEnv(max_steps=1000, override_every=3)
    buf = FrameReplayBuffer(100, seed=0)
    naive = []
    _fill(buf, env, 30, naive)
    # FakeEnv returns reward == executed action, so they must match
    idx = np.where(buf.has_transition)[0]
    assert np.all(buf.actions[idx] == buf.rewards[idx])


def test_old_checkpoint_keys_still_load():
    m = DoubleDQN()
    keys = set(m.state_dict())
    assert "conv.0.weight" in keys and "value_stream.0.weight" in keys
    assert "advantage_stream.2.bias" in keys


def test_train_loop_smoke(tmp_path, monkeypatch):
    monkeypatch.setattr(train_dqn, "PokemonRedEnv", lambda **kw: FakeEnv(max_steps=kw["max_steps"]))
    monkeypatch.setattr(train_dqn.DQNAgent.__init__, "__defaults__",
                        (7, 4, 5e-5, 0.99, 8, 75_000, 0.5, 0.05, 30_000, 1500, 16, 4, None, None))
    train_dqn.train(num_episodes=3, max_steps_per_episode=40, save_every=2,
                    checkpoint_dir=str(tmp_path / "ck"), resume=False, fresh=True,
                    buffer_size=500, seed=0, device="cpu", screenshots=False)
    ck = tmp_path / "ck"
    assert (ck / "dqn_ep2.pt").exists() and (ck / "dqn_final.pt").exists()
    rows = (ck / "training_log.csv").read_text().strip().splitlines()
    assert len(rows) == 4  # header + 3 episodes

    saved = torch.load(ck / "dqn_best.pt", weights_only=False)
    assert saved["best_reward"] is not None

    # Resume continues from the right episode and keeps the best score
    train_dqn.train(num_episodes=4, max_steps_per_episode=40, save_every=2,
                    checkpoint_dir=str(tmp_path / "ck"), resume=True,
                    buffer_size=500, seed=0, device="cpu", screenshots=False)
    rows = (ck / "training_log.csv").read_text().strip().splitlines()
    assert len(rows) == 5
