"""
Memory-efficient replay buffer for frame-stacked observations.

The old buffer stored every (state, next_state) pair as two full
84x84x4 stacks: ~56 KB per transition, so 75k transitions needed ~4.2 GB
of RAM. Consecutive stacks share 3 of their 4 frames, so this buffer
stores each frame once (~7 KB per transition, ~0.5 GB for 75k) and
rebuilds the stacks when sampling.

Usage (must mirror the environment's own frame stacking):

    obs, info = env.reset()
    buffer.start_episode(obs)
    ...
    next_obs, reward, terminated, truncated, info = env.step(a)
    buffer.push(a, reward, next_obs, terminated)

`done` passed to push() should be `terminated` only. A time-limit
truncation is not a real terminal state, so the agent must still
bootstrap from it.
"""

import numpy as np


class FrameReplayBuffer:
    def __init__(self, capacity=75_000, frame_shape=(84, 84), stack=4, seed=None):
        self.capacity = capacity
        self.stack = stack
        self.frames = np.zeros((capacity, *frame_shape), dtype=np.uint8)
        self.actions = np.zeros(capacity, dtype=np.int64)
        self.rewards = np.zeros(capacity, dtype=np.float32)
        self.dones = np.zeros(capacity, dtype=np.float32)
        # first[i]: entry i is the reset frame of an episode
        self.first = np.zeros(capacity, dtype=bool)
        # has_transition[i]: entry i is the newest frame of a next_state,
        # and actions/rewards/dones[i] describe the transition into it
        self.has_transition = np.zeros(capacity, dtype=bool)
        self.pos = 0
        self.size = 0
        self.n_transitions = 0
        self.rng = np.random.default_rng(seed)

    # ------------------------------------------------------------------ write
    def _write(self, frame, first, has_transition, action=0, reward=0.0, done=0.0):
        i = self.pos
        if self.has_transition[i]:
            self.n_transitions -= 1  # overwriting an old transition
        self.frames[i] = frame
        self.first[i] = first
        self.has_transition[i] = has_transition
        self.actions[i] = action
        self.rewards[i] = reward
        self.dones[i] = done
        if has_transition:
            self.n_transitions += 1
        self.pos = (self.pos + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def start_episode(self, obs):
        """Call right after env.reset() with the reset observation."""
        self._write(obs[..., -1], first=True, has_transition=False)

    def push(self, action, reward, next_obs, done):
        """Store one transition. `next_obs` is the stacked observation."""
        self._write(next_obs[..., -1], first=False, has_transition=True,
                    action=action, reward=reward, done=float(done))

    # ------------------------------------------------------------------- read
    def _stack_ending_at(self, j):
        out = np.empty((*self.frames.shape[1:], self.stack), dtype=np.uint8)
        idx = j
        for n in range(self.stack):
            out[..., self.stack - 1 - n] = self.frames[idx]
            if self.first[idx]:
                # Episode start: env pads by repeating the reset frame
                for m in range(n + 1, self.stack):
                    out[..., self.stack - 1 - m] = self.frames[idx]
                break
            idx = (idx - 1) % self.capacity
        return out

    def _is_valid(self, i):
        if not self.has_transition[i]:
            return False
        if self.size == self.capacity:
            # entries i-stack .. i must not have been overwritten
            age = (i - self.pos) % self.capacity  # 0 = oldest entry
            if age < self.stack:
                return False
        return True

    def sample(self, batch_size):
        idxs = []
        while len(idxs) < batch_size:
            i = int(self.rng.integers(0, self.size))
            if self._is_valid(i):
                idxs.append(i)
        states = np.stack([self._stack_ending_at((i - 1) % self.capacity) for i in idxs])
        next_states = np.stack([self._stack_ending_at(i) for i in idxs])
        idxs = np.asarray(idxs)
        return (states, self.actions[idxs], self.rewards[idxs],
                next_states, self.dones[idxs])

    def __len__(self):
        return self.n_transitions
