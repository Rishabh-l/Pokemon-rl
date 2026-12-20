"""
Pokemon Red Gym Environment v6
===============================
Anti-backtracking without penalties.

Key ideas:
1. Heat map: each tile has a "visit count". Reward for a tile decays
   with visits: reward = 1.0 / visit_count. First visit = 1.0,
   second visit = 0.5, third = 0.33, etc. Never negative.
2. Momentum bonus: +0.1 for moving in the same direction as last step.
   Encourages straight-line walking instead of zigzagging.
3. Progress bonus: +0.5 for reaching a new "furthest north" point
   (lowest Y on Route 1 = closer to Viridian City).
4. Reward clipping: all rewards clipped to [-1, 5] for stable Q-values.
5. All v5 features: frame stacking, smart unstick, battle/level/badge rewards.
"""

import gymnasium as gym
from gymnasium import spaces
import numpy as np
from pyboy import PyBoy
from pyboy.utils import WindowEvent
from PIL import Image
import random as pyrandom
from collections import deque, defaultdict


ACTIONS = [
    WindowEvent.PRESS_ARROW_UP,
    WindowEvent.PRESS_ARROW_DOWN,
    WindowEvent.PRESS_ARROW_LEFT,
    WindowEvent.PRESS_ARROW_RIGHT,
    WindowEvent.PRESS_BUTTON_A,
    WindowEvent.PRESS_BUTTON_B,
    WindowEvent.PRESS_BUTTON_START,
]

RELEASE_ACTIONS = [
    WindowEvent.RELEASE_ARROW_UP,
    WindowEvent.RELEASE_ARROW_DOWN,
    WindowEvent.RELEASE_ARROW_LEFT,
    WindowEvent.RELEASE_ARROW_RIGHT,
    WindowEvent.RELEASE_BUTTON_A,
    WindowEvent.RELEASE_BUTTON_B,
    WindowEvent.RELEASE_BUTTON_START,
]

ADDR_PLAYER_X = 0xD362
ADDR_PLAYER_Y = 0xD361
ADDR_MAP_ID = 0xD35E
ADDR_PARTY_SIZE = 0xD163
ADDR_PARTY_LEVEL = [0xD18C, 0xD1B8, 0xD1E4, 0xD210, 0xD23C, 0xD268]
ADDR_BADGE_COUNT = 0xD356
ADDR_HP = 0xD16C
ADDR_MAX_HP = 0xD18D
ADDR_TOTAL_XP = [0xD179, 0xD17A, 0xD17B]


class PokemonRedEnv(gym.Env):
    metadata = {"render_modes": ["human", "rgb_array"]}

    def __init__(
        self,
        rom_path="pokemon_red.gb",
        state_path="starter_pokemon.state",
        headless=True,
        max_steps=8192,
        frames_per_step=24,
        render_mode=None,
        frame_stack=4,
    ):
        super().__init__()

        self.rom_path = rom_path
        self.state_path = state_path
        self.headless = headless
        self.max_steps = max_steps
        self.frames_per_step = frames_per_step
        self.render_mode = render_mode
        self.frame_stack = frame_stack

        self.observation_space = spaces.Box(
            low=0, high=255, shape=(84, 84, frame_stack), dtype=np.uint8
        )
        self.action_space = spaces.Discrete(7)

        window_type = "null" if headless else "SDL2"
        self.pyboy = PyBoy(rom_path, window=window_type)
        self.pyboy.set_emulation_speed(0)

        self._load_state()

        self.frame_buffer = deque(maxlen=frame_stack)

        # Tracking
        self.visit_counts = defaultdict(int)  # heat map: (map,x,y) -> count
        self.step_count = 0
        self.total_reward = 0
        self.initial_level = self._get_party_max_level()
        self.initial_badges = self._count_badges()

        # Smart unstick
        self.last_position = None
        self.stuck_counter = 0
        self.STUCK_THRESHOLD = 15
        self.unstick_mode = False
        self.unstick_steps_left = 0
        self.unstick_action = 0

        # XP tracking
        self.last_xp = self._get_total_xp()
        self.start_pos = self._get_position()

        # Momentum tracking
        self.last_action = -1
        self.last_executed_action = -1

        # Progress tracking (furthest north on Route 1)
        self.min_y_on_route1 = 999
        self.max_unique_tiles = 0

    def _load_state(self):
        with open(self.state_path, "rb") as f:
            self.pyboy.load_state(f)
        for _ in range(10):
            self.pyboy.tick()

    def _get_single_frame(self):
        screen = self.pyboy.screen.image
        screen = screen.convert("L")
        screen = screen.resize((84, 84), Image.BILINEAR)
        return np.array(screen, dtype=np.uint8)

    def _get_stacked_obs(self):
        while len(self.frame_buffer) < self.frame_stack:
            self.frame_buffer.append(self._get_single_frame())
        return np.stack(list(self.frame_buffer), axis=-1)

    def _get_position(self):
        map_id = self.pyboy.memory[ADDR_MAP_ID]
        x = self.pyboy.memory[ADDR_PLAYER_X]
        y = self.pyboy.memory[ADDR_PLAYER_Y]
        return (map_id, x, y)

    def _get_party_max_level(self):
        party_size = self.pyboy.memory[ADDR_PARTY_SIZE]
        if party_size == 0:
            return 0
        max_level = 0
        for i in range(min(party_size, 6)):
            level = self.pyboy.memory[ADDR_PARTY_LEVEL[i]]
            max_level = max(max_level, level)
        return max_level

    def _count_badges(self):
        badge_byte = self.pyboy.memory[ADDR_BADGE_COUNT]
        return bin(badge_byte).count("1")

    def _get_total_xp(self):
        return (self.pyboy.memory[ADDR_TOTAL_XP[0]] << 16 |
                self.pyboy.memory[ADDR_TOTAL_XP[1]] << 8 |
                self.pyboy.memory[ADDR_TOTAL_XP[2]])

    def _calculate_reward(self, action):
        """
        Reward system:
        - Tile discovery with decay: 1.0 / (1 + visit_count)
        - New-tile milestone: +2.0 every 10 unique tiles
        - Level up: +5.0 per level
        - Badge: +5.0
        - XP gained (battle win): +2.0
        - Momentum: +0.1 for same direction as last step
        - Progress: +0.5 for new furthest-north on Route 1
        - Different map bonus: +0.02/step
        
        All rewards clipped to [-1, 5] for stable training.
        """
        reward = 0.0
        pos = self._get_position()

        # === Tile reward with heat map decay ===
        self.visit_counts[pos] += 1
        count = self.visit_counts[pos]
        tile_reward = 1.0 / count  # 1st=1.0, 2nd=0.5, 3rd=0.33, 10th=0.1
        reward += tile_reward

        # Track unique tiles for info
        unique_tiles = len(self.visit_counts)
        if unique_tiles > self.max_unique_tiles:
            self.max_unique_tiles = unique_tiles
            # Milestone bonus every 10 new tiles
            if self.max_unique_tiles % 10 == 0:
                reward += 2.0

        # === Level up: +5.0 ===
        current_max_level = self._get_party_max_level()
        level_diff = current_max_level - self.initial_level
        if level_diff > 0:
            reward += level_diff * 5.0
            self.initial_level = current_max_level

        # === Badge: +5.0 (clipped from 50) ===
        current_badges = self._count_badges()
        badge_diff = current_badges - self.initial_badges
        if badge_diff > 0:
            reward += 5.0  # Reduced from 50 to keep rewards in range
            self.initial_badges = current_badges

        # === Battle win: +2.0 ===
        current_xp = self._get_total_xp()
        if current_xp > self.last_xp:
            reward += 2.0
        self.last_xp = current_xp

        # === Momentum bonus: +0.1 for same direction ===
        if action in [0, 1, 2, 3] and action == self.last_action:
            reward += 0.1

        # === Progress bonus: furthest north on Route 1 ===
        if pos[0] == 12:  # Map 12 = Route 1
            if pos[2] < self.min_y_on_route1:
                reward += 0.5  # Reward for pushing further north
                self.min_y_on_route1 = pos[2]

        # === Different map bonus ===
        if pos[0] != self.start_pos[0]:
            reward += 0.02

        # === Clip reward for stable Q-values ===
        reward = np.clip(reward, -1.0, 5.0)

        self.last_action = action
        return reward

    def _smart_unstick(self, action):
        pos = self._get_position()

        if self.unstick_mode:
            self.unstick_steps_left -= 1
            action = self.unstick_action
            if self.unstick_steps_left <= 0:
                self.unstick_mode = False
            if pos != self.last_position:
                self.unstick_mode = False
                self.stuck_counter = 0
            return action

        if pos == self.last_position:
            self.stuck_counter += 1
            if self.stuck_counter >= self.STUCK_THRESHOLD:
                directions = [0, 1, 2, 3]
                if action in directions:
                    directions.remove(action)
                self.unstick_action = pyrandom.choice(directions)
                self.unstick_steps_left = 8
                self.unstick_mode = True
                self.stuck_counter = 0
                return self.unstick_action
        else:
            self.stuck_counter = 0

        self.last_position = pos
        return action

    def _get_info(self):
        pos = self._get_position()
        # Count tiles visited only once for "unique" comparison
        unique = sum(1 for c in self.visit_counts.values() if c >= 1)
        return {
            "map_id": pos[0],
            "player_x": pos[1],
            "player_y": pos[2],
            "party_size": self.pyboy.memory[ADDR_PARTY_SIZE],
            "max_level": self._get_party_max_level(),
            "badges": self._count_badges(),
            "unique_coords": unique,
            "total_reward": self.total_reward,
            "steps": self.step_count,
            "stuck_counter": self.stuck_counter,
            "xp": self._get_total_xp(),
            "total_visits": sum(self.visit_counts.values()),
            "avg_revisits": sum(self.visit_counts.values()) / max(len(self.visit_counts), 1),
            "furthest_north": self.min_y_on_route1 if self.min_y_on_route1 < 999 else -1,
            # Action that was really pressed this step. Differs from the
            # agent's choice when smart-unstick overrides it; the trainer
            # must store THIS one in replay or Q-values get the wrong credit.
            "action": self.last_executed_action,
        }

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self._load_state()

        self.frame_buffer.clear()
        self.visit_counts.clear()
        self.step_count = 0
        self.total_reward = 0
        self.initial_level = self._get_party_max_level()
        self.initial_badges = self._count_badges()
        self.last_position = None
        self.stuck_counter = 0
        self.unstick_mode = False
        self.unstick_steps_left = 0
        self.last_xp = self._get_total_xp()
        self.start_pos = self._get_position()
        self.last_action = -1
        self.last_executed_action = -1
        self.min_y_on_route1 = 999
        self.max_unique_tiles = 0

        # Count starting position
        pos = self._get_position()
        self.visit_counts[pos] += 1

        obs = self._get_stacked_obs()
        info = self._get_info()
        return obs, info

    def step(self, action):
        action = self._smart_unstick(int(action))
        self.last_executed_action = action

        self.pyboy.send_input(ACTIONS[action])
        for i in range(self.frames_per_step):
            self.pyboy.tick()
            if i == 8:
                self.pyboy.send_input(RELEASE_ACTIONS[action])
        self.pyboy.send_input(RELEASE_ACTIONS[action])

        self.frame_buffer.append(self._get_single_frame())
        self.last_position = self._get_position()

        obs = self._get_stacked_obs()
        reward = self._calculate_reward(action)
        self.total_reward += reward
        self.step_count += 1

        terminated = False
        truncated = self.step_count >= self.max_steps

        info = self._get_info()
        return obs, reward, terminated, truncated, info

    def render(self):
        if self.render_mode == "rgb_array":
            return np.array(self.pyboy.screen.image.convert("RGB"))
        return None

    def close(self):
        self.pyboy.stop()


if __name__ == "__main__":
    import os
    print("Pokemon Red Env v6 - Heat Map Test")

    if not os.path.exists("pokemon_red.gb"):
        print("ERROR: pokemon_red.gb not found!"); exit(1)
    if not os.path.exists("starter_pokemon.state"):
        print("ERROR: starter_pokemon.state not found!"); exit(1)

    env = PokemonRedEnv(headless=True)
    obs, info = env.reset()
    print(f"Observation shape: {obs.shape}")

    total_reward = 0
    for step in range(200):
        action = env.action_space.sample()
        obs, reward, terminated, truncated, info = env.step(action)
        total_reward += reward

    print(f"200 steps: reward={total_reward:.2f}")
    print(f"Unique tiles: {info['unique_coords']}")
    print(f"Total visits: {info['total_visits']}")
    print(f"Avg revisits per tile: {info['avg_revisits']:.1f}")
    env.close()
    print("v6 test passed!")
