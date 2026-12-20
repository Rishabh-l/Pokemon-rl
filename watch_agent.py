"""
Watch Trained Agent Play Pokemon Red
=====================================
Usage:
    python watch_agent.py
    python watch_agent.py --checkpoint checkpoints_v6/dqn_ep150.pt --steps 5000 --speed 0
"""

import argparse
import os
import sys
import torch
from pokemon_red_env import PokemonRedEnv
from model import DoubleDQN


ACTION_NAMES = ["Up", "Down", "Left", "Right", "A", "B", "Start"]


def watch(checkpoint_path=None, num_steps=3000, speed=1, epsilon=0.0,
          rom_path="pokemon_red.gb", state_path="starter_pokemon.state"):
    if checkpoint_path is None:
        search_paths = [
            "checkpoints_v6/dqn_best.pt",
            "checkpoints_v6/dqn_final.pt",
            "checkpoints_v6/dqn_ep300.pt",
            "checkpoints_v5/dqn_best.pt",
            "checkpoints_v5/dqn_final.pt",
            "checkpoints/dqn_best.pt",
        ]
        for path in search_paths:
            if os.path.exists(path):
                checkpoint_path = path
                break

    if checkpoint_path is None or not os.path.exists(checkpoint_path):
        print("ERROR: No checkpoint found!")
        sys.exit(1)

    print("=" * 60)
    print("  Watching Trained Agent Play Pokemon Red")
    print("=" * 60)
    print(f"Checkpoint: {checkpoint_path}")
    print()

    device = torch.device("cpu")
    model = DoubleDQN(n_actions=7, in_channels=4).to(device)
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["policy_net"])
    model.eval()

    print(f"Model loaded! (trained for {checkpoint['total_steps']:,} steps)")
    print()

    env = PokemonRedEnv(rom_path=rom_path, state_path=state_path,
                        headless=False, max_steps=num_steps)
    env.pyboy.set_emulation_speed(speed)

    os.makedirs("watch", exist_ok=True)

    state, info = env.reset()
    total_reward = 0
    last_xp = info["xp"]
    battles = 0

    print("Playing... (close game window to stop)")
    print(f"{'Step':>6} | {'Action':>6} | {'Reward':>7} | {'Total':>7} | "
          f"{'Coords':>6} | {'Map':>4} | {'Pos':>10} | {'Level':>5}")
    print("-" * 78)

    for step in range(1, num_steps + 1):
        with torch.no_grad():
            state_t = torch.tensor(state, dtype=torch.uint8).unsqueeze(0).to(device)
            q_values = model(state_t)
            action = q_values.argmax(dim=1).item()
        # A little randomness stops a greedy agent from looping forever
        if epsilon > 0 and torch.rand(1).item() < epsilon:
            action = env.action_space.sample()

        next_state, reward, terminated, truncated, info = env.step(action)
        action = info.get("action", action)  # what was really pressed
        total_reward += reward

        if info["xp"] > last_xp:
            battles += 1
        last_xp = info["xp"]

        if step % 50 == 0 or reward >= 1:
            marker = ""
            if reward >= 4:
                marker = " << LEVEL UP!"
            elif reward >= 2:
                marker = " << BATTLE WON!"
            elif reward >= 1:
                marker = " << new tile"

            print(f"{step:6d} | {ACTION_NAMES[action]:>6} | {reward:7.2f} | "
                  f"{total_reward:7.1f} | {info['unique_coords']:6d} | "
                  f"{info['map_id']:4d} | ({info['player_x']:3d},{info['player_y']:3d}) | "
                  f"{info['max_level']:5d}{marker}")

        if step % 200 == 0:
            screen = env.pyboy.screen.image
            screen.save(f"watch/step{step:05d}_r{total_reward:.0f}_map{info['map_id']}.png")

        state = next_state
        if terminated or truncated:
            break

    screen = env.pyboy.screen.image
    screen.save("watch/final.png")

    print()
    print("=" * 60)
    print(f"  Total reward:    {total_reward:.1f}")
    print(f"  Unique coords:   {info['unique_coords']}")
    print(f"  Battles won:     {battles}")
    print(f"  Final level:     {info['max_level']}")
    print(f"  Final map:       {info['map_id']} ({info['player_x']}, {info['player_y']})")
    print(f"  Badges:          {info['badges']}")
    print(f"  Screenshots in:  watch/")
    print("=" * 60)

    env.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Watch a trained agent play")
    p.add_argument("--checkpoint", default=None, help="default: newest best/final checkpoint found")
    p.add_argument("--steps", type=int, default=3000)
    p.add_argument("--speed", type=int, default=2, help="1 = normal, 2 = 2x, 0 = unlimited")
    p.add_argument("--epsilon", type=float, default=0.0, help="random-action rate, e.g. 0.05")
    p.add_argument("--rom", default="pokemon_red.gb")
    p.add_argument("--state", default="starter_pokemon.state")
    args = p.parse_args()
    watch(checkpoint_path=args.checkpoint, num_steps=args.steps, speed=args.speed,
          epsilon=args.epsilon, rom_path=args.rom, state_path=args.state)
