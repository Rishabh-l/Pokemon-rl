"""
Double DQN for Pokemon Red v6 (with CNN Transfer from v5)
==========================================================
Transfers the convolutional layers (the "eyes") from v5 checkpoint.
Resets the decision-making layers (value + advantage streams) fresh.

This means:
- Agent already knows how to SEE (walls, grass, NPCs, battles)
- Agent learns new DECISIONS with the v6 reward system

Usage:
    python train_dqn.py              # Start with CNN transfer from v5
    python train_dqn.py --resume     # Resume v6 training
    python train_dqn.py --fresh      # Ignore v5, start completely fresh
"""

import argparse
import os
import sys
import time
import random
import glob
from collections import deque
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F

from model import DoubleDQN
from pokemon_red_env import PokemonRedEnv
from replay_buffer import FrameReplayBuffer


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def transfer_cnn_from_v5(new_model, v5_checkpoint_path, device):
    """
    Transfer ONLY the convolutional layers from v5 checkpoint.
    Resets value_stream and advantage_stream to random initialization.
    
    Returns True if transfer succeeded, False otherwise.
    """
    if not os.path.exists(v5_checkpoint_path):
        return False

    print(f"  Loading v5 checkpoint: {v5_checkpoint_path}")
    v5_checkpoint = torch.load(v5_checkpoint_path, map_location=device, weights_only=False)
    v5_weights = v5_checkpoint["policy_net"]

    # Count what we're transferring
    transferred = 0
    skipped = 0

    new_state = new_model.state_dict()

    for name, param in v5_weights.items():
        if name.startswith("conv."):
            # Transfer conv layers (the "eyes")
            if name in new_state and new_state[name].shape == param.shape:
                new_state[name] = param
                transferred += 1
            else:
                skipped += 1
        else:
            # Skip FC layers (value_stream, advantage_stream)
            skipped += 1

    new_model.load_state_dict(new_state)

    print(f"  Transferred {transferred} conv layer tensors (the 'eyes')")
    print(f"  Skipped {skipped} FC layer tensors (fresh decision-making)")
    print(f"  v5 was trained for {v5_checkpoint['total_steps']:,} steps")
    print()

    return True


class DQNAgent:
    def __init__(self, n_actions=7, in_channels=4, lr=5e-5, gamma=0.99,
                 batch_size=32, buffer_size=75_000, epsilon_start=0.5,
                 epsilon_end=0.05, epsilon_decay_steps=30_000,
                 target_update_freq=1500, min_replay_size=500,
                 train_every=4, device=None, seed=None):

        if device is None:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)

        self.n_actions = n_actions
        self.gamma = gamma
        self.batch_size = batch_size
        self.target_update_freq = target_update_freq
        self.min_replay_size = min_replay_size
        self.train_every = train_every
        self.epsilon_start = epsilon_start
        self.epsilon_end = epsilon_end
        self.epsilon_decay_steps = epsilon_decay_steps

        self.policy_net = DoubleDQN(n_actions, in_channels).to(self.device)
        self.target_net = DoubleDQN(n_actions, in_channels).to(self.device)
        self.target_net.load_state_dict(self.policy_net.state_dict())
        self.target_net.eval()

        self.optimizer = optim.Adam(self.policy_net.parameters(), lr=lr)
        self.scheduler = optim.lr_scheduler.StepLR(
            self.optimizer, step_size=20_000, gamma=0.8
        )

        self.replay_buffer = FrameReplayBuffer(buffer_size, stack=in_channels, seed=seed)
        self.total_steps = 0
        self.training_steps = 0

    def get_epsilon(self):
        fraction = min(1.0, self.total_steps / self.epsilon_decay_steps)
        return self.epsilon_start + fraction * (self.epsilon_end - self.epsilon_start)

    def get_lr(self):
        return self.optimizer.param_groups[0]['lr']

    def select_action(self, state):
        if random.random() < self.get_epsilon():
            return random.randint(0, self.n_actions - 1)
        with torch.no_grad():
            state_t = torch.tensor(state, dtype=torch.uint8).unsqueeze(0).to(self.device)
            return self.policy_net(state_t).argmax(dim=1).item()

    def train_step(self):
        if len(self.replay_buffer) < max(self.min_replay_size, self.batch_size):
            return None
        if self.total_steps % self.train_every != 0:
            return None

        states, actions, rewards, next_states, dones = self.replay_buffer.sample(self.batch_size)

        states = torch.tensor(states, dtype=torch.uint8).to(self.device)
        actions = torch.tensor(actions, dtype=torch.long).to(self.device)
        rewards = torch.tensor(rewards, dtype=torch.float32).to(self.device)
        next_states = torch.tensor(next_states, dtype=torch.uint8).to(self.device)
        dones = torch.tensor(dones, dtype=torch.float32).to(self.device)

        q_values = self.policy_net(states).gather(1, actions.unsqueeze(1)).squeeze(1)

        with torch.no_grad():
            best_actions = self.policy_net(next_states).argmax(dim=1)
            next_q = self.target_net(next_states).gather(1, best_actions.unsqueeze(1)).squeeze(1)
            targets = rewards + self.gamma * next_q * (1 - dones)

        loss = F.smooth_l1_loss(q_values, targets)
        self.optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.policy_net.parameters(), max_norm=10.0)
        self.optimizer.step()
        self.scheduler.step()
        self.training_steps += 1

        if self.training_steps % self.target_update_freq == 0:
            self.target_net.load_state_dict(self.policy_net.state_dict())
            print(f"    [Target net synced | LR: {self.get_lr():.6f}]")

        return loss.item()

    def save(self, path, episode=0):
        torch.save({
            "policy_net": self.policy_net.state_dict(),
            "target_net": self.target_net.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "scheduler": self.scheduler.state_dict(),
            "total_steps": self.total_steps,
            "training_steps": self.training_steps,
            "episode": episode,
            "epsilon_start": self.epsilon_start,
            "best_reward": getattr(self, "best_reward", None),
            "best_coords": getattr(self, "best_coords", None),
        }, path)

    def load(self, path):
        checkpoint = torch.load(path, map_location=self.device, weights_only=False)
        self.policy_net.load_state_dict(checkpoint["policy_net"])
        self.target_net.load_state_dict(checkpoint["target_net"])
        self.optimizer.load_state_dict(checkpoint["optimizer"])
        if "scheduler" in checkpoint:
            self.scheduler.load_state_dict(checkpoint["scheduler"])
        self.total_steps = checkpoint["total_steps"]
        self.training_steps = checkpoint["training_steps"]
        self.epsilon_start = checkpoint.get("epsilon_start", self.epsilon_start)
        if checkpoint.get("best_reward") is not None:
            self.best_reward = checkpoint["best_reward"]
        if checkpoint.get("best_coords") is not None:
            self.best_coords = checkpoint["best_coords"]
        return checkpoint.get("episode", 0)


def find_latest_checkpoint(checkpoint_dir):
    latest = os.path.join(checkpoint_dir, "dqn_latest.pt")
    if os.path.exists(latest):
        ep = torch.load(latest, map_location="cpu", weights_only=False).get("episode", 0)
        return latest, ep
    files = glob.glob(os.path.join(checkpoint_dir, "dqn_ep*.pt"))
    if not files:
        return None, 0
    best_file, best_ep = None, 0
    for f in files:
        try:
            ep = int(os.path.basename(f).replace("dqn_ep", "").replace(".pt", ""))
            if ep > best_ep:
                best_ep = ep
                best_file = f
        except ValueError:
            continue
    return best_file, best_ep


def find_v5_checkpoint():
    """Find best v5 checkpoint for CNN transfer."""
    search = [
        "checkpoints_v5/dqn_best.pt",
        "checkpoints_v5/dqn_final.pt",
        "checkpoints_v5/dqn_ep300.pt",
        "checkpoints_v5/dqn_ep275.pt",
        "checkpoints_v5/dqn_ep250.pt",
    ]
    for path in search:
        if os.path.exists(path):
            return path
    return None


def train(num_episodes=300, max_steps_per_episode=1024, save_every=25,
          checkpoint_dir="checkpoints_v6", screenshot_dir="screenshots_v6",
          resume=False, fresh=False, rom_path="pokemon_red.gb",
          state_path="starter_pokemon.state", buffer_size=75_000,
          seed=None, device=None, screenshots=True):

    os.makedirs(checkpoint_dir, exist_ok=True)
    if screenshots:
        os.makedirs(screenshot_dir, exist_ok=True)
    if seed is not None:
        set_seed(seed)

    print("=" * 65)
    print("  Double DQN v6 - Heat Map + Momentum + CNN Transfer")
    print("=" * 65)

    env = PokemonRedEnv(rom_path=rom_path, state_path=state_path,
                        headless=True, max_steps=max_steps_per_episode)
    agent = DQNAgent(in_channels=4, buffer_size=buffer_size,
                     device=device, seed=seed)
    transferred = False

    start_episode = 1

    if resume:
        # Resume existing v6 training
        ckpt_path, last_ep = find_latest_checkpoint(checkpoint_dir)
        if ckpt_path:
            saved_ep = agent.load(ckpt_path)
            start_episode = max(last_ep, saved_ep) + 1
            print(f"RESUMED v6 from {ckpt_path} (episode {start_episode})")
            print(f"  Steps: {agent.total_steps:,} | Eps: {agent.get_epsilon():.4f}")
        else:
            print("No v6 checkpoint found - starting fresh")
    elif not fresh:
        # Try CNN transfer from v5
        v5_path = find_v5_checkpoint()
        if v5_path:
            print("CNN TRANSFER from v5:")
            success = transfer_cnn_from_v5(
                agent.policy_net, v5_path, agent.device
            )
            transferred = success
            if success:
                # Also transfer to target net
                agent.target_net.load_state_dict(agent.policy_net.state_dict())
                print("  Agent has v5's eyes + fresh decision-making")
                print(f"  Epsilon starts at {agent.epsilon_start} (not 1.0 — CNN already trained)")
            else:
                print("  Transfer failed — starting fresh")
        else:
            print("No v5 checkpoint found — starting completely fresh")

    if not resume and not transferred:
        # A randomly initialised network has learned nothing, so it should
        # explore fully. 0.5 only makes sense after a CNN transfer.
        agent.epsilon_start = 1.0

    print()
    print(f"Device: {agent.device}")
    params = sum(p.numel() for p in agent.policy_net.parameters())
    print(f"Model: Dueling Double DQN | Params: {params:,}")
    print(f"Episodes: {start_episode} to {num_episodes} x {max_steps_per_episode} steps")
    print(f"Replay buffer: {agent.replay_buffer.capacity:,}")
    print(f"Epsilon: {agent.epsilon_start} -> {agent.epsilon_end} over {agent.epsilon_decay_steps:,} steps")
    print(f"LR: {agent.get_lr():.6f}, decay 0.8x every 20k steps")
    print(f"Rewards: heat map decay, momentum(+0.1), progress(+0.5), battle(+2), level(+5)")
    print(f"Reward clip: [-1, 5]")
    print()

    log_file = os.path.join(checkpoint_dir, "training_log.csv")
    if start_episode == 1 or not os.path.exists(log_file):
        with open(log_file, "w") as f:
            f.write("episode,total_steps,reward,unique_coords,max_level,badges,"
                    "epsilon,avg_loss,duration_sec,map_id,player_x,player_y,"
                    "xp,avg_revisits,furthest_north,lr\n")

    # Restored from the checkpoint on --resume, so dqn_best.pt is not
    # overwritten by the first mediocre episode after a restart.
    best_reward = getattr(agent, "best_reward", -float("inf"))
    best_coords = getattr(agent, "best_coords", 0)
    recent_rewards = deque(maxlen=20)
    recent_coords = deque(maxlen=20)
    start_time = time.time()

    for episode in range(start_episode, num_episodes + 1):
        ep_start = time.time()
        state, info = env.reset()
        agent.replay_buffer.start_episode(state)
        episode_reward = 0
        losses = []

        for step in range(max_steps_per_episode):
            action = agent.select_action(state)
            next_state, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated

            # Store the action that was actually pressed (smart-unstick may
            # have replaced the agent's choice), and only cut bootstrapping
            # on a true terminal state, never on the episode time limit.
            executed = info.get("action", action)
            agent.replay_buffer.push(executed, reward, next_state, terminated)
            agent.total_steps += 1
            episode_reward += reward

            loss = agent.train_step()
            if loss is not None:
                losses.append(loss)

            state = next_state
            if done:
                break

        if screenshots:
            screen = env.pyboy.screen.image
            fname = f"ep{episode:04d}_r{episode_reward:.0f}_c{info['unique_coords']}_m{info['map_id']}.png"
            screen.save(os.path.join(screenshot_dir, fname))

        ep_time = time.time() - ep_start
        avg_loss = np.mean(losses) if losses else 0
        recent_rewards.append(episode_reward)
        recent_coords.append(info["unique_coords"])

        with open(log_file, "a") as f:
            f.write(f"{episode},{agent.total_steps},{episode_reward:.1f},"
                    f"{info['unique_coords']},{info['max_level']},{info['badges']},"
                    f"{agent.get_epsilon():.4f},{avg_loss:.6f},{ep_time:.1f},"
                    f"{info['map_id']},{info['player_x']},{info['player_y']},"
                    f"{info['xp']},{info['avg_revisits']:.1f},"
                    f"{info['furthest_north']},{agent.get_lr():.7f}\n")

        marker = ""
        if info["unique_coords"] > best_coords:
            best_coords = info["unique_coords"]
            agent.best_coords = best_coords
            marker = " << BEST COORDS!"
        if info["max_level"] > 6:
            marker += " LVL UP!"

        print(f"Ep {episode:4d}/{num_episodes} | "
              f"Steps:{agent.total_steps:7,} | "
              f"Reward:{episode_reward:6.1f} (avg:{np.mean(recent_rewards):5.1f}) | "
              f"Coords:{info['unique_coords']:3d} (avg:{np.mean(recent_coords):4.1f}) | "
              f"Lvl:{info['max_level']:2d} | "
              f"Map:{info['map_id']} ({info['player_x']},{info['player_y']}) | "
              f"Eps:{agent.get_epsilon():.2f} | "
              f"Revisits:{info['avg_revisits']:.1f} | "
              f"North:{info['furthest_north']} | "
              f"{ep_time:.0f}s{marker}")

        # Rolling checkpoint so --resume never repeats episodes
        agent.save(os.path.join(checkpoint_dir, "dqn_latest.pt"), episode=episode)

        if episode % save_every == 0:
            path = os.path.join(checkpoint_dir, f"dqn_ep{episode}.pt")
            agent.save(path, episode=episode)
            print(f"    >>> Saved: {path}")

        if episode_reward > best_reward:
            best_reward = episode_reward
            agent.best_reward = best_reward
            agent.save(os.path.join(checkpoint_dir, "dqn_best.pt"), episode=episode)

    agent.save(os.path.join(checkpoint_dir, "dqn_final.pt"), episode=num_episodes)
    total_time = time.time() - start_time

    print()
    print("=" * 65)
    print(f"Done! {total_time/60:.1f} min | Best reward: {best_reward:.1f} | Best coords: {best_coords}")
    print(f"Checkpoints: {checkpoint_dir}/" + (f" | Screenshots: {screenshot_dir}/" if screenshots else ""))
    print("=" * 65)

    env.close()


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="Train a Dueling Double DQN on Pokemon Red")
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--resume", action="store_true", help="resume from the latest checkpoint")
    mode.add_argument("--fresh", action="store_true", help="ignore v5 weights, start from scratch")
    p.add_argument("--episodes", type=int, default=300)
    p.add_argument("--max-steps", type=int, default=1024, help="steps per episode")
    p.add_argument("--save-every", type=int, default=25)
    p.add_argument("--buffer-size", type=int, default=75_000)
    p.add_argument("--rom", default="pokemon_red.gb")
    p.add_argument("--state", default="starter_pokemon.state")
    p.add_argument("--checkpoint-dir", default="checkpoints_v6")
    p.add_argument("--screenshot-dir", default="screenshots_v6")
    p.add_argument("--no-screenshots", action="store_true")
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--device", default=None, help="cpu, cuda, mps (default: auto)")
    return p.parse_args(argv)


if __name__ == "__main__":
    args = parse_args()

    print()
    print("  Pokemon Red - Dueling Double DQN v6")
    print("  CNN Transfer + Heat Map + Momentum")
    print()

    if not os.path.exists(args.rom):
        print(f"ERROR: {args.rom} not found!"); sys.exit(1)
    if not os.path.exists(args.state):
        print(f"ERROR: {args.state} not found! Run create_save_state.py first."); sys.exit(1)

    train(
        num_episodes=args.episodes,
        max_steps_per_episode=args.max_steps,
        save_every=args.save_every,
        checkpoint_dir=args.checkpoint_dir,
        screenshot_dir=args.screenshot_dir,
        resume=args.resume,
        fresh=args.fresh,
        rom_path=args.rom,
        state_path=args.state,
        buffer_size=args.buffer_size,
        seed=args.seed,
        device=args.device,
        screenshots=not args.no_screenshots,
    )
