"""
Pokemon Red DQN - Training Analysis & Graphs
==============================================
Reads all training logs and generates comparison plots.

Usage:
    python plot_training.py
"""

import os
import sys
import numpy as np

try:
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
except ImportError:
    os.system("pip install matplotlib")
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

import csv
from collections import defaultdict


def load_log(filepath):
    data = defaultdict(list)
    if not os.path.exists(filepath):
        return None
    with open(filepath, 'r') as f:
        reader = csv.DictReader(f)
        for row in reader:
            for key, value in row.items():
                try:
                    data[key].append(float(value))
                except (ValueError, TypeError):
                    data[key].append(0)
    return dict(data) if data else None


def moving_average(data, window=10):
    if len(data) < window:
        return data
    cumsum = np.cumsum(data)
    cumsum[window:] = cumsum[window:] - cumsum[:-window]
    result = list(data[:window-1])
    result.extend(cumsum[window-1:] / window)
    return result


def plot_training():
    logs = {}
    log_paths = {
        "v1 (Vanilla DQN)": "checkpoints/training_log.csv",
        "v3 (Penalties)": "checkpoints_v3/training_log.csv",
        "v5 (Double DQN)": "checkpoints_v5/training_log.csv",
        "v6 (Transfer+HeatMap)": "checkpoints_v6/training_log.csv",
    }

    for name, path in log_paths.items():
        data = load_log(path)
        if data and len(data.get("episode", [])) > 0:
            logs[name] = data
            print(f"Loaded {name}: {len(data['episode'])} episodes")

    if not logs:
        print("ERROR: No training logs found!")
        sys.exit(1)

    colors = {
        "v1 (Vanilla DQN)": "#7F77DD",
        "v3 (Penalties)": "#D85A30",
        "v5 (Double DQN)": "#378ADD",
        "v6 (Transfer+HeatMap)": "#1D9E75",
    }

    fig, axes = plt.subplots(3, 2, figsize=(16, 14))
    fig.suptitle("Pokemon Red DQN Training Analysis", fontsize=18, fontweight='bold', y=0.98)

    # Plot 1: Reward
    ax = axes[0, 0]
    for name, data in logs.items():
        eps = data["episode"]
        rew = data["reward"]
        c = colors.get(name, "#888")
        ax.plot(eps, rew, alpha=0.15, color=c, linewidth=0.5)
        ax.plot(eps, moving_average(rew, 15), color=c, linewidth=2, label=name)
    ax.set_xlabel("Episode"); ax.set_ylabel("Reward")
    ax.set_title("Episode Reward (15-ep moving avg)"); ax.legend(fontsize=8); ax.grid(True, alpha=0.3)
    ax.axhline(y=0, color='gray', linestyle='--', alpha=0.5)

    # Plot 2: Coords
    ax = axes[0, 1]
    for name, data in logs.items():
        eps = data["episode"]
        coords = data["unique_coords"]
        c = colors.get(name, "#888")
        ax.plot(eps, coords, alpha=0.15, color=c, linewidth=0.5)
        ax.plot(eps, moving_average(coords, 15), color=c, linewidth=2, label=name)
    ax.set_xlabel("Episode"); ax.set_ylabel("Unique Coords")
    ax.set_title("Tiles Explored per Episode"); ax.legend(fontsize=8); ax.grid(True, alpha=0.3)

    # Plot 3: Level
    ax = axes[1, 0]
    for name, data in logs.items():
        eps = data["episode"]
        lvl = data["max_level"]
        c = colors.get(name, "#888")
        ax.plot(eps, lvl, color=c, linewidth=1.5, label=name, alpha=0.8)
    ax.set_xlabel("Episode"); ax.set_ylabel("Max Pokemon Level")
    ax.set_title("Pokemon Level Progress"); ax.legend(fontsize=8); ax.grid(True, alpha=0.3)
    ax.set_ylim(bottom=5)

    # Plot 4: Loss
    ax = axes[1, 1]
    for name, data in logs.items():
        eps = data["episode"]
        loss = data["avg_loss"]
        c = colors.get(name, "#888")
        valid = [(e, l) for e, l in zip(eps, loss) if l > 0]
        if valid:
            e, l = zip(*valid)
            ax.plot(e, moving_average(list(l), 10), color=c, linewidth=1.5, label=name)
    ax.set_xlabel("Episode"); ax.set_ylabel("Avg Loss")
    ax.set_title("Training Loss (10-ep moving avg)"); ax.legend(fontsize=8); ax.grid(True, alpha=0.3)

    # Plot 5: Epsilon
    ax = axes[2, 0]
    for name, data in logs.items():
        eps = data["episode"]
        epsilon = data["epsilon"]
        c = colors.get(name, "#888")
        ax.plot(eps, epsilon, color=c, linewidth=2, label=name)
    ax.set_xlabel("Episode"); ax.set_ylabel("Epsilon")
    ax.set_title("Exploration Rate (Epsilon Decay)"); ax.legend(fontsize=8); ax.grid(True, alpha=0.3)

    # Plot 6: Map distribution for best version
    ax = axes[2, 1]
    best_name = list(logs.keys())[-1]
    best_data = logs[best_name]
    map_names = {0: "Pallet Town", 1: "Viridian City", 12: "Route 1",
                 37: "Red's House 1F", 38: "Red's House 2F",
                 39: "Blue's House", 40: "Oak's Lab"}
    map_counts = defaultdict(int)
    for m in best_data["map_id"]:
        name = map_names.get(int(m), f"Map {int(m)}")
        map_counts[name] += 1
    sorted_maps = sorted(map_counts.items(), key=lambda x: x[1], reverse=True)
    names = [x[0] for x in sorted_maps[:8]]
    counts = [x[1] for x in sorted_maps[:8]]
    bar_colors = ["#1D9E75", "#7F77DD", "#D85A30", "#D4537E",
                  "#639922", "#378ADD", "#BA7517", "#888780"]
    ax.barh(names, counts, color=bar_colors[:len(names)])
    ax.set_xlabel("Episodes ending on this map")
    ax.set_title(f"Where agent ends up ({best_name})"); ax.invert_yaxis()

    # Summary
    lines = []
    for name, data in logs.items():
        n = len(data["episode"])
        avg_r = np.mean(data["reward"])
        max_r = max(data["reward"])
        avg_c = np.mean(data["unique_coords"])
        max_c = max(data["unique_coords"])
        max_lvl = max(data["max_level"])
        lines.append(f"{name:28s} | Ep:{n:4d} | AvgR:{avg_r:6.1f} | MaxR:{max_r:6.1f} | "
                     f"AvgC:{avg_c:5.1f} | MaxC:{max_c:3.0f} | MaxLvl:{max_lvl:.0f}")

    fig.text(0.5, 0.01, "\n".join(lines), fontsize=9, ha='center', va='bottom',
             fontfamily='monospace', bbox=dict(boxstyle='round', facecolor='lightyellow', alpha=0.8))

    plt.tight_layout(rect=[0, 0.07, 1, 0.96])
    plt.savefig("training_analysis.png", dpi=150, bbox_inches='tight')
    print(f"\nSaved: training_analysis.png")
    plt.close()


if __name__ == "__main__":
    print("=" * 60)
    print("Pokemon Red DQN - Training Analysis")
    print("=" * 60)
    plot_training()
    print("\nOpen training_analysis.png to see the results!")
