# 🎮 Pokemon-RL

An AI agent that learns to play **Pokémon Red** using Deep Q-Networks (DQN) and reinforcement learning. The agent interacts with the game through a Game Boy emulator and learns to make decisions — battling, exploring, and progressing through the game — entirely on its own.

---

## 🧠 How It Works

The agent uses a **DQN (Deep Q-Network)** to learn optimal actions by playing the game thousands of times. It observes the game screen, chooses actions (button presses), and receives rewards based on in-game progress — like gaining XP, defeating opponents, and reaching new areas.

**Architecture:**
- **Environment:** Custom OpenAI Gym wrapper around the PyBoy Game Boy emulator (`pokemon_red_env.py`)
- **Agent:** Dueling Double DQN with experience replay (`train_dqn.py`, network in `model.py`)
- **Replay buffer:** Frame-deduplicated buffer (`replay_buffer.py`), ~0.5 GB for 75k transitions instead of ~4 GB
- **Reward Signal:** Based on in-game events (battles won, exploration, level-ups)

---

## 📁 Project Structure

```
pokemon-rl/
├── pokemon_red_env.py      # Custom Gym environment for Pokémon Red
├── model.py                # Dueling Double DQN network (shared by train + watch)
├── replay_buffer.py        # Memory-efficient frame-stacked replay buffer
├── train_dqn.py            # DQN training script
├── watch_agent.py          # Watch a trained agent play
├── test_pyboy.py           # Test emulator setup
├── create_save_state.py    # Create initial save state for training
├── plot_training.py        # Visualize training progress
├── tests/                  # Tests that run without the ROM (pytest)
├── requirements.txt
└── .gitignore
```

---

## 🚀 Getting Started

### Prerequisites

- Python 3.8+
- Pokémon Red ROM file (`pokemon_red.gb`) — *not included, provide your own*

### Installation

```bash
git clone https://github.com/Rishabh-l/Pokemon-rl.git
cd Pokemon-rl

pip install -r requirements.txt
```

### Setup

1. Place your `pokemon_red.gb` ROM in the project root
2. Create an initial save state. Play until you have your starter, then **close the window** to save:
   ```bash
   python create_save_state.py
   ```
   Controls (PyBoy defaults): arrows = D-pad, `A` = A, `S` = B, `Enter` = Start, `Backspace` = Select.
   Avoid `Z`/`X`: they are PyBoy's quick-save/quick-load.
3. Start training:
   ```bash
   python train_dqn.py
   ```

---

## 🏋️ Training

```bash
python train_dqn.py                 # CNN transfer from v5 if checkpoints_v5/ exists
python train_dqn.py --fresh         # from scratch (epsilon starts at 1.0)
python train_dqn.py --resume        # continue from checkpoints_v6/dqn_latest.pt
python train_dqn.py --episodes 500 --buffer-size 150000 --seed 42 --no-screenshots
python train_dqn.py --help          # all options
```

Training progress is logged to CSV files in checkpoint folders. Visualize with:

```bash
python plot_training.py
```

---

## 👀 Watch the Agent Play

```bash
python watch_agent.py
python watch_agent.py --checkpoint checkpoints_v6/dqn_ep150.pt --steps 5000 --speed 0 --epsilon 0.05
```

This loads a trained model and renders the game so you can watch the AI play in real time.

---

## ✅ Tests

```bash
pytest -q
```

The tests use a fake environment, so they run without the ROM. They check the replay buffer against a naive one, the time-limit/terminal handling, action labelling, and a full train → resume cycle.

---

## 📊 Results

*Training results and gameplay screenshots coming soon.*

---

## 🛠️ Tech Stack

- **PyBoy** — Game Boy emulator with Python API
- **Gymnasium** — RL environment interface
- **PyTorch** — Deep learning framework for DQN
- **NumPy / Matplotlib** — Data processing and visualization

---

## 📝 Notes

- The ROM file is **not included** in this repo for copyright reasons. You must provide your own.
- Training can take several hours depending on hardware.
- GPU is recommended but not required.

---

## 📄 License

This project is for educational and research purposes only.

---

## 🙏 Acknowledgments

- [PyBoy](https://github.com/Baekalfen/PyBoy) — Game Boy emulator
- [Peter Whidden's PokemonRedExperiments](https://github.com/PWhiddy/PokemonRedExperiments) — Inspiration for the reward system
