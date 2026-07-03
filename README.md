# Flappy Bird RL Agent (DQN)

A Deep Q-Network (DQN) agent trained to play Flappy Bird using [`flappy_bird_gymnasium`](https://github.com/markub3327/flappy-bird-gymnasium) and PyTorch.

## Overview

The agent learns to play Flappy Bird from scratch using reinforcement learning. It starts out taking random actions (explore) and gradually learns which actions lead to higher rewards (survive longer / pass more pipes), using an epsilon-greedy strategy, experience replay, and a target network for stable training.

## Project Structure

```
├── agent.py              # main training/play loop
├── dqn.py                 # neural network architecture
├── experience_replay.py   # replay memory buffer
├── parameters.yaml        # hyperparameters config
├── requirements.txt
└── runs/                  # created automatically — stores trained weights + logs
    ├── flappybirdv0.pt
    └── flappybirdv0.log
```

## Setup

Install dependencies:

```bash
pip install -r requirements.txt
```

## Usage

### Train

```bash
python agent.py train --episodes 12000
```

- Runs training for the given number of episodes (omit `--episodes` to run indefinitely until stopped manually).
- Press `Ctrl+C` at any time to stop early — the current weights are saved automatically before exiting.
- Add `--render` to watch the game while training (slower; recommended to leave off for actual training runs).
- Trained weights are saved to `runs/flappybirdv0.pt`, and episode logs are written to `runs/flappybirdv0.log`.

### Play

```bash
python agent.py play
```

- Loads the saved weights from `runs/flappybirdv0.pt` and plays using the trained (greedy) policy — no exploration/randomness.
- Runs a random number of episodes (3–8) by default, or a fixed number with:

```bash
python agent.py play --episodes 10
```

## How It Works

1. **State**: a 12-dimensional feature vector describing the bird's position, velocity, and upcoming pipe positions.
2. **Action**: flap or do nothing.
3. **Epsilon-greedy exploration**: starts fully random (`epsilon_init: 1.0`) and decays over time (`epsilon_decay: 0.9995`) toward a minimum (`epsilon_min: 0.05`), shifting the agent from exploring to exploiting what it has learned.
4. **Experience replay**: past transitions are stored in a buffer (`replay_memory_size: 100000`) and sampled in random mini-batches (`mini_batch_size: 32`) to train the network — this breaks correlation between consecutive steps and stabilizes learning.
5. **Target network**: a separate copy of the network used to compute stable target Q-values, synced with the main network every `network_sync_rate` steps.
6. **Optimization**: Adam optimizer (`alpha: 0.001`) minimizes MSE loss between predicted and target Q-values, using the Bellman equation with discount factor `gamma: 0.99`.

All hyperparameters live in `parameters.yaml` and can be tuned without touching the code.

## Notes

- Training for a reasonable number of episodes (several thousand+) is needed before the agent shows meaningful improvement — early on, behavior is close to random.
- Re-running `train` currently starts a fresh model rather than resuming from saved weights.