import random
import argparse
import os
from datetime import datetime
import flappy_bird_gymnasium
import gymnasium as gym
from dqn import DQN
from experience_replay import ReplayMemory
import itertools
import yaml
import torch
import torch.nn as nn
import torch.optim as optim

if torch.backends.mps.is_available():
    device = "mps"
elif torch.cuda.is_available():
    device = "cuda"
else:
    device = "cpu"


class Agent:
    def __init__(self, param_set):
        self.param_set = param_set

        with open("parameters.yaml", "r") as f:
            all_param_set = yaml.safe_load(f)
            params = all_param_set[param_set]

        self.alpha = params["alpha"]
        self.gamma = params["gamma"]

        self.epsilon_init = params["epsilon_init"]
        self.epsilon_min = params["epsilon_min"]
        self.epsilon_decay = params["epsilon_decay"]

        self.replay_memory_size = params["replay_memory_size"]
        self.mini_batch_size = params["mini_batch_size"]

        self.reward_threshold = params["reward_threshold"]
        self.network_sync_rate = params["network_sync_rate"]

        self.loss_fn = nn.MSELoss()
        self.optimizer = None

        # everything (weights + logs) goes inside runs/, matching teacher's layout
        self.runs_dir = "runs"
        os.makedirs(self.runs_dir, exist_ok=True)
        self.model_file = os.path.join(self.runs_dir, f"{param_set}.pt")
        self.log_file = os.path.join(self.runs_dir, f"{param_set}.log")

    def log(self, message):
        """Print to console and append to the run's .log file."""
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        line = f"{timestamp}: {message}"
        print(line)
        with open(self.log_file, "a") as f:
            f.write(line + "\n")

    def train(self, render=False, max_episodes=None):
        """Train until you hit Ctrl+C, or until max_episodes is reached (if given).
        On interrupt or completion, saves weights to self.model_file instead of
        crashing, so you can immediately switch to play() with them."""
        env = gym.make("FlappyBird-v0", render_mode="human" if render else None)

        num_states = env.observation_space.shape[0]   # input dim
        num_actions = env.action_space.n               # output dim

        policy_dqn = DQN(num_states, num_actions).to(device)

        memory = ReplayMemory(self.replay_memory_size)
        epsilon = self.epsilon_init

        target_dqn = DQN(num_states, num_actions).to(device)
        # copy the wt and bias vals from policy => target
        target_dqn.load_state_dict(policy_dqn.state_dict())

        steps = 0
        self.optimizer = optim.Adam(policy_dqn.parameters(), lr=self.alpha)

        try:
            for episode in itertools.count():
                state, _ = env.reset()
                state = torch.tensor(state, dtype=torch.float, device=device)
                episode_rewards = 0
                terminated = False

                while not terminated:
                    if random.random() < epsilon:
                        action = env.action_space.sample()  # explore
                        action = torch.tensor(action, dtype=torch.long, device=device)
                    else:
                        with torch.no_grad():
                            action = policy_dqn(state.unsqueeze(dim=0)).squeeze().argmax()

                    next_state, reward, terminated, _, _ = env.step(action.item())

                    # create tensors
                    reward = torch.tensor(reward, dtype=torch.float, device=device)
                    next_state = torch.tensor(next_state, dtype=torch.float, device=device)

                    memory.append((state, action, next_state, reward, terminated))
                    steps += 1

                    state = next_state
                    episode_rewards += reward.item()

                self.log(f"episode={episode + 1} total_reward={episode_rewards} epsilon={epsilon:.4f}")

                # epsilon decay
                epsilon = max(epsilon * self.epsilon_decay, self.epsilon_min)

                if len(memory) > self.mini_batch_size:
                    mini_batch = memory.sample(self.mini_batch_size)
                    self.optimize(mini_batch, policy_dqn, target_dqn)

                    # sync the network
                    if steps > self.network_sync_rate:
                        target_dqn.load_state_dict(policy_dqn.state_dict())
                        steps = 0

                # optional: stop automatically once we consistently hit the reward threshold
                if episode_rewards >= self.reward_threshold:
                    self.log(f"Reward threshold {self.reward_threshold} reached, stopping.")
                    break

                # stop after max_episodes if one was given
                if max_episodes is not None and (episode + 1) >= max_episodes:
                    self.log(f"Reached max_episodes={max_episodes}, stopping.")
                    break

        except KeyboardInterrupt:
            self.log("Ctrl+C received — saving weights before exit...")

        finally:
            torch.save(policy_dqn.state_dict(), self.model_file)
            self.log(f"Saved weights to {self.model_file}")
            env.close()

    def play(self, num_episodes=None, render=True):
        """Load saved weights and run the greedy (no-exploration) policy.
        If num_episodes is None, a random number between 3 and 8 is picked."""
        if num_episodes is None:
            num_episodes = random.randint(3, 8)

        env = gym.make("FlappyBird-v0", render_mode="human" if render else None)

        num_states = env.observation_space.shape[0]
        num_actions = env.action_space.n

        policy_dqn = DQN(num_states, num_actions).to(device)
        policy_dqn.load_state_dict(torch.load(self.model_file, map_location=device))
        policy_dqn.eval()

        print(f"Loaded {self.model_file}, playing {num_episodes} episode(s)...")

        try:
            for episode in range(num_episodes):
                state, _ = env.reset()
                state = torch.tensor(state, dtype=torch.float, device=device)
                episode_rewards = 0
                terminated = False

                while not terminated:
                    with torch.no_grad():
                        action = policy_dqn(state.unsqueeze(dim=0)).squeeze().argmax()

                    next_state, reward, terminated, _, _ = env.step(action.item())
                    state = torch.tensor(next_state, dtype=torch.float, device=device)
                    episode_rewards += reward

                self.log(f"[play] episode={episode + 1}/{num_episodes} total_reward={episode_rewards}")
        finally:
            env.close()

    def optimize(self, mini_batch, policy_dqn, target_dqn):
        # get batch of experiences
        states, actions, next_states, rewards, terminations = zip(*mini_batch)

        states = torch.stack(states)
        actions = torch.stack(actions)
        next_states = torch.stack(next_states)
        rewards = torch.stack(rewards)
        terminations = torch.tensor(terminations).float().to(device)

        # calculate target Q-values - if terminations=true => zero
        with torch.no_grad():
            target_q = rewards + (1 - terminations) * self.gamma * target_dqn(next_states).max(dim=1)[0]

        # calculate y_pred i.e. Q-value from current policy
        current_q = policy_dqn(states).gather(dim=1, index=actions.unsqueeze(dim=1)).squeeze()

        # compute loss
        loss = self.loss_fn(current_q, target_q)

        # optimize model
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["train", "play"], help="train: run until Ctrl+C or --episodes, saving weights. play: load weights and run N episodes.")
    parser.add_argument("--episodes", type=int, default=None, help="train mode: stop after this many episodes (default: run until Ctrl+C). play mode: number of episodes to play (default: random 3-8)")
    parser.add_argument("--render", action="store_true", help="render the game window during training (off by default, training is faster without it)")
    args = parser.parse_args()

    agent = Agent("flappybirdv0")

    if args.mode == "train":
        agent.train(render=args.render, max_episodes=args.episodes)
    else:
        agent.play(num_episodes=args.episodes, render=True)