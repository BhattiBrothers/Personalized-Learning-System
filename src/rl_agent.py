"""
Phase 5 — RL Agent Training
1. Q-Learning (tabular baseline) — simple, interpretable
2. DQN (Deep Q-Network, pure NumPy) — neural network, no external RL library
Plots reward curves, evaluates policies, saves weights.
"""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path
import sys, json
sys.path.insert(0, str(Path(__file__).parent))
from config import MODELS, FIGURES
from rl_env import StudentEnv

MODELS.mkdir(exist_ok=True)
FIGURES.mkdir(exist_ok=True)


# ─────────────────────────────────────────────────────────────
#  1. Q-LEARNING (tabular)
# ─────────────────────────────────────────────────────────────
class QLearningAgent:
    """Tabular Q-learning. State is discretised into integer buckets."""

    def __init__(self, n_actions=3, lr=0.1, gamma=0.95,
                 epsilon=1.0, epsilon_decay=0.995, epsilon_min=0.05):
        self.n_actions     = n_actions
        self.lr            = lr
        self.gamma         = gamma
        self.epsilon       = epsilon
        self.epsilon_decay = epsilon_decay
        self.epsilon_min   = epsilon_min
        self.q_table       = {}

    def _disc(self, obs):
        p, c, d, q, f = obs
        return (int(p), int(c), int(d), int(q * 5), int(min(f, 5)))

    def get_action(self, obs, greedy=False):
        if (not greedy) and np.random.random() < self.epsilon:
            return np.random.randint(self.n_actions)
        s = self._disc(obs)
        if s not in self.q_table:
            return np.random.randint(self.n_actions)
        return int(np.argmax(self.q_table[s]))

    def update(self, obs, action, reward, next_obs, done):
        s  = self._disc(obs)
        s2 = self._disc(next_obs)
        if s  not in self.q_table: self.q_table[s]  = np.zeros(self.n_actions)
        if s2 not in self.q_table: self.q_table[s2] = np.zeros(self.n_actions)

        target = reward + (0 if done else self.gamma * np.max(self.q_table[s2]))
        self.q_table[s][action] += self.lr * (target - self.q_table[s][action])
        if self.epsilon > self.epsilon_min:
            self.epsilon *= self.epsilon_decay


def train_qlearning(n_episodes=2000):
    env   = StudentEnv()
    agent = QLearningAgent()
    rewards = []

    for ep in range(n_episodes):
        obs, _ = env.reset()
        total  = 0
        for _ in range(env.max_steps):
            a = agent.get_action(obs)
            next_obs, r, term, trunc, _ = env.step(a)
            agent.update(obs, a, r, next_obs, term or trunc)
            obs = next_obs
            total += r
            if term or trunc:
                break
        rewards.append(total)

    avg = np.mean(rewards[-200:])
    print(f"Q-Learning done — final avg reward (last 200 eps): {avg:.2f}")
    print(f"Q-table states: {len(agent.q_table)}")
    return agent, rewards


# ─────────────────────────────────────────────────────────────
#  2. DQN — pure NumPy, no external library needed
# ─────────────────────────────────────────────────────────────
class DQNAgent:
    """2-layer neural network DQN in pure NumPy (no PyTorch/TF needed)."""

    def __init__(self, state_dim=5, n_actions=3, lr=0.001, gamma=0.95,
                 epsilon=1.0, epsilon_decay=0.997, epsilon_min=0.05,
                 buffer_size=5000, batch_size=64):
        self.n_actions     = n_actions
        self.lr            = lr
        self.gamma         = gamma
        self.epsilon       = epsilon
        self.epsilon_decay = epsilon_decay
        self.epsilon_min   = epsilon_min
        self.batch_size    = batch_size
        self.buffer        = []
        self.buffer_size   = buffer_size

        rng = np.random.default_rng(42)
        self.W1 = rng.normal(0, 0.1, (state_dim, 64)).astype(np.float32)
        self.b1 = np.zeros(64,       dtype=np.float32)
        self.W2 = rng.normal(0, 0.1, (64, 32)).astype(np.float32)
        self.b2 = np.zeros(32,       dtype=np.float32)
        self.W3 = rng.normal(0, 0.1, (32, n_actions)).astype(np.float32)
        self.b3 = np.zeros(n_actions, dtype=np.float32)

    def _relu(self, x): return np.maximum(0, x)

    def forward(self, x):
        h1 = self._relu(x @ self.W1 + self.b1)
        h2 = self._relu(h1 @ self.W2 + self.b2)
        return h2 @ self.W3 + self.b3

    def get_action(self, obs, greedy=False):
        if (not greedy) and np.random.random() < self.epsilon:
            return np.random.randint(self.n_actions)
        return int(np.argmax(self.forward(obs.reshape(1, -1))))

    def store(self, obs, a, r, next_obs, done):
        if len(self.buffer) >= self.buffer_size:
            self.buffer.pop(0)
        self.buffer.append((obs, a, r, next_obs, done))

    def train_step(self):
        if len(self.buffer) < self.batch_size:
            return
        idx  = np.random.choice(len(self.buffer), self.batch_size, replace=False)
        batch= [self.buffer[i] for i in idx]
        S    = np.array([b[0] for b in batch], dtype=np.float32)
        A    = np.array([b[1] for b in batch])
        R    = np.array([b[2] for b in batch], dtype=np.float32)
        S2   = np.array([b[3] for b in batch], dtype=np.float32)
        D    = np.array([b[4] for b in batch], dtype=np.float32)

        q_next   = self.forward(S2)
        targets  = R + self.gamma * np.max(q_next, axis=1) * (1 - D)
        q_pred   = self.forward(S)
        err      = q_pred.copy()
        err[np.arange(self.batch_size), A] = targets

        # Backprop
        h1 = self._relu(S  @ self.W1 + self.b1)
        h2 = self._relu(h1 @ self.W2 + self.b2)
        g3 = 2 * (q_pred - err) / self.batch_size
        dW3 = h2.T @ g3;  db3 = g3.sum(0)
        g2  = (g3 @ self.W3.T) * (h2 > 0)
        dW2 = h1.T @ g2;  db2 = g2.sum(0)
        g1  = (g2 @ self.W2.T) * (h1 > 0)
        dW1 = S.T  @ g1;  db1 = g1.sum(0)

        clip = lambda x: np.clip(x, -1, 1)
        self.W3 -= self.lr * clip(dW3); self.b3 -= self.lr * clip(db3)
        self.W2 -= self.lr * clip(dW2); self.b2 -= self.lr * clip(db2)
        self.W1 -= self.lr * clip(dW1); self.b1 -= self.lr * clip(db1)

        if self.epsilon > self.epsilon_min:
            self.epsilon *= self.epsilon_decay

    def save(self, path):
        np.savez(path, W1=self.W1, b1=self.b1, W2=self.W2,
                 b2=self.b2, W3=self.W3, b3=self.b3)

    def load(self, path):
        d = np.load(str(path) + ".npz")
        self.W1,self.b1,self.W2,self.b2,self.W3,self.b3 = (
            d["W1"],d["b1"],d["W2"],d["b2"],d["W3"],d["b3"])


def train_dqn(n_episodes=2000):
    env   = StudentEnv()
    agent = DQNAgent()
    rewards = []

    for ep in range(n_episodes):
        obs, _ = env.reset()
        total  = 0
        for _ in range(env.max_steps):
            a = agent.get_action(obs)
            next_obs, r, term, trunc, _ = env.step(a)
            agent.store(obs, a, r, next_obs, term or trunc)
            agent.train_step()
            obs = next_obs
            total += r
            if term or trunc:
                break
        rewards.append(total)

    avg = np.mean(rewards[-200:])
    print(f"DQN done       — final avg reward (last 200 eps): {avg:.2f}")
    agent.save(str(MODELS / "rl_dqn_weights"))
    print(f"DQN weights saved → {MODELS/'rl_dqn_weights.npz'}")
    return agent, rewards


# ─────────────────────────────────────────────────────────────
#  Reward curves plot
# ─────────────────────────────────────────────────────────────
def smooth(arr, w=50):
    return np.convolve(arr, np.ones(w)/w, mode="valid")

def plot_reward_curves(ql_rewards, dqn_rewards):
    fig, axes = plt.subplots(1, 2, figsize=(14, 4))

    for ax, rewards, color, title in [
        (axes[0], ql_rewards,  "#1A73E8", "Q-Learning"),
        (axes[1], dqn_rewards, "#34A853", "DQN (Neural Network)"),
    ]:
        s = smooth(rewards)
        ax.plot(rewards, alpha=0.25, color=color)
        ax.plot(range(len(s)), s, color=color, linewidth=2, label="Smoothed (50ep)")
        avg = np.mean(rewards[-200:])
        ax.axhline(avg, color="red", linestyle="--", label=f"Final avg: {avg:.1f}")
        ax.set_title(f"{title} — Reward Convergence", fontsize=12, fontweight="bold")
        ax.set_xlabel("Episode"); ax.set_ylabel("Total Reward")
        ax.legend(fontsize=9)

    plt.suptitle("RL Agent Training Curves — Q-Learning vs DQN", fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.savefig(FIGURES / "14_rl_reward_curves.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("Saved: 14_rl_reward_curves.png")


# ─────────────────────────────────────────────────────────────
#  Policy evaluation
# ─────────────────────────────────────────────────────────────
def evaluate_policy(agent, n_episodes=100, use_dqn=False):
    env = StudentEnv(seed=99)
    rewards, improvements = [], []

    for _ in range(n_episodes):
        obs, _ = env.reset()
        total, scores = 0, []
        for _ in range(env.max_steps):
            a = agent.get_action(obs, greedy=True)
            obs, r, term, trunc, info = env.step(a)
            total += r
            scores.append(info["quiz_score"])
            if term or trunc:
                break
        rewards.append(total)
        if len(scores) >= 2:
            improvements.append(scores[-1] - scores[0])

    label = "DQN" if use_dqn else "Q-Learning"
    print(f"{label} Policy Eval ({n_episodes} eps):")
    print(f"  Avg reward      : {np.mean(rewards):.2f} ± {np.std(rewards):.2f}")
    print(f"  Avg quiz improv : {np.mean(improvements):.3f}")
    return rewards, improvements


# ─────────────────────────────────────────────────────────────
#  Comparison bar chart
# ─────────────────────────────────────────────────────────────
def plot_comparison(ql_eval, dqn_eval):
    labels   = ["Q-Learning", "DQN"]
    rewards  = [np.mean(ql_eval[0]),  np.mean(dqn_eval[0])]
    improvs  = [np.mean(ql_eval[1]),  np.mean(dqn_eval[1])]

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    colors = ["#1A73E8", "#34A853"]

    for ax, vals, title, ylabel in [
        (axes[0], rewards, "Avg Cumulative Reward", "Reward"),
        (axes[1], improvs, "Avg Quiz Improvement", "Quiz Score Improvement"),
    ]:
        bars = ax.bar(labels, vals, color=colors, edgecolor="white", width=0.4)
        for bar, v in zip(bars, vals):
            ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.002,
                    f"{v:.3f}", ha="center", fontsize=11, fontweight="bold")
        ax.set_title(title, fontsize=12, fontweight="bold")
        ax.set_ylabel(ylabel)

    plt.suptitle("Q-Learning vs DQN — Policy Comparison", fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.savefig(FIGURES / "15_rl_comparison.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("Saved: 15_rl_comparison.png")


def run():
    print("\n=== PHASE 5: Reinforcement Learning ===\n")

    print("[1/2] Training Q-Learning (2000 episodes)...")
    ql_agent, ql_rewards = train_qlearning(n_episodes=2000)

    print("\n[2/2] Training DQN (2000 episodes, pure NumPy)...")
    dqn_agent, dqn_rewards = train_dqn(n_episodes=2000)

    print("\nPlotting reward curves...")
    plot_reward_curves(ql_rewards, dqn_rewards)

    print("\n--- Evaluating Q-Learning policy ---")
    ql_eval = evaluate_policy(ql_agent, n_episodes=100, use_dqn=False)

    print("\n--- Evaluating DQN policy ---")
    dqn_eval = evaluate_policy(dqn_agent, n_episodes=100, use_dqn=True)

    plot_comparison(ql_eval, dqn_eval)

    results = {
        "Q-Learning": {"avg_reward": round(float(np.mean(ql_eval[0])),3),
                       "avg_improvement": round(float(np.mean(ql_eval[1])),3)},
        "DQN":        {"avg_reward": round(float(np.mean(dqn_eval[0])),3),
                       "avg_improvement": round(float(np.mean(dqn_eval[1])),3)},
    }
    with open(FIGURES.parent / "rl_results.json", "w") as f:
        json.dump(results, f, indent=2)
    print("\nRL results:", results)
    return ql_agent, dqn_agent


if __name__ == "__main__":
    run()
