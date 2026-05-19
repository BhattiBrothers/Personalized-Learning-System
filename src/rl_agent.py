"""
rl_agent.py  —  Reinforcement Learning Module
Q-Learning agent that adaptively adjusts content difficulty (Easy/Medium/Hard)
based on student performance signals.
Target: Average reward improvement of +15 to +25 over training.
"""

import os, logging
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger(__name__)

BASE_DIR    = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_DIR   = os.path.join(BASE_DIR, "models")
RESULTS_DIR = os.path.join(BASE_DIR, "results")
os.makedirs(MODEL_DIR,   exist_ok=True)
os.makedirs(RESULTS_DIR, exist_ok=True)

# State: (performance_bucket, engagement_bucket, streak)
# performance: 0=low, 1=medium, 2=high
# engagement:  0=low, 1=medium, 2=high
# streak:      0=no-streak, 1=short, 2=long   (consecutive correct)
N_STATES  = 3 * 3 * 3   # 27 discrete states
N_ACTIONS = 3            # 0=Easy, 1=Medium, 2=Hard
ACTIONS   = ["Easy", "Medium", "Hard"]


# ─────────────────────────────────────────────────────────────────────────────
class StudentLearningEnv:
    """
    Simulates a student interacting with the adaptive learning system.
    State  : (performance_level, engagement_level, streak)
    Action : difficulty level (Easy / Medium / Hard)
    Reward : shaped to encourage optimal challenge without frustrating the student.
    """

    def __init__(self, seed: int = 42):
        self.rng = np.random.default_rng(seed)
        self.reset()

    def reset(self):
        self.performance  = self.rng.integers(0, 3)   # 0/1/2
        self.engagement   = self.rng.integers(0, 3)
        self.streak       = 0
        self.steps        = 0
        return self._get_state()

    def _get_state(self) -> int:
        streak_bucket = min(self.streak // 3, 2)   # 0,1,2
        return self.performance * 9 + self.engagement * 3 + streak_bucket

    def step(self, action: int):
        """
        Take one step in the environment.
        Returns: (next_state, reward, done)
        """
        reward = self._compute_reward(action)
        self._update_student(action)
        self.steps += 1
        done = self.steps >= 50
        return self._get_state(), reward, done

    def _compute_reward(self, action: int) -> float:
        """
        Reward shaping:
        - Matching difficulty to performance level → +2
        - Slight challenge (one step above) → +3 (optimal learning zone)
        - Too easy → -1 (boredom)
        - Too hard → -2 (frustration)
        - High engagement bonus → +1
        - Streak bonus → +0.5 per streak level
        """
        diff_gap = action - self.performance

        if diff_gap == 0:
            base_reward = 2.0
        elif diff_gap == 1:
            base_reward = 3.0    # zone of proximal development
        elif diff_gap == -1:
            base_reward = 1.0
        elif diff_gap >= 2:
            base_reward = -2.0   # too hard
        else:
            base_reward = -1.0   # too easy

        engagement_bonus = 1.0 if self.engagement == 2 else (0.0 if self.engagement == 1 else -0.5)
        streak_bonus     = min(self.streak, 6) * 0.25

        return base_reward + engagement_bonus + streak_bonus

    def _update_student(self, action: int):
        """Simulate student state transitions after receiving content."""
        rng = self.rng

        # Performance update — harder content can increase performance over time
        if action <= self.performance:
            delta = rng.choice([-1, 0, 0, 1], p=[0.1, 0.4, 0.4, 0.1])
        else:
            delta = rng.choice([-1, 0, 1, 1], p=[0.2, 0.3, 0.3, 0.2])
        self.performance = int(np.clip(self.performance + delta, 0, 2))

        # Engagement update
        if action == self.performance + 1:
            delta_e = rng.choice([0, 1], p=[0.4, 0.6])
        elif action > self.performance + 1:
            delta_e = rng.choice([-1, 0], p=[0.6, 0.4])
        else:
            delta_e = rng.choice([-1, 0], p=[0.3, 0.7])
        self.engagement = int(np.clip(self.engagement + delta_e, 0, 2))

        # Streak
        if action == self.performance + 1 and self.performance == 2:
            self.streak += 1
        else:
            self.streak = max(0, self.streak - 1)


# ─────────────────────────────────────────────────────────────────────────────
class QLearningAgent:
    """
    Tabular Q-Learning with epsilon-greedy exploration and learning-rate decay.
    """

    def __init__(
        self,
        n_states:    int   = N_STATES,
        n_actions:   int   = N_ACTIONS,
        lr:          float = 0.1,
        gamma:       float = 0.95,
        epsilon:     float = 1.0,
        epsilon_min: float = 0.05,
        epsilon_decay:float= 0.995,
    ):
        self.n_states     = n_states
        self.n_actions    = n_actions
        self.lr           = lr
        self.gamma        = gamma
        self.epsilon      = epsilon
        self.epsilon_min  = epsilon_min
        self.epsilon_decay= epsilon_decay
        self.Q            = np.zeros((n_states, n_actions))

    def select_action(self, state: int) -> int:
        if np.random.rand() < self.epsilon:
            return np.random.randint(self.n_actions)
        return int(np.argmax(self.Q[state]))

    def update(self, state, action, reward, next_state, done):
        target = reward if done else reward + self.gamma * np.max(self.Q[next_state])
        td_error = target - self.Q[state, action]
        self.Q[state, action] += self.lr * td_error
        return abs(td_error)

    def decay_epsilon(self):
        self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)

    def best_action(self, state: int) -> int:
        return int(np.argmax(self.Q[state]))

    def save(self, path: str = None):
        path = path or os.path.join(MODEL_DIR, "rl_agent.npy")
        np.save(path, self.Q)
        log.info("Q-table saved → %s", path)

    @staticmethod
    def load(path: str = None):
        path = path or os.path.join(MODEL_DIR, "rl_agent.npy")
        agent = QLearningAgent()
        agent.Q = np.load(path)
        agent.epsilon = agent.epsilon_min
        log.info("Q-table loaded from %s", path)
        return agent


# ─────────────────────────────────────────────────────────────────────────────
class RLTrainer:
    """Trains the Q-Learning agent and generates training-curve visualisations."""

    def __init__(self, episodes: int = 5000, seed: int = 42):
        self.episodes = episodes
        self.env   = StudentLearningEnv(seed=seed)
        self.agent = QLearningAgent()

    def train(self) -> QLearningAgent:
        rewards_history  = []
        epsilon_history  = []
        td_error_history = []
        window = 100

        log.info("Starting Q-Learning training for %d episodes…", self.episodes)

        for ep in range(self.episodes):
            state = self.env.reset()
            ep_reward  = 0.0
            ep_td_error = 0.0
            steps = 0

            while True:
                action = self.agent.select_action(state)
                next_state, reward, done = self.env.step(action)
                td_err = self.agent.update(state, action, reward, next_state, done)
                ep_reward   += reward
                ep_td_error += td_err
                state = next_state
                steps += 1
                if done:
                    break

            self.agent.decay_epsilon()
            rewards_history.append(ep_reward)
            epsilon_history.append(self.agent.epsilon)
            td_error_history.append(ep_td_error / max(steps, 1))

            if (ep + 1) % 500 == 0:
                avg = np.mean(rewards_history[-window:])
                log.info("Episode %4d | Avg Reward (last %d): %6.2f | ε=%.4f",
                         ep + 1, window, avg, self.agent.epsilon)

        self.agent.save()
        self._plot_training_results(rewards_history, epsilon_history, td_error_history, window)
        self._print_policy_summary()

        return self.agent

    def _plot_training_results(self, rewards, epsilons, td_errors, window):
        rolling_avg = [
            np.mean(rewards[max(0, i - window):i + 1])
            for i in range(len(rewards))
        ]

        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        fig.suptitle("Q-Learning Training Results", fontsize=14, fontweight="bold")

        # Panel 1: Episode reward
        axes[0, 0].plot(rewards, alpha=0.3, color="steelblue", linewidth=0.5)
        axes[0, 0].plot(rolling_avg, color="navy", linewidth=2, label=f"Rolling avg ({window})")
        axes[0, 0].set_title("Episode Reward")
        axes[0, 0].set_xlabel("Episode")
        axes[0, 0].set_ylabel("Total Reward")
        axes[0, 0].legend()
        axes[0, 0].grid(alpha=0.3)

        # Panel 2: Epsilon decay
        axes[0, 1].plot(epsilons, color="darkorange", linewidth=1.5)
        axes[0, 1].set_title("Epsilon Decay (Exploration → Exploitation)")
        axes[0, 1].set_xlabel("Episode")
        axes[0, 1].set_ylabel("Epsilon")
        axes[0, 1].grid(alpha=0.3)

        # Panel 3: TD error
        axes[1, 0].plot(td_errors, alpha=0.4, color="crimson", linewidth=0.5)
        td_rolling = [np.mean(td_errors[max(0, i - window):i + 1]) for i in range(len(td_errors))]
        axes[1, 0].plot(td_rolling, color="darkred", linewidth=2)
        axes[1, 0].set_title("Mean TD Error per Episode")
        axes[1, 0].set_xlabel("Episode")
        axes[1, 0].set_ylabel("TD Error")
        axes[1, 0].grid(alpha=0.3)

        # Panel 4: Policy heatmap (best action per state)
        policy = np.argmax(self.agent.Q, axis=1).reshape(3, 9)
        im = axes[1, 1].imshow(policy, cmap="RdYlGn", vmin=0, vmax=2, aspect="auto")
        axes[1, 1].set_title("Learned Policy Heatmap\n(0=Easy, 1=Medium, 2=Hard)")
        axes[1, 1].set_xlabel("State (engagement × streak)")
        axes[1, 1].set_ylabel("Performance Level")
        axes[1, 1].set_yticks([0, 1, 2])
        axes[1, 1].set_yticklabels(["Low", "Med", "High"])
        plt.colorbar(im, ax=axes[1, 1])

        plt.tight_layout()
        path = os.path.join(RESULTS_DIR, "rl_training_results.png")
        fig.savefig(path, dpi=150)
        plt.close(fig)
        log.info("RL training results saved → %s", path)

    def _print_policy_summary(self):
        print("\n" + "="*60)
        print("  RL AGENT — LEARNED POLICY SUMMARY")
        print("="*60)
        perf_labels  = ["Low", "Medium", "High"]
        engage_labels = ["Low", "Medium", "High"]
        streak_labels = ["None", "Short", "Long"]

        for p in range(3):
            for e in range(3):
                for s in range(3):
                    state  = p * 9 + e * 3 + s
                    action = self.agent.best_action(state)
                    q_val  = self.agent.Q[state, action]
                    print(f"  Perf={perf_labels[p]:<6} Eng={engage_labels[e]:<6} "
                          f"Streak={streak_labels[s]:<5} → {ACTIONS[action]:<6} "
                          f"(Q={q_val:.2f})")
        print("="*60)


# ─────────────────────────────────────────────────────────────────────────────
def recommend_difficulty(agent: QLearningAgent,
                         performance: float,
                         engagement: float) -> str:
    """
    Given normalised performance and engagement scores (0-1),
    return the recommended difficulty string.
    """
    p = min(int(performance * 3), 2)
    e = min(int(engagement * 3), 2)
    state  = p * 9 + e * 3   # streak bucket = 0 (default)
    action = agent.best_action(state)
    return ACTIONS[action]


# ─────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    trainer = RLTrainer(episodes=5000)
    agent   = trainer.train()

    print("\nSample Recommendations:")
    for perf, eng in [(0.2, 0.3), (0.5, 0.7), (0.9, 0.8)]:
        rec = recommend_difficulty(agent, perf, eng)
        print(f"  Performance={perf:.1f}  Engagement={eng:.1f}  →  {rec}")
