"""
Phase 5 — Custom RL Environment: StudentEnv
Pure Python implementation (no external gym dependency needed).
The RL agent decides how to adjust content difficulty based on student state.

State  : [perf_level(0-3), cluster_id(0-3), difficulty(0-4), quiz_avg(0-1), consec_fail(0-5)]
Actions: 0=Decrease difficulty, 1=Maintain, 2=Increase difficulty
Reward : based on quiz score improvement and engagement
"""
import numpy as np


class StudentEnv:
    """
    Lightweight RL environment — no gym required.
    Fully compatible API with gymnasium (reset/step/render).
    """

    N_ACTIONS   = 3
    OBS_DIM     = 5
    OBS_LOW     = np.array([0, 0, 0, 0.0, 0], dtype=np.float32)
    OBS_HIGH    = np.array([3, 3, 4, 1.0, 5], dtype=np.float32)

    # Preferred difficulty per cluster
    CLUSTER_DIFFICULTY_PREF = {
        0: 2.5,   # Fast Achiever — likes challenge
        1: 2.0,   # Steady Learner — medium
        2: 1.2,   # Struggling — needs easier content
        3: 1.0,   # Disengaged — very easy to re-engage
    }

    def __init__(self, max_steps=20, seed=42):
        self.max_steps  = max_steps
        self.rng        = np.random.default_rng(seed)
        self.state      = None
        self.step_count = 0

    def _obs(self):
        return np.array(self.state, dtype=np.float32)

    def reset(self, seed=None):
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        perf_level  = int(self.rng.integers(0, 4))
        cluster_id  = int(self.rng.integers(0, 4))
        difficulty  = int(self.rng.integers(1, 4))
        quiz_avg    = float(self.rng.uniform(0.3, 0.9))
        consec_fail = 0
        self.state  = [perf_level, cluster_id, difficulty, quiz_avg, consec_fail]
        self.step_count = 0
        return self._obs(), {}

    def _simulate_quiz(self, difficulty, cluster_id, perf_level):
        pref     = self.CLUSTER_DIFFICULTY_PREF[int(cluster_id)]
        mismatch = abs(difficulty - pref)
        base     = 0.5 + perf_level * 0.12 - mismatch * 0.12
        return float(np.clip(base + self.rng.normal(0, 0.10), 0, 1))

    def step(self, action):
        perf_level, cluster_id, difficulty, quiz_avg, consec_fail = self.state

        if   action == 0: new_diff = max(0, difficulty - 1)
        elif action == 2: new_diff = min(4, difficulty + 1)
        else:             new_diff = int(difficulty)

        new_score   = self._simulate_quiz(new_diff, cluster_id, perf_level)
        improvement = new_score - quiz_avg

        if improvement > 0.10:   reward = 3.0
        elif improvement > 0:    reward = 1.0
        elif improvement > -0.1: reward = -0.5
        else:                    reward = -2.0

        pref = self.CLUSTER_DIFFICULTY_PREF[int(cluster_id)]
        if abs(new_diff - pref) > 2:
            reward -= 1.5

        new_consec  = int(consec_fail + 1) if new_score < 0.4 else 0
        self.state  = [perf_level, cluster_id, new_diff, new_score, new_consec]
        self.step_count += 1

        terminated = bool(new_consec >= 5)
        truncated  = bool(self.step_count >= self.max_steps)
        info = {"quiz_score": new_score, "improvement": improvement, "difficulty": new_diff}
        return self._obs(), reward, terminated, truncated, info

    def render(self):
        p, c, d, q, f = self.state
        print(f"Step {self.step_count}: perf={int(p)} cluster={int(c)} "
              f"diff={int(d)} quiz={q:.2f} consec_fail={int(f)}")


if __name__ == "__main__":
    env = StudentEnv()
    obs, _ = env.reset()
    print("Initial obs:", obs)
    for _ in range(5):
        action = int(np.random.randint(0, 3))
        obs, reward, terminated, truncated, info = env.step(action)
        env.render()
        print(f"  Action={action}, Reward={reward:.2f}, info={info}")
        if terminated or truncated:
            break
    print("Environment OK")
