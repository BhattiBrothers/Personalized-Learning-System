"""
pipeline.py  —  Integration Pipeline
Combines Supervised + Unsupervised + RL modules into one unified
PersonalizedLearningPipeline that processes individual students and batches.
"""

import os, logging
import numpy as np
import pandas as pd
import joblib

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger(__name__)

BASE_DIR    = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_DIR   = os.path.join(BASE_DIR, "models")
RESULTS_DIR = os.path.join(BASE_DIR, "results")
os.makedirs(RESULTS_DIR, exist_ok=True)

SRC_DIR = os.path.dirname(os.path.abspath(__file__))


# ─────────────────────────────────────────────────────────────────────────────
class PersonalizedLearningPipeline:
    """
    End-to-end pipeline:
      1. Preprocessing
      2. Grade prediction  (Supervised)
      3. Student segmentation  (Clustering)
      4. Difficulty recommendation  (RL)
      5. Unified student report generation
    """

    def __init__(self):
        import sys
        sys.path.insert(0, SRC_DIR)
        from preprocessing import DataPipeline, FeatureEngineer, Preprocessor
        from supervised    import SupervisedModel
        from clustering    import ClusteringModel, CLUSTER_PROFILES
        from rl_agent      import QLearningAgent, recommend_difficulty

        self._FeatureEngineer      = FeatureEngineer
        self._Preprocessor         = Preprocessor
        self._DataPipeline         = DataPipeline
        self._SupervisedModel      = SupervisedModel
        self._ClusteringModel      = ClusteringModel
        self._QLearningAgent       = QLearningAgent
        self._recommend_difficulty = recommend_difficulty
        self._CLUSTER_PROFILES     = CLUSTER_PROFILES

        self.data_pipeline   = DataPipeline()
        self.supervised      = None
        self.clustering      = None
        self.rl_agent        = None
        self.feature_names   = None
        self.preprocessor    = None
        self._trained        = False

    # ── Full training run ────────────────────────────────────────────────────
    def fit(self, data_path: str = None, rl_episodes: int = 5000):
        """Train all three components end-to-end."""
        from rl_agent import RLTrainer

        log.info("="*55)
        log.info("  PERSONALIZED LEARNING PIPELINE — TRAINING")
        log.info("="*55)

        # ── 1. Preprocessing ─────────────────────────────────────────────────
        log.info("[1/3] Running data pipeline…")
        dp_path = data_path or os.path.join(BASE_DIR, "data", "raw", "student-mat.csv")
        (X_train, X_test, y_train, y_test,
         self.feature_names, full_df) = self.data_pipeline.run(dp_path)
        self.preprocessor = self.data_pipeline.prep

        # ── 2. Supervised learning ───────────────────────────────────────────
        log.info("[2/3] Training supervised model…")
        self.supervised = self._SupervisedModel()
        self.supervised.train(X_train, y_train, self.feature_names)
        sup_metrics = self.supervised.evaluate(X_test, y_test)

        # ── 3. Clustering ────────────────────────────────────────────────────
        log.info("[3/3a] Training clustering model…")
        self.clustering = self._ClusteringModel()
        labels = self.clustering.train(full_df)
        full_df["cluster"] = labels

        # ── 4. RL Agent ──────────────────────────────────────────────────────
        log.info("[3/3b] Training RL agent (%d episodes)…", rl_episodes)
        trainer = RLTrainer(episodes=rl_episodes)
        self.rl_agent = trainer.train()

        self._trained = True
        log.info("Pipeline training complete.")
        return sup_metrics

    # ── Load pre-trained models ───────────────────────────────────────────────
    def load_models(self):
        self.supervised = self._SupervisedModel.load()
        self.clustering = self._ClusteringModel.load()
        self.rl_agent   = self._QLearningAgent.load()
        self.feature_names = self.supervised.feature_names
        self._trained = True
        log.info("All models loaded from disk.")

    # ── Single student prediction ─────────────────────────────────────────────
    def predict_student(self, student_data: dict) -> dict:
        """
        Given a dict of student features, return a full personalized report.
        student_data keys should match the feature set used during training.
        """
        if not self._trained:
            raise RuntimeError("Call fit() or load_models() first.")

        df = pd.DataFrame([student_data])

        # Feature engineering
        eng = self._FeatureEngineer()
        df  = eng.engineer(df)

        # Encode categoricals (minimal)
        for col in ["school","sex","address","famsize","Pstatus",
                    "schoolsup","famsup","paid","activities","nursery",
                    "higher","internet","romantic"]:
            if col in df.columns:
                from sklearn.preprocessing import LabelEncoder
                df[col] = LabelEncoder().fit_transform(df[col].astype(str))

        if "learning_style" in df.columns:
            styles = ["Visual","Auditory","ReadWrite","Kinesthetic"]
            for s in styles:
                df[f"ls_{s}"] = (df["learning_style"] == s).astype(int)
            df.drop("learning_style", axis=1, inplace=True)

        # Scale
        X = self.preprocessor.transform_new(df, self.feature_names)

        # Supervised prediction
        grade_pred = self.supervised.predict(X)[0]
        grade_prob = self.supervised.predict_proba(X)[0]
        grade_conf = float(np.max(grade_prob) * 100)

        # Clustering
        cluster_id   = int(self.clustering.predict(df)[0])
        cluster_name = self._CLUSTER_PROFILES.get(cluster_id, f"Cluster {cluster_id}")

        # RL recommendation
        eng_score  = float(student_data.get("engagement_index", 0.5))
        quiz_score = float(student_data.get("quiz_score_avg", 50)) / 100.0
        difficulty = self._recommend_difficulty(self.rl_agent, quiz_score, eng_score)

        report = {
            "predicted_grade":       grade_pred,
            "grade_confidence_pct":  round(grade_conf, 1),
            "student_cluster":       cluster_name,
            "cluster_id":            cluster_id,
            "recommended_difficulty": difficulty,
            "engagement_index":      round(eng_score, 3),
            "quiz_score_avg":        round(quiz_score * 100, 1),
        }

        return report

    # ── Batch prediction ──────────────────────────────────────────────────────
    def predict_batch(self, df: pd.DataFrame) -> pd.DataFrame:
        """Process a full DataFrame of students and attach prediction columns."""
        if not self._trained:
            raise RuntimeError("Call fit() or load_models() first.")

        reports = []
        for _, row in df.iterrows():
            try:
                r = self.predict_student(row.to_dict())
            except Exception as e:
                log.warning("Skipping row: %s", e)
                r = {}
            reports.append(r)

        result_df = pd.DataFrame(reports)
        return pd.concat([df.reset_index(drop=True), result_df], axis=1)

    # ── Generate EDA plots ────────────────────────────────────────────────────
    def generate_eda_plots(self, df: pd.DataFrame):
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import seaborn as sns

        # Grade distribution
        if "grade_label" in df.columns:
            fig, ax = plt.subplots(figsize=(7, 5))
            order = ["A", "B", "C", "F"]
            order = [g for g in order if g in df["grade_label"].values]
            counts = df["grade_label"].value_counts()[order]
            ax.bar(counts.index, counts.values, color=["#4CAF50","#2196F3","#FF9800","#F44336"])
            for i, v in enumerate(counts.values):
                ax.text(i, v + 1, str(v), ha="center", fontweight="bold")
            ax.set_title("Grade Distribution")
            ax.set_xlabel("Grade")
            ax.set_ylabel("Count")
            plt.tight_layout()
            path = os.path.join(RESULTS_DIR, "grade_distributions.png")
            fig.savefig(path, dpi=150)
            plt.close(fig)
            log.info("Grade distribution plot saved → %s", path)

        # Correlation heatmap
        num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        corr_cols = [c for c in [
            "G1","G2","G3","studytime","absences","failures",
            "quiz_score_avg","engagement_index","academic_momentum","risk_score"
        ] if c in num_cols]

        if len(corr_cols) >= 4:
            fig, ax = plt.subplots(figsize=(11, 9))
            corr = df[corr_cols].corr()
            mask = np.triu(np.ones_like(corr, dtype=bool))
            sns.heatmap(corr, mask=mask, annot=True, fmt=".2f", cmap="coolwarm",
                        center=0, ax=ax, square=True, linewidths=0.5)
            ax.set_title("Feature Correlation Heatmap")
            plt.tight_layout()
            path = os.path.join(RESULTS_DIR, "correlation_heatmap.png")
            fig.savefig(path, dpi=150)
            plt.close(fig)
            log.info("Correlation heatmap saved → %s", path)


# ─────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    plp = PersonalizedLearningPipeline()
    data_path = os.path.join(BASE_DIR, "data", "raw", "student-mat.csv")
    plp.fit(data_path, rl_episodes=3000)

    sample = {
        "age": 17, "studytime": 3, "failures": 0, "absences": 4,
        "G1": 14.0, "G2": 15.0, "quiz_score_avg": 72,
        "time_on_platform": 55, "video_completion": 80,
        "assignment_score": 70, "engagement_index": 0.72,
    }
    report = plp.predict_student(sample)
    print("\nSample Student Report:")
    for k, v in report.items():
        print(f"  {k:<30}: {v}")
