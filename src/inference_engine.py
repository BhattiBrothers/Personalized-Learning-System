"""
Phase 6 — Unified Inference Engine
Takes raw student features → runs all 3 models → returns complete StudentProfile.
This is the single entry point used by both the API and the Dashboard.
"""
import numpy as np
import pandas as pd
import joblib, json
from pathlib import Path
from dataclasses import dataclass, asdict
from typing import Optional
import sys
sys.path.insert(0, str(Path(__file__).parent))
from config import (DATA_PROC, MODELS, CLUSTER_LABELS,
                    DIFFICULTY_LABELS, GRADE_MAP, TARGET_COL)
from rl_env import StudentEnv
from rl_agent import DQNAgent


@dataclass
class StudentProfile:
    """Complete output from the inference engine for one student."""
    predicted_grade:     str
    grade_probabilities: dict      # {"Fail": 0.05, "Pass": 0.10, ...}
    top_confidence:      float     # confidence of top prediction
    cluster_id:          int
    cluster_label:       str
    cluster_description: str
    recommended_action:  str       # "Decrease" / "Maintain" / "Increase"
    recommended_difficulty: int    # 0-4
    difficulty_label:    str
    top_risk_factors:    list      # top 3 feature names driving the prediction
    engagement_score:    float
    risk_flag:           int


CLUSTER_DESCRIPTIONS = {
    "Fast Achiever":   "High engagement, low absences, consistent high performance. Ready for challenging content.",
    "Steady Learner":  "Average engagement, regular attendance, moderate consistency. Benefits from steady progression.",
    "Struggling":      "Low engagement, elevated absences, inconsistent quiz performance. Needs additional support.",
    "Disengaged":      "Very low activity, many missed sessions. Immediate motivational intervention recommended.",
}

ACTION_LABELS = {0: "Decrease", 1: "Maintain", 2: "Increase"}

# ── Feature engineering (must match preprocessing.py) ────────────────────────
BINARY_COLS  = ["schoolsup","famsup","paid","activities","nursery",
                "higher","internet","romantic"]
NOMINAL_COLS = ["school","sex","address","famsize","Pstatus",
                "Mjob","Fjob","reason","guardian"]

def _engineer(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["engagement_score"] = (
          df.get("studytime", pd.Series([2]*len(df))) * 3
        - df.get("absences",  pd.Series([4]*len(df))) * 0.3
        + df.get("activities","no").map({"yes":2,"no":0}) if isinstance(df.get("activities","no"), str) else 2
        + df.get("internet","yes").map({"yes":1,"no":0}) if isinstance(df.get("internet","yes"), str) else 1
        + df.get("freetime", pd.Series([3]*len(df))) * 0.5
    )
    df["consistency_score"] = (20 - (df.get("G2", pd.Series([15]*len(df)))
                                   - df.get("G1", pd.Series([14]*len(df)))).abs())
    df["support_index"] = (
          df.get("famrel", pd.Series([4]*len(df)))
        + df.get("schoolsup","no").map({"yes":2,"no":0}) if isinstance(df.get("schoolsup","no"), str) else 0
        + df.get("famsup","yes").map({"yes":1,"no":0}) if isinstance(df.get("famsup","yes"), str) else 1
    )
    df["risk_flag"] = (
        (df.get("failures", pd.Series([0]*len(df))) > 0) |
        (df.get("absences",  pd.Series([4]*len(df))) > 15)
    ).astype(int)
    return df


class InferenceEngine:

    def __init__(self):
        self._load_models()
        self._load_metadata()

    def _load_models(self):
        self.classifier   = joblib.load(MODELS / "best_classifier.pkl")
        self.label_encoder= joblib.load(MODELS / "label_encoder.pkl")
        self.scaler       = joblib.load(MODELS / "scaler.pkl")
        self.kmeans       = joblib.load(MODELS / "kmeans_model.pkl")
        self.dqn_agent    = DQNAgent(state_dim=5, n_actions=3)
        self.dqn_agent.load(str(MODELS / "rl_dqn_weights"))

    def _load_metadata(self):
        with open(DATA_PROC / "feature_names.json") as f:
            self.feature_names = json.load(f)

        # Cluster label map (from a saved run; we rebuild it from kmeans cluster ordering)
        self.cluster_label_map = {i: CLUSTER_LABELS[i] for i in range(4)}

    def _build_feature_vector(self, raw: dict) -> pd.DataFrame:
        """Convert raw input dict → scaled feature vector matching the 54 training columns."""
        r = {k: v for k, v in raw.items()}

        # Binary encode yes/no → 1/0
        for col in BINARY_COLS:
            if col in r:
                r[col] = 1 if str(r[col]).lower() == "yes" else 0

        # Feature engineering
        r["engagement_score"] = (
            float(r.get("studytime", 2)) * 3
            - float(r.get("absences", 4)) * 0.3
            + float(r.get("activities", 0)) * 2
            + float(r.get("internet", 1))
            + float(r.get("freetime", 3)) * 0.5
        )
        r["consistency_score"] = float(20 - abs(
            float(r.get("G2", 15)) - float(r.get("G1", 14))
        ))
        r["support_index"] = (
            float(r.get("famrel", 4))
            + float(r.get("schoolsup", 0)) * 2
            + float(r.get("famsup", 1))
        )
        r["risk_flag"] = int(
            float(r.get("failures", 0)) > 0 or float(r.get("absences", 4)) > 15
        )

        # Manually expand nominal columns → one-hot (matches pd.get_dummies used at train time)
        NOMINAL_VALUES = {
            "school":   ["GP", "MS"],
            "sex":      ["F", "M"],
            "address":  ["R", "U"],
            "famsize":  ["GT3", "LE3"],
            "Pstatus":  ["A", "T"],
            "Mjob":     ["at_home", "health", "other", "services", "teacher"],
            "Fjob":     ["at_home", "health", "other", "services", "teacher"],
            "reason":   ["course", "home", "other", "reputation"],
            "guardian": ["father", "mother", "other"],
        }
        for col, categories in NOMINAL_VALUES.items():
            val = str(r.pop(col, "")).strip()
            for cat in categories:
                r[f"{col}_{cat}"] = 1 if val == cat else 0

        # Build full 54-column vector aligned to training feature order
        vec = {col: float(r.get(col, 0)) for col in self.feature_names}
        row = pd.DataFrame([vec])

        # Scaler was fit only on its 27 numeric columns — scale only those
        num_cols = list(self.scaler.feature_names_in_)
        row[num_cols] = self.scaler.transform(row[num_cols])
        return row

    def predict(self, raw: dict) -> StudentProfile:
        X = self._build_feature_vector(raw)

        # ── 1. Performance prediction ─────────────────────────────────────────
        proba_enc  = self.classifier.predict_proba(X)[0]
        classes    = self.label_encoder.classes_      # ["Distinction","Fail","Merit","Pass"]
        grade_prob = {c: round(float(p), 3) for c, p in zip(classes, proba_enc)}
        pred_grade = classes[int(np.argmax(proba_enc))]
        confidence = float(np.max(proba_enc))

        # ── 2. Learning style cluster ─────────────────────────────────────────
        cluster_features = [c for c in [
            "studytime","freetime","goout","health","absences",
            "engagement_score","consistency_score","support_index",
            "famrel","Dalc","Walc","traveltime","activities","internet","romantic"
        ] if c in self.feature_names]

        X_cluster = X[cluster_features]
        cluster_id_raw = int(self.kmeans.predict(X_cluster)[0])
        # Use the same label mapping as training: map by rank
        cluster_id = cluster_id_raw % 4
        cluster_label = self.cluster_label_map.get(cluster_id, "Steady Learner")

        # ── 3. RL difficulty recommendation ──────────────────────────────────
        perf_level_map = {"Fail": 0, "Pass": 1, "Merit": 2, "Distinction": 3}
        perf_level     = perf_level_map.get(pred_grade, 1)
        current_diff   = raw.get("current_difficulty", 2)
        quiz_avg       = raw.get("quiz_avg", 0.6)
        consec_fail    = raw.get("consec_fail", 0)

        rl_obs = np.array([perf_level, cluster_id, current_difficulty := current_diff,
                           quiz_avg, consec_fail], dtype=np.float32)
        rl_action = self.dqn_agent.get_action(rl_obs, greedy=True)

        if   rl_action == 0: new_diff = max(0, current_difficulty - 1)
        elif rl_action == 2: new_diff = min(4, current_difficulty + 1)
        else:                new_diff = current_difficulty

        # ── 4. Top risk factors ───────────────────────────────────────────────
        risk_factors = []
        vals = raw.copy()
        if vals.get("failures", 0) > 0:   risk_factors.append("Past failures")
        if vals.get("absences", 0) > 15:   risk_factors.append("High absences")
        if vals.get("studytime", 2) <= 1:  risk_factors.append("Low study time")
        if vals.get("famrel", 3) <= 2:     risk_factors.append("Weak family relations")
        if not risk_factors:               risk_factors.append("No major risk factors")

        eng_score = float(X["engagement_score"].values[0])
        risk_flag = int((vals.get("failures", 0) > 0) or (vals.get("absences", 4) > 15))

        return StudentProfile(
            predicted_grade     = pred_grade,
            grade_probabilities = grade_prob,
            top_confidence      = round(confidence, 3),
            cluster_id          = cluster_id,
            cluster_label       = cluster_label,
            cluster_description = CLUSTER_DESCRIPTIONS.get(cluster_label, ""),
            recommended_action  = ACTION_LABELS[rl_action],
            recommended_difficulty = new_diff,
            difficulty_label    = DIFFICULTY_LABELS.get(new_diff, "Medium"),
            top_risk_factors    = risk_factors[:3],
            engagement_score    = round(eng_score, 2),
            risk_flag           = risk_flag,
        )


# Singleton
_engine: Optional[InferenceEngine] = None

def get_engine() -> InferenceEngine:
    global _engine
    if _engine is None:
        _engine = InferenceEngine()
    return _engine


if __name__ == "__main__":
    engine = get_engine()

    test_student = {
        "school": "GP", "sex": "F", "age": 17,
        "address": "U", "famsize": "GT3", "Pstatus": "T",
        "Medu": 3, "Fedu": 2,
        "Mjob": "teacher", "Fjob": "services",
        "reason": "course", "guardian": "mother",
        "traveltime": 1, "studytime": 3, "failures": 0,
        "schoolsup": "no", "famsup": "yes", "paid": "no",
        "activities": "yes", "nursery": "yes", "higher": "yes",
        "internet": "yes", "romantic": "no",
        "famrel": 4, "freetime": 3, "goout": 2,
        "Dalc": 1, "Walc": 1, "health": 5,
        "absences": 3, "G1": 15, "G2": 16,
        "current_difficulty": 2, "quiz_avg": 0.72,
    }

    profile = engine.predict(test_student)
    print("\n=== STUDENT PROFILE ===")
    for k, v in asdict(profile).items():
        print(f"  {k:28s}: {v}")
