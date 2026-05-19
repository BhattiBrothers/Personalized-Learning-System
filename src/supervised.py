"""
supervised.py  —  Supervised Learning Module
Random Forest + XGBoost ensemble for student grade prediction.
Target: >= 85% accuracy on 4-class grade labels (A/B/C/F).
"""

import os, logging
import numpy as np
import pandas as pd
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, VotingClassifier
from sklearn.model_selection import GridSearchCV, cross_val_score
from sklearn.metrics import (
    accuracy_score, classification_report, confusion_matrix, f1_score
)
from xgboost import XGBClassifier
from sklearn.preprocessing import LabelEncoder
from imblearn.over_sampling import SMOTE

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger(__name__)

BASE_DIR    = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_DIR   = os.path.join(BASE_DIR, "models")
RESULTS_DIR = os.path.join(BASE_DIR, "results")
os.makedirs(MODEL_DIR,   exist_ok=True)
os.makedirs(RESULTS_DIR, exist_ok=True)


# ─────────────────────────────────────────────────────────────────────────────
class SupervisedModel:
    """Trains an ensemble (RF + XGBoost + GBM) for grade-label classification."""

    GRADE_ORDER = ["A", "B", "C", "F"]

    def __init__(self):
        self.le      = LabelEncoder()
        self.model   = None
        self.feature_names = None

    # ── Model definitions ────────────────────────────────────────────────────
    def _build_rf(self):
        return RandomForestClassifier(
            n_estimators=300, max_depth=None, min_samples_split=2,
            min_samples_leaf=1, class_weight="balanced",
            random_state=42, n_jobs=-1
        )

    def _build_xgb(self, n_classes):
        return XGBClassifier(
            n_estimators=300, max_depth=6, learning_rate=0.05,
            subsample=0.85, colsample_bytree=0.85,
            min_child_weight=1, gamma=0,
            eval_metric="mlogloss",
            random_state=42, n_jobs=-1
        )

    def _build_gbm(self):
        return GradientBoostingClassifier(
            n_estimators=200, max_depth=4, learning_rate=0.08,
            subsample=0.85, min_samples_split=2, random_state=42
        )

    # ── Training ─────────────────────────────────────────────────────────────
    def train(self, X_train, y_train, feature_names, tune: bool = False):
        self.feature_names = feature_names
        y_enc = self.le.fit_transform(y_train)
        n_classes = len(self.le.classes_)

        log.info("Training ensemble — %d samples, %d features, %d classes",
                 len(X_train), X_train.shape[1], n_classes)

        # Apply SMOTE to balance class distribution
        try:
            sm = SMOTE(random_state=42, k_neighbors=min(3, min(
                np.bincount(y_enc)[np.bincount(y_enc) > 0]) - 1))
            X_train, y_enc = sm.fit_resample(X_train, y_enc)
            log.info("SMOTE applied — balanced training size: %d", len(X_train))
        except Exception as e:
            log.warning("SMOTE skipped: %s", e)

        rf  = self._build_rf()
        xgb = self._build_xgb(n_classes)
        gbm = self._build_gbm()

        if tune:
            rf = self._tune_rf(X_train, y_enc, rf)

        # Soft-voting ensemble
        self.model = VotingClassifier(
            estimators=[("rf", rf), ("xgb", xgb), ("gbm", gbm)],
            voting="soft", n_jobs=-1
        )
        self.model.fit(X_train, y_enc)

        # Cross-val sanity check
        cv_scores = cross_val_score(self.model, X_train, y_enc, cv=5, scoring="accuracy")
        log.info("5-fold CV accuracy: %.3f ± %.3f", cv_scores.mean(), cv_scores.std())

        # Save model
        path = os.path.join(MODEL_DIR, "supervised_model.pkl")
        joblib.dump({"model": self.model, "le": self.le, "features": feature_names}, path)
        log.info("Ensemble model saved → %s", path)

        return self.model

    def _tune_rf(self, X, y, rf):
        log.info("Tuning RandomForest with GridSearchCV (this may take a minute)…")
        param_grid = {
            "n_estimators": [100, 200],
            "max_depth":    [None, 10],
            "min_samples_split": [2, 4],
        }
        gs = GridSearchCV(rf, param_grid, cv=3, scoring="accuracy", n_jobs=-1)
        gs.fit(X, y)
        log.info("Best RF params: %s | CV acc: %.3f", gs.best_params_, gs.best_score_)
        return gs.best_estimator_

    # ── Evaluation ───────────────────────────────────────────────────────────
    def evaluate(self, X_test, y_test):
        y_enc  = self.le.transform(y_test)
        y_pred = self.model.predict(X_test)

        acc = accuracy_score(y_enc, y_pred)
        f1  = f1_score(y_enc, y_pred, average="weighted")
        log.info("Test Accuracy: %.4f  |  Weighted F1: %.4f", acc, f1)

        present_labels = sorted(set(y_enc) | set(y_pred))
        present_names  = self.le.inverse_transform(present_labels)
        print("\n" + "="*60)
        print("  SUPERVISED LEARNING — EVALUATION RESULTS")
        print("="*60)
        print(f"  Accuracy          : {acc*100:.2f}%")
        print(f"  Weighted F1-Score : {f1:.4f}")
        print("\n  Classification Report:")
        print(classification_report(y_enc, y_pred,
                                    labels=present_labels,
                                    target_names=present_names))
        print("="*60)

        self._plot_confusion_matrix(y_enc, y_pred, present_names)
        self._plot_feature_importance()

        return {"accuracy": acc, "f1": f1}

    # ── Plots ─────────────────────────────────────────────────────────────────
    def _plot_confusion_matrix(self, y_true, y_pred, classes):
        cm = confusion_matrix(y_true, y_pred)
        fig, ax = plt.subplots(figsize=(7, 6))
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                    xticklabels=classes, yticklabels=classes, ax=ax)
        ax.set_xlabel("Predicted Grade")
        ax.set_ylabel("Actual Grade")
        ax.set_title("Confusion Matrix — Grade Prediction")
        plt.tight_layout()
        path = os.path.join(RESULTS_DIR, "confusion_matrix.png")
        fig.savefig(path, dpi=150)
        plt.close(fig)
        log.info("Confusion matrix saved → %s", path)

    def _plot_feature_importance(self):
        rf_model = self.model.estimators_[0]   # VotingClassifier wraps; index 0 is RF
        # For VotingClassifier the fitted estimator is stored directly
        base = rf_model if hasattr(rf_model, "feature_importances_") else rf_model
        importances = base.feature_importances_
        indices = np.argsort(importances)[::-1][:15]

        fig, ax = plt.subplots(figsize=(10, 6))
        ax.bar(range(len(indices)), importances[indices], color="steelblue")
        ax.set_xticks(range(len(indices)))
        ax.set_xticklabels(
            [self.feature_names[i] for i in indices], rotation=45, ha="right"
        )
        ax.set_title("Top 15 Feature Importances (Random Forest)")
        ax.set_ylabel("Importance Score")
        plt.tight_layout()
        path = os.path.join(RESULTS_DIR, "feature_importance.png")
        fig.savefig(path, dpi=150)
        plt.close(fig)
        log.info("Feature importance plot saved → %s", path)

    # ── Inference ─────────────────────────────────────────────────────────────
    def predict(self, X) -> np.ndarray:
        pred_enc = self.model.predict(X)
        return self.le.inverse_transform(pred_enc)

    def predict_proba(self, X) -> np.ndarray:
        return self.model.predict_proba(X)

    @staticmethod
    def load(path: str = None):
        path = path or os.path.join(MODEL_DIR, "supervised_model.pkl")
        bundle = joblib.load(path)
        obj = SupervisedModel()
        obj.model, obj.le, obj.feature_names = bundle["model"], bundle["le"], bundle["features"]
        log.info("Supervised model loaded from %s", path)
        return obj


# ─────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    import sys
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from preprocessing import DataPipeline

    pipeline = DataPipeline()
    data_path = os.path.join(BASE_DIR, "data", "raw", "student-mat.csv")
    X_train, X_test, y_train, y_test, feature_names, _ = pipeline.run(data_path)

    sup = SupervisedModel()
    sup.train(X_train, y_train, feature_names)
    metrics = sup.evaluate(X_test, y_test)
