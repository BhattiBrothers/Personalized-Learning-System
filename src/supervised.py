"""
<<<<<<< HEAD
supervised.py  —  Supervised Learning Module
Random Forest + XGBoost ensemble for student grade prediction.
Target: >= 85% accuracy on 4-class grade labels (A/B/C/F).
"""

import os, logging
import numpy as np
import pandas as pd
import joblib
=======
Phase 3 — Supervised Learning: Student Performance Prediction
Trains multiple classifiers, tunes XGBoost with Optuna,
generates SHAP plots, logs to MLflow, saves best model.
"""
import pandas as pd
import numpy as np
import joblib, json, warnings
>>>>>>> 2b7f9e8 (Initial commit: LuminaLearn AI Pro Suite complete)
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
<<<<<<< HEAD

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
=======
from pathlib import Path

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from sklearn.metrics import (classification_report, accuracy_score,
                              confusion_matrix, f1_score, roc_auc_score)
from sklearn.preprocessing import LabelEncoder, label_binarize
from imblearn.over_sampling import SMOTE
from xgboost import XGBClassifier
import lightgbm as lgb
import optuna
import shap
import mlflow
import mlflow.sklearn

import sys
sys.path.insert(0, str(Path(__file__).parent))
from config import DATA_PROC, MODELS, FIGURES, RANDOM_STATE, TARGET_COL, GRADE_MAP

warnings.filterwarnings("ignore")
optuna.logging.set_verbosity(optuna.logging.WARNING)

FIGURES.mkdir(parents=True, exist_ok=True)
MODELS.mkdir(parents=True, exist_ok=True)

CLASS_ORDER = ["Fail","Pass","Merit","Distinction"]

def load_data():
    train = pd.read_csv(DATA_PROC / "train.csv")
    val   = pd.read_csv(DATA_PROC / "val.csv")
    test  = pd.read_csv(DATA_PROC / "test.csv")

    X_train, y_train = train.drop(TARGET_COL, axis=1), train[TARGET_COL]
    X_val,   y_val   = val.drop(TARGET_COL, axis=1),   val[TARGET_COL]
    X_test,  y_test  = test.drop(TARGET_COL, axis=1),  test[TARGET_COL]

    le = LabelEncoder()
    le.fit(CLASS_ORDER)
    y_train_enc = le.transform(y_train)
    y_val_enc   = le.transform(y_val)
    y_test_enc  = le.transform(y_test)

    # SMOTE — oversample minority classes on train only
    smote = SMOTE(random_state=RANDOM_STATE)
    X_train, y_train_enc = smote.fit_resample(X_train, y_train_enc)
    y_train = le.inverse_transform(y_train_enc)
    print(f"After SMOTE — train size: {len(X_train)} | class dist: {dict(zip(*np.unique(y_train_enc, return_counts=True)))}")

    joblib.dump(le, MODELS / "label_encoder.pkl")
    return (X_train, X_val, X_test,
            y_train, y_val, y_test,
            y_train_enc, y_val_enc, y_test_enc, le)

# ── Baseline models ───────────────────────────────────────────────────────────
def train_baselines(X_train, y_train_enc, X_val, y_val_enc):
    results = {}

    models = {
        "Logistic Regression": LogisticRegression(
            max_iter=1000, class_weight="balanced", random_state=RANDOM_STATE),
        "Random Forest": RandomForestClassifier(
            n_estimators=200, max_depth=8, class_weight="balanced",
            random_state=RANDOM_STATE, n_jobs=-1),
    }

    for name, m in models.items():
        m.fit(X_train, y_train_enc)
        pred = m.predict(X_val)
        acc  = accuracy_score(y_val_enc, pred)
        f1   = f1_score(y_val_enc, pred, average="weighted")
        results[name] = {"model": m, "val_acc": acc, "val_f1": f1}
        print(f"  {name:25s} | Val Acc: {acc:.3f} | Val F1: {f1:.3f}")

    return results

# ── Optuna XGBoost tuning ─────────────────────────────────────────────────────
def tune_xgboost(X_train, y_train_enc, X_val, y_val_enc, n_trials=40):
    def objective(trial):
        params = {
            "n_estimators":      trial.suggest_int("n_estimators", 100, 500),
            "max_depth":         trial.suggest_int("max_depth", 3, 8),
            "learning_rate":     trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
            "subsample":         trial.suggest_float("subsample", 0.6, 1.0),
            "colsample_bytree":  trial.suggest_float("colsample_bytree", 0.6, 1.0),
            "min_child_weight":  trial.suggest_int("min_child_weight", 1, 10),
            "use_label_encoder": False,
            "eval_metric":       "mlogloss",
            "random_state":      RANDOM_STATE,
            "n_jobs":            -1,
        }
        m = XGBClassifier(**params)
        m.fit(X_train, y_train_enc)
        return f1_score(y_val_enc, m.predict(X_val), average="weighted")

    study = optuna.create_study(direction="maximize",
                                sampler=optuna.samplers.TPESampler(seed=RANDOM_STATE))
    study.optimize(objective, n_trials=n_trials, show_progress_bar=False)

    best = XGBClassifier(**study.best_params,
                         use_label_encoder=False,
                         eval_metric="mlogloss",
                         random_state=RANDOM_STATE,
                         n_jobs=-1)
    best.fit(X_train, y_train_enc)
    f1 = f1_score(y_val_enc, best.predict(X_val), average="weighted")
    print(f"  XGBoost (Optuna, {n_trials} trials): Val F1: {f1:.3f} | best params: {study.best_params}")
    return best, study.best_params, f1

def train_lgbm(X_train, y_train_enc, X_val, y_val_enc):
    m = lgb.LGBMClassifier(
        n_estimators=300, learning_rate=0.05, num_leaves=63,
        class_weight="balanced", random_state=RANDOM_STATE, n_jobs=-1,
        verbose=-1
    )
    m.fit(X_train, y_train_enc)
    f1 = f1_score(y_val_enc, m.predict(X_val), average="weighted")
    print(f"  LightGBM:                  Val F1: {f1:.3f}")
    return m, f1

def build_ensemble(lr, rf, xgb, lgbm):
    ens = VotingClassifier(
        estimators=[("rf",rf),("xgb",xgb),("lgbm",lgbm)],
        voting="soft", n_jobs=-1
    )
    return ens

# ── Evaluation plots ──────────────────────────────────────────────────────────
def plot_confusion(y_true, y_pred, title="Confusion Matrix", fname="confusion.png"):
    cm = confusion_matrix(y_true, y_pred)
    cm_pct = cm.astype(float) / cm.sum(axis=1, keepdims=True) * 100

    fig, ax = plt.subplots(figsize=(7, 5))
    sns.heatmap(cm_pct, annot=True, fmt=".1f", cmap="Blues",
                xticklabels=CLASS_ORDER, yticklabels=CLASS_ORDER, ax=ax,
                linewidths=0.5, cbar_kws={"label":"%"})
    ax.set_title(title, fontsize=13, fontweight="bold")
    ax.set_xlabel("Predicted", fontsize=11)
    ax.set_ylabel("Actual", fontsize=11)
    plt.tight_layout()
    plt.savefig(FIGURES / fname, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved: {fname}")

def plot_model_comparison(results):
    names = list(results.keys())
    f1s   = [results[n]["val_f1"] for n in names]

    fig, ax = plt.subplots(figsize=(10, 4))
    bars = ax.barh(names, f1s, color="#1A73E8", edgecolor="white")
    for bar, v in zip(bars, f1s):
        ax.text(bar.get_width()+0.002, bar.get_y()+bar.get_height()/2,
                f"{v:.3f}", va="center", fontsize=9)
    ax.set_xlim(0, 1.1)
    ax.set_xlabel("Weighted F1-Score (Validation Set)")
    ax.set_title("Model Comparison — Validation F1", fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.savefig(FIGURES / "07_model_comparison.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("Saved: 07_model_comparison.png")

def plot_shap(model, X_train, feature_names):
    print("Computing SHAP values (this takes a moment)...")
    explainer = shap.TreeExplainer(model)
    shap_vals  = explainer.shap_values(X_train)
    feat_arr   = np.array(feature_names)

    # Handle multi-class (list of arrays) or 3D array
    if isinstance(shap_vals, list):
        importances = np.mean([np.abs(sv).mean(axis=0) for sv in shap_vals], axis=0)
    elif shap_vals.ndim == 3:
        importances = np.abs(shap_vals).mean(axis=(0, 2))
    else:
        importances = np.abs(shap_vals).mean(axis=0)

    importances = np.array(importances).flatten()
    top_idx  = np.argsort(importances)[-15:]
    top_feat = feat_arr[top_idx].tolist()
    top_imp  = importances[top_idx]

    fig, ax = plt.subplots(figsize=(9, 6))
    bars = ax.barh(top_feat, top_imp, color="#1A73E8", edgecolor="white")
    ax.set_xlabel("Mean |SHAP value|")
    ax.set_title("Top 15 Features — SHAP Global Importance", fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.savefig(FIGURES / "08_shap_importance.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("Saved: 08_shap_importance.png")
    return importances, feature_names

# ── MLflow run ────────────────────────────────────────────────────────────────
def log_to_mlflow(model_name, params, metrics, model):
    # Use explicit local path to avoid Windows URL-encoding issue (%20 in username)
    mlruns_path = str(MODELS.parent / "mlruns").replace("\\", "/")
    mlflow.set_tracking_uri(f"file:///{mlruns_path}")
    mlflow.set_experiment("performance_prediction")
    with mlflow.start_run(run_name=model_name):
        mlflow.log_params(params)
        mlflow.log_metrics(metrics)
        mlflow.sklearn.log_model(model, artifact_path="model")
    print(f"MLflow logged: {model_name} → {mlruns_path}")

def run():
    print("\n=== PHASE 3: Supervised Learning ===\n")
    (X_train, X_val, X_test,
     y_train, y_val, y_test,
     y_train_enc, y_val_enc, y_test_enc, le) = load_data()

    feature_names = list(X_train.columns)
    results = {}

    # --- Baselines ---
    print("[1/4] Training baseline models...")
    baseline_results = train_baselines(X_train, y_train_enc, X_val, y_val_enc)
    results.update(baseline_results)

    # --- XGBoost + Optuna ---
    print("[2/4] Tuning XGBoost with Optuna (40 trials)...")
    xgb_model, xgb_params, xgb_f1 = tune_xgboost(
        X_train, y_train_enc, X_val, y_val_enc, n_trials=40
    )
    results["XGBoost (Optuna)"] = {
        "model": xgb_model, "val_acc": accuracy_score(y_val_enc, xgb_model.predict(X_val)),
        "val_f1": xgb_f1
    }

    # --- LightGBM ---
    print("[3/4] Training LightGBM...")
    lgbm_model, lgbm_f1 = train_lgbm(X_train, y_train_enc, X_val, y_val_enc)
    results["LightGBM"] = {
        "model": lgbm_model,
        "val_acc": accuracy_score(y_val_enc, lgbm_model.predict(X_val)),
        "val_f1": lgbm_f1
    }

    # --- Ensemble ---
    print("[4/4] Building Voting Ensemble (RF + XGB + LGBM)...")
    ens = build_ensemble(
        baseline_results["Logistic Regression"]["model"],
        baseline_results["Random Forest"]["model"],
        xgb_model, lgbm_model
    )
    ens.fit(X_train, y_train_enc)
    ens_f1  = f1_score(y_val_enc,  ens.predict(X_val),  average="weighted")
    ens_acc = accuracy_score(y_val_enc, ens.predict(X_val))
    results["Voting Ensemble"] = {"model": ens, "val_acc": ens_acc, "val_f1": ens_f1}
    print(f"  Voting Ensemble:           Val F1: {ens_f1:.3f}")

    # --- Select best ---
    best_name  = max(results, key=lambda n: results[n]["val_f1"])
    best_model = results[best_name]["model"]
    print(f"\nBest model: {best_name} (Val F1: {results[best_name]['val_f1']:.3f})")

    # --- Test set evaluation ---
    test_pred_enc  = best_model.predict(X_test)
    test_pred      = le.inverse_transform(test_pred_enc)
    test_acc       = accuracy_score(y_test_enc, test_pred_enc)
    test_f1        = f1_score(y_test_enc, test_pred_enc, average="weighted")

    # ROC-AUC (One-vs-Rest, multi-class)
    try:
        test_proba = best_model.predict_proba(X_test)
        y_bin      = label_binarize(y_test_enc, classes=[0,1,2,3])
        test_auc   = roc_auc_score(y_bin, test_proba, multi_class="ovr", average="weighted")
    except Exception:
        test_auc = None

    print(f"\n=== TEST SET RESULTS ({best_name}) ===")
    print(f"  Accuracy : {test_acc:.3f}")
    print(f"  F1 Score : {test_f1:.3f}")
    if test_auc: print(f"  ROC-AUC  : {test_auc:.3f}")
    print(classification_report(y_test, test_pred, target_names=CLASS_ORDER))

    # --- Plots ---
    plot_model_comparison(results)
    plot_confusion(y_test, test_pred, title=f"Test Confusion Matrix — {best_name}", fname="09_confusion_matrix.png")
    plot_shap(xgb_model, X_train, feature_names)

    # --- MLflow ---
    try:
        log_to_mlflow("VotingEnsemble", {"n_models": 3},
                      {"test_acc": test_acc, "test_f1": test_f1}, best_model)
    except Exception as e:
        print(f"MLflow logging skipped: {e}")

    # --- Save model ---
    joblib.dump(best_model, MODELS / "best_classifier.pkl")
    print(f"\nBest model saved → {MODELS/'best_classifier.pkl'}")

    # Save results summary
    summary = {n: {"val_f1": round(v["val_f1"],4), "val_acc": round(v["val_acc"],4)}
               for n, v in results.items()}
    summary["test_f1"]  = round(test_f1, 4)
    summary["test_acc"] = round(test_acc, 4)
    if test_auc: summary["test_roc_auc"] = round(test_auc, 4)
    import json
    with open(FIGURES.parent / "supervised_results.json", "w") as f:
        json.dump(summary, f, indent=2)

    return best_model, le, results

if __name__ == "__main__":
    run()
>>>>>>> 2b7f9e8 (Initial commit: LuminaLearn AI Pro Suite complete)
