"""
<<<<<<< HEAD
preprocessing.py  —  DR. SARA KHAN  (Data Engineer, 40 years experience)
Complete data loading, feature engineering, and preprocessing pipeline
for the Personalized Learning System.
"""

import os, logging
import numpy as np
import pandas as pd
import joblib
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger(__name__)

BASE_DIR  = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_DIR = os.path.join(BASE_DIR, "models")
os.makedirs(MODEL_DIR, exist_ok=True)


# ─────────────────────────────────────────────────────────────────────────────
class DataLoader:
    """Load UCI student dataset and attach synthetic e-learning features."""

    BINARY_COLS = [
        "school","sex","address","famsize","Pstatus",
        "schoolsup","famsup","paid","activities","nursery",
        "higher","internet","romantic",
    ]

    def load(self, filepath: str) -> pd.DataFrame:
        log.info("Loading dataset from %s", filepath)
        sep = ";" if filepath.endswith(".csv") else ","
        df  = pd.read_csv(filepath, sep=sep)
        log.info("Loaded %d rows × %d cols", *df.shape)
        df  = self._add_synthetic_features(df)
        log.info("After synthetic features: %d cols", df.shape[1])
        return df

    def generate_synthetic(self, n: int = 395, seed: int = 42) -> pd.DataFrame:
        """Generate a fully synthetic student dataset (no CSV needed)."""
        rng = np.random.default_rng(seed)
        n_rows = n
        df = pd.DataFrame({
            "school":     rng.choice(["GP","MS"], n_rows),
            "sex":        rng.choice(["F","M"], n_rows),
            "age":        rng.integers(15, 23, n_rows),
            "address":    rng.choice(["U","R"], n_rows),
            "famsize":    rng.choice(["LE3","GT3"], n_rows),
            "Pstatus":    rng.choice(["T","A"], n_rows),
            "Medu":       rng.integers(0, 5, n_rows),
            "Fedu":       rng.integers(0, 5, n_rows),
            "traveltime": rng.integers(1, 5, n_rows),
            "studytime":  rng.integers(1, 5, n_rows),
            "failures":   rng.integers(0, 4, n_rows),
            "schoolsup":  rng.choice(["yes","no"], n_rows),
            "famsup":     rng.choice(["yes","no"], n_rows),
            "paid":       rng.choice(["yes","no"], n_rows),
            "activities": rng.choice(["yes","no"], n_rows),
            "nursery":    rng.choice(["yes","no"], n_rows),
            "higher":     rng.choice(["yes","no"], n_rows),
            "internet":   rng.choice(["yes","no"], n_rows),
            "romantic":   rng.choice(["yes","no"], n_rows),
            "famrel":     rng.integers(1, 6, n_rows),
            "freetime":   rng.integers(1, 6, n_rows),
            "goout":      rng.integers(1, 6, n_rows),
            "Dalc":       rng.integers(1, 6, n_rows),
            "Walc":       rng.integers(1, 6, n_rows),
            "health":     rng.integers(1, 6, n_rows),
            "absences":   rng.integers(0, 30, n_rows),
            "G1":         rng.integers(5, 20, n_rows).astype(float),
            "G2":         rng.integers(5, 20, n_rows).astype(float),
        })
        df["G3"] = np.clip(
            df["G1"] * 0.3 + df["G2"] * 0.5 + rng.normal(0, 1.5, n_rows), 0, 20
        ).astype(int)
        df = self._add_synthetic_features(df)
        return df

    def _add_synthetic_features(self, df: pd.DataFrame) -> pd.DataFrame:
        rng  = np.random.default_rng(99)
        n    = len(df)
        base = df["G2"].values / 20.0 if "G2" in df.columns else rng.random(n)

        df["quiz_score_avg"]    = np.clip(base * 80 + rng.normal(0, 8, n), 0, 100)
        df["time_on_platform"]  = np.clip(base * 60 + rng.normal(0, 10, n), 5, 120)
        df["video_completion"]  = np.clip(base * 90 + rng.normal(0, 10, n), 0, 100)
        df["assignment_score"]  = np.clip(base * 75 + rng.normal(0, 10, n), 0, 100)
        df["engagement_index"]  = np.clip(
            (df["quiz_score_avg"] / 100 * 0.4 +
             df["video_completion"] / 100 * 0.3 +
             df["time_on_platform"] / 120 * 0.3), 0, 1
        )
        styles = rng.choice(["Visual","Auditory","ReadWrite","Kinesthetic"], n)
        df["learning_style"] = styles
        return df


# ─────────────────────────────────────────────────────────────────────────────
class FeatureEngineer:
    """Create derived features that improve model performance."""

    def engineer(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()
        if "G1" in df.columns and "G2" in df.columns:
            df["academic_momentum"] = df["G2"] - df["G1"]
        else:
            df["academic_momentum"] = 0.0

        abs_col = df["absences"] if "absences" in df.columns else 0
        fail_col = df["failures"] if "failures" in df.columns else 0
        df["risk_score"] = abs_col * 0.3 + fail_col * 2.0

        st = df["studytime"] if "studytime" in df.columns else 1
        df["study_efficiency"] = st / (df.get("failures", pd.Series(0, index=df.index)) + 1)

        if "G3" in df.columns:
            df["grade_label"] = df["G3"].apply(
                lambda g: "A" if g >= 16 else ("B" if g >= 13 else ("C" if g >= 10 else "F"))
            )
        log.info("Feature engineering complete. New shape: %s", df.shape)
        return df


# ─────────────────────────────────────────────────────────────────────────────
class Preprocessor:
    """Full preprocessing pipeline: clean → encode → scale → split."""

    LEARNING_STYLES = ["Visual","Auditory","ReadWrite","Kinesthetic"]

    def __init__(self):
        self.scaler = StandardScaler()
        self.le     = LabelEncoder()
        self._fitted = False

    def handle_missing(self, df: pd.DataFrame) -> pd.DataFrame:
        num_cols = df.select_dtypes(include=[np.number]).columns
        cat_cols = df.select_dtypes(include=["object"]).columns
        df[num_cols] = df[num_cols].fillna(df[num_cols].median())
        df[cat_cols] = df[cat_cols].fillna(df[cat_cols].mode().iloc[0])
        missing = df.isnull().sum().sum()
        log.info("Missing values remaining: %d", missing)
        return df

    def encode_categoricals(self, df: pd.DataFrame) -> pd.DataFrame:
        binary_cols = [
            "school","sex","address","famsize","Pstatus",
            "schoolsup","famsup","paid","activities","nursery",
            "higher","internet","romantic",
        ]
        for col in binary_cols:
            if col in df.columns:
                df[col] = LabelEncoder().fit_transform(df[col].astype(str))

        if "learning_style" in df.columns:
            dummies = pd.get_dummies(df["learning_style"], prefix="ls")
            for s in self.LEARNING_STYLES:
                col_name = f"ls_{s}"
                if col_name not in dummies.columns:
                    dummies[col_name] = 0
            df = pd.concat([df.drop("learning_style", axis=1), dummies], axis=1)
        return df

    def cap_outliers(self, df: pd.DataFrame, cols=("absences","risk_score")) -> pd.DataFrame:
        for col in cols:
            if col not in df.columns:
                continue
            q1, q3 = df[col].quantile(0.25), df[col].quantile(0.75)
            iqr = q3 - q1
            df[col] = df[col].clip(q1 - 1.5 * iqr, q3 + 1.5 * iqr)
        return df

    def split_and_scale(self, df: pd.DataFrame, target_col="grade_label", test_size=0.2):
        drop_cols = [c for c in ["G3", "grade_label"] if c in df.columns]
        X = df.drop(columns=drop_cols, errors="ignore")
        y = df[target_col]

        # Keep only numeric columns for the model
        X = X.select_dtypes(include=[np.number])
        feature_names = X.columns.tolist()

        X_tr, X_te, y_tr, y_te = train_test_split(
            X, y, test_size=test_size, random_state=42, stratify=y
        )
        X_tr_sc = self.scaler.fit_transform(X_tr)
        X_te_sc = self.scaler.transform(X_te)

        scaler_path = os.path.join(MODEL_DIR, "scaler.pkl")
        joblib.dump(self.scaler, scaler_path)
        log.info("Scaler saved → %s", scaler_path)

        self._fitted = True
        return X_tr_sc, X_te_sc, y_tr, y_te, feature_names

    def transform_new(self, df: pd.DataFrame, feature_names: list) -> np.ndarray:
        if not self._fitted:
            raise RuntimeError("Preprocessor not fitted yet.")
        df = df.select_dtypes(include=[np.number])
        for col in feature_names:
            if col not in df.columns:
                df[col] = 0.0
        return self.scaler.transform(df[feature_names])


# ─────────────────────────────────────────────────────────────────────────────
class DataPipeline:
    """Orchestrates the full preprocessing workflow."""

    def __init__(self):
        self.loader    = DataLoader()
        self.engineer  = FeatureEngineer()
        self.prep      = Preprocessor()

    def run(self, filepath: str = None):
        """Return (X_train, X_test, y_train, y_test, feature_names, full_df)."""
        if filepath and os.path.exists(filepath):
            df = self.loader.load(filepath)
        else:
            log.warning("Dataset not found — generating synthetic data.")
            df = self.loader.generate_synthetic()

        df = self.engineer.engineer(df)
        df = self.prep.handle_missing(df)
        df = self.prep.encode_categoricals(df)
        df = self.prep.cap_outliers(df)

        X_tr, X_te, y_tr, y_te, feat_names = self.prep.split_and_scale(df)

        log.info("Pipeline complete | Train: %d  Test: %d  Features: %d",
                 len(X_tr), len(X_te), len(feat_names))
        return X_tr, X_te, y_tr, y_te, feat_names, df


# ─────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    pipeline = DataPipeline()
    data_path = os.path.join(BASE_DIR, "data", "raw", "student-mat.csv")
    X_train, X_test, y_train, y_test, feature_names, full_df = pipeline.run(data_path)

    print("\n" + "="*55)
    print("  DATA PIPELINE — SUMMARY REPORT")
    print("="*55)
    print(f"  Training samples : {len(X_train)}")
    print(f"  Test samples     : {len(X_test)}")
    print(f"  Features         : {len(feature_names)}")
    print(f"  Feature names    : {feature_names[:6]} ...")
    print(f"\n  Grade distribution (train):")
    for grade, cnt in y_train.value_counts().items():
        print(f"    {grade}: {cnt} ({cnt/len(y_train)*100:.1f}%)")
    print("="*55)
=======
Phase 1 — Data Preprocessing
Loads raw student data, cleans it, engineers features,
encodes categoricals, scales numerics, splits into train/val/test,
and saves processed splits as CSV files.
"""
import pandas as pd
import numpy as np
import joblib
from pathlib import Path
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split

import sys
sys.path.insert(0, str(Path(__file__).parent))
from config import (DATA_RAW, DATA_PROC, MODELS,
                    RANDOM_STATE, TEST_SIZE, VAL_SIZE, TARGET_COL)

# ── Columns ───────────────────────────────────────────────────────────────────
BINARY_COLS = ["schoolsup","famsup","paid","activities","nursery",
               "higher","internet","romantic"]
NOMINAL_COLS = ["school","sex","address","famsize","Pstatus",
                "Mjob","Fjob","reason","guardian"]
ORDINAL_COLS = ["Medu","Fedu","traveltime","studytime",
                "famrel","freetime","goout","Dalc","Walc","health"]
NUMERIC_COLS = ["age","absences","G1","G2"]

def grade_to_class(g3: pd.Series) -> pd.Series:
    """Map raw G3 (0-20) to 4-class performance label."""
    def _map(v):
        if v <= 9:  return "Fail"
        if v <= 13: return "Pass"
        if v <= 16: return "Merit"
        return "Distinction"
    return g3.apply(_map)

def load_raw() -> pd.DataFrame:
    path = DATA_RAW / "student-mat.csv"
    # UCI file uses semicolons; synthetic file uses commas — auto-detect
    df = pd.read_csv(path, sep=None, engine="python")
    print(f"Loaded {len(df)} rows, {df.shape[1]} columns")
    return df

def clean(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    # Drop rows where both G1 and G2 and G3 are 0 (absent / dropped out)
    df = df[~((df.G1 == 0) & (df.G2 == 0) & (df.G3 == 0))]
    # Clip absences outliers at 99th percentile
    cap = int(df.absences.quantile(0.99))
    df["absences"] = df.absences.clip(upper=cap)
    print(f"After cleaning: {len(df)} rows")
    return df

def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    # Composite feature: how engaged the student is
    df["engagement_score"] = (
          df["studytime"] * 3
        - df["absences"]  * 0.3
        + df["activities"].map({"yes":2,"no":0})
        + df["internet"].map({"yes":1,"no":0})
        + df["freetime"]  * 0.5
    ).round(2)

    # Composite feature: academic consistency (G1 and G2 closeness)
    df["consistency_score"] = (20 - (df["G2"] - df["G1"]).abs()).astype(float)

    # Combined family + school support
    df["support_index"] = (
          df["famrel"]
        + df["schoolsup"].map({"yes":2,"no":0})
        + df["famsup"].map({"yes":1,"no":0})
    )

    # Risk flag: has failures OR very high absences
    df["risk_flag"] = ((df["failures"] > 0) | (df["absences"] > 15)).astype(int)

    print("Feature engineering done. New features: engagement_score, consistency_score, support_index, risk_flag")
    return df

def encode(df: pd.DataFrame):
    """Encode categoricals in-place. Returns (df, encoders dict)."""
    df = df.copy()
    encoders = {}

    # Binary yes/no → 1/0
    for col in BINARY_COLS:
        df[col] = (df[col] == "yes").astype(int)

    # Nominal → one-hot
    df = pd.get_dummies(df, columns=NOMINAL_COLS, drop_first=False)

    # Ordinal already numeric; no change needed
    return df, encoders

def build_target(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df[TARGET_COL] = grade_to_class(df["G3"])
    df = df.drop(columns=["G3"])    # remove raw grade (would leak)
    return df

def split(df: pd.DataFrame):
    """Stratified 70/15/15 split."""
    X = df.drop(columns=[TARGET_COL])
    y = df[TARGET_COL]

    X_tmp, X_test, y_tmp, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, stratify=y, random_state=RANDOM_STATE
    )
    val_frac = VAL_SIZE / (1 - TEST_SIZE)
    X_train, X_val, y_train, y_val = train_test_split(
        X_tmp, y_tmp, test_size=val_frac, stratify=y_tmp, random_state=RANDOM_STATE
    )
    print(f"Train: {len(X_train)} | Val: {len(X_val)} | Test: {len(X_test)}")
    return X_train, X_val, X_test, y_train, y_val, y_test

def scale(X_train, X_val, X_test):
    """Fit StandardScaler on train, apply to all splits."""
    num_cols = [c for c in X_train.columns
                if X_train[c].dtype in [float, int, "int64","float64"]]
    scaler = StandardScaler()
    X_train[num_cols] = scaler.fit_transform(X_train[num_cols])
    X_val[num_cols]   = scaler.transform(X_val[num_cols])
    X_test[num_cols]  = scaler.transform(X_test[num_cols])

    MODELS.mkdir(exist_ok=True)
    joblib.dump(scaler, MODELS / "scaler.pkl")
    print(f"Scaler saved → {MODELS/'scaler.pkl'}")
    return X_train, X_val, X_test, scaler

def run():
    DATA_PROC.mkdir(parents=True, exist_ok=True)

    df = load_raw()
    df = clean(df)
    df = engineer_features(df)
    df, encoders = encode(df)
    df = build_target(df)

    X_train, X_val, X_test, y_train, y_val, y_test = split(df)
    X_train, X_val, X_test, scaler = scale(
        X_train.copy(), X_val.copy(), X_test.copy()
    )

    # Save splits
    for name, X, y in [("train",X_train,y_train),
                        ("val",  X_val,  y_val),
                        ("test", X_test, y_test)]:
        split_df = X.copy()
        split_df[TARGET_COL] = y.values
        split_df.to_csv(DATA_PROC / f"{name}.csv", index=False)
        print(f"Saved {name}.csv — {len(split_df)} rows, {split_df.shape[1]} cols")

    # Save feature names
    import json
    feat_path = DATA_PROC / "feature_names.json"
    with open(feat_path, "w") as f:
        json.dump(list(X_train.columns), f, indent=2)
    print(f"Feature names saved → {feat_path}")

    return X_train, X_val, X_test, y_train, y_val, y_test

if __name__ == "__main__":
    run()
>>>>>>> 2b7f9e8 (Initial commit: LuminaLearn AI Pro Suite complete)
