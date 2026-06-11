"""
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
