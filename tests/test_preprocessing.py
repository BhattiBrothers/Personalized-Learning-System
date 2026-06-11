"""Tests for data preprocessing pipeline."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

import pytest
import pandas as pd
import numpy as np
from config import DATA_RAW, DATA_PROC, MODELS


# ── Fixtures ──────────────────────────────────────────────────────────────────
@pytest.fixture(scope="module")
def raw_df():
    return pd.read_csv(DATA_RAW / "student-mat.csv", sep=None, engine="python")

@pytest.fixture(scope="module")
def train_df():
    return pd.read_csv(DATA_PROC / "train.csv")

@pytest.fixture(scope="module")
def feat_names():
    import json
    return json.load(open(DATA_PROC / "feature_names.json"))


# ── Raw data tests ─────────────────────────────────────────────────────────────
def test_raw_data_loads(raw_df):
    assert len(raw_df) == 395
    assert "G3" in raw_df.columns

def test_raw_data_no_missing(raw_df):
    assert raw_df.isnull().sum().sum() == 0

def test_raw_grade_range(raw_df):
    assert raw_df["G3"].between(0, 20).all()

def test_raw_age_range(raw_df):
    assert raw_df["age"].between(15, 22).all()


# ── Processed data tests ───────────────────────────────────────────────────────
def test_train_exists(train_df):
    assert len(train_df) > 0

def test_processed_has_engineered_features(train_df):
    for feat in ["engagement_score", "consistency_score", "support_index", "risk_flag"]:
        assert feat in train_df.columns, f"Missing: {feat}"

def test_feature_names_count(feat_names):
    assert len(feat_names) == 54

def test_train_val_test_sizes():
    train = pd.read_csv(DATA_PROC / "train.csv")
    val   = pd.read_csv(DATA_PROC / "val.csv")
    test  = pd.read_csv(DATA_PROC / "test.csv")
    total = len(train) + len(val) + len(test)
    assert total == 395

def test_no_target_in_features(feat_names):
    assert "performance" not in feat_names
    assert "G3" not in feat_names

def test_risk_flag_binary(train_df):
    # risk_flag is scaled in processed CSVs — just check it's numeric
    assert train_df["risk_flag"].dtype in [float, "float64", int, "int64"]
    assert train_df["risk_flag"].nunique() == 2   # only 2 distinct values (scaled 0 and 1)

def test_scaler_saved():
    assert (MODELS / "scaler.pkl").exists()

def test_label_encoder_saved():
    assert (MODELS / "label_encoder.pkl").exists()
