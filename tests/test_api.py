"""Tests for FastAPI REST endpoints."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))
sys.path.insert(0, str(Path(__file__).parent.parent))

import pytest
from fastapi.testclient import TestClient
from api.main import app

client = TestClient(app)

SAMPLE = {
    "school": "GP", "sex": "F", "age": 17, "address": "U",
    "famsize": "GT3", "Pstatus": "T", "Medu": 3, "Fedu": 2,
    "Mjob": "teacher", "Fjob": "services", "reason": "course",
    "guardian": "mother", "traveltime": 1, "studytime": 3,
    "failures": 0, "schoolsup": "no", "famsup": "yes", "paid": "no",
    "activities": "yes", "nursery": "yes", "higher": "yes",
    "internet": "yes", "romantic": "no", "famrel": 4, "freetime": 3,
    "goout": 2, "Dalc": 1, "Walc": 1, "health": 5,
    "absences": 3, "G1": 15, "G2": 16,
    "current_difficulty": 2, "quiz_avg": 0.72,
}


# ── /health ───────────────────────────────────────────────────────────────────
def test_health_status():
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json()["status"] == "ok"

def test_health_has_version():
    r = client.get("/health")
    assert "version" in r.json()


# ── /predict ──────────────────────────────────────────────────────────────────
def test_predict_status_200():
    r = client.post("/predict", json=SAMPLE)
    assert r.status_code == 200

def test_predict_grade_field():
    r = client.post("/predict", json=SAMPLE)
    assert r.json()["predicted_grade"] in ["Fail", "Pass", "Merit", "Distinction"]

def test_predict_probabilities_sum():
    r = client.post("/predict", json=SAMPLE)
    probs = r.json()["grade_probabilities"]
    assert abs(sum(probs.values()) - 1.0) < 0.01

def test_predict_cluster_label():
    r = client.post("/predict", json=SAMPLE)
    assert r.json()["cluster_label"] in ["Fast Achiever","Steady Learner","Struggling","Disengaged"]

def test_predict_recommended_action():
    r = client.post("/predict", json=SAMPLE)
    assert r.json()["recommended_action"] in ["Increase", "Maintain", "Decrease"]


# ── /full_profile ─────────────────────────────────────────────────────────────
def test_full_profile_status_200():
    r = client.post("/full_profile", json=SAMPLE)
    assert r.status_code == 200

def test_full_profile_fields():
    r = client.post("/full_profile", json=SAMPLE)
    d = r.json()
    for field in ["predicted_grade","probability","cluster","recommended_difficulty","difficulty_level","top_factors"]:
        assert field in d, f"Missing field: {field}"

def test_full_profile_probability_range():
    r = client.post("/full_profile", json=SAMPLE)
    p = r.json()["probability"]
    assert 0.0 <= p <= 1.0


# ── /batch_predict ────────────────────────────────────────────────────────────
def test_batch_predict_two_students():
    r = client.post("/batch_predict", json={"students": [SAMPLE, SAMPLE]})
    assert r.status_code == 200
    assert r.json()["count"] == 2
    assert len(r.json()["results"]) == 2

def test_batch_predict_over_limit():
    r = client.post("/batch_predict", json={"students": [SAMPLE] * 101})
    assert r.status_code == 400


# ── /figures ──────────────────────────────────────────────────────────────────
def test_figures_list():
    r = client.get("/figures")
    assert r.status_code == 200
    assert "figures" in r.json()
    assert r.json()["count"] >= 15

def test_figures_get_valid():
    r = client.get("/figures/01_grade_distribution.png")
    assert r.status_code == 200
    assert r.headers["content-type"] == "image/png"

def test_figures_get_invalid():
    r = client.get("/figures/does_not_exist.png")
    assert r.status_code == 404
