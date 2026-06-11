"""Tests for the inference engine."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

import pytest
import numpy as np
from inference_engine import get_engine, StudentProfile


# ── Shared student fixture ─────────────────────────────────────────────────────
@pytest.fixture(scope="module")
def engine():
    return get_engine()

@pytest.fixture
def typical_student():
    return dict(
        school="GP", sex="F", age=17, address="U", famsize="GT3", Pstatus="T",
        Medu=3, Fedu=2, Mjob="teacher", Fjob="services", reason="course",
        guardian="mother", traveltime=1, studytime=3, failures=0,
        schoolsup="no", famsup="yes", paid="no", activities="yes",
        nursery="yes", higher="yes", internet="yes", romantic="no",
        famrel=4, freetime=3, goout=2, Dalc=1, Walc=1, health=5,
        absences=3, G1=15, G2=16, current_difficulty=2, quiz_avg=0.72,
    )

@pytest.fixture
def at_risk_student():
    return dict(
        school="GP", sex="M", age=18, address="R", famsize="GT3", Pstatus="A",
        Medu=1, Fedu=1, Mjob="other", Fjob="other", reason="other",
        guardian="father", traveltime=3, studytime=1, failures=2,
        schoolsup="yes", famsup="no", paid="no", activities="no",
        nursery="no", higher="no", internet="no", romantic="yes",
        famrel=2, freetime=5, goout=5, Dalc=4, Walc=5, health=2,
        absences=25, G1=5, G2=6, current_difficulty=2, quiz_avg=0.2,
    )


# ── Output type tests ─────────────────────────────────────────────────────────
def test_returns_student_profile(engine, typical_student):
    result = engine.predict(typical_student)
    assert isinstance(result, StudentProfile)

def test_predicted_grade_valid(engine, typical_student):
    result = engine.predict(typical_student)
    assert result.predicted_grade in ["Fail", "Pass", "Merit", "Distinction"]

def test_probabilities_sum_to_one(engine, typical_student):
    result = engine.predict(typical_student)
    total = sum(float(v) for v in result.grade_probabilities.values())
    assert abs(total - 1.0) < 0.01

def test_confidence_in_range(engine, typical_student):
    result = engine.predict(typical_student)
    assert 0.0 <= result.top_confidence <= 1.0

def test_cluster_label_valid(engine, typical_student):
    result = engine.predict(typical_student)
    valid_clusters = {"Fast Achiever", "Steady Learner", "Struggling", "Disengaged"}
    assert result.cluster_label in valid_clusters

def test_recommended_action_valid(engine, typical_student):
    result = engine.predict(typical_student)
    assert result.recommended_action in ["Increase", "Maintain", "Decrease"]

def test_difficulty_in_range(engine, typical_student):
    result = engine.predict(typical_student)
    assert 0 <= result.recommended_difficulty <= 4

def test_risk_flag_binary(engine, typical_student):
    result = engine.predict(typical_student)
    assert result.risk_flag in [0, 1]

def test_engagement_score_numeric(engine, typical_student):
    result = engine.predict(typical_student)
    assert isinstance(result.engagement_score, float)

def test_risk_factors_list(engine, typical_student):
    result = engine.predict(typical_student)
    assert isinstance(result.top_risk_factors, list)
    assert len(result.top_risk_factors) > 0


# ── Semantic tests ────────────────────────────────────────────────────────────
def test_at_risk_student_has_risk_flag(engine, at_risk_student):
    result = engine.predict(at_risk_student)
    assert result.risk_flag == 1

def test_good_student_no_risk(engine, typical_student):
    result = engine.predict(typical_student)
    assert result.risk_flag == 0

def test_failing_student_low_grade(engine, at_risk_student):
    result = engine.predict(at_risk_student)
    assert result.predicted_grade in ["Fail", "Pass"]

def test_good_student_high_grade(engine, typical_student):
    result = engine.predict(typical_student)
    assert result.predicted_grade in ["Merit", "Distinction"]


# ── Edge cases ────────────────────────────────────────────────────────────────
def test_zero_grades(engine):
    student = dict(
        school="GP", sex="M", age=16, address="U", famsize="GT3", Pstatus="T",
        Medu=0, Fedu=0, Mjob="other", Fjob="other", reason="course",
        guardian="mother", traveltime=1, studytime=1, failures=3,
        schoolsup="no", famsup="no", paid="no", activities="no",
        nursery="no", higher="no", internet="no", romantic="no",
        famrel=1, freetime=1, goout=1, Dalc=1, Walc=1, health=1,
        absences=0, G1=0, G2=0, current_difficulty=0, quiz_avg=0.0,
    )
    result = engine.predict(student)
    assert result.predicted_grade == "Fail"

def test_perfect_student(engine):
    student = dict(
        school="GP", sex="F", age=17, address="U", famsize="GT3", Pstatus="T",
        Medu=4, Fedu=4, Mjob="teacher", Fjob="teacher", reason="course",
        guardian="mother", traveltime=1, studytime=4, failures=0,
        schoolsup="no", famsup="yes", paid="no", activities="yes",
        nursery="yes", higher="yes", internet="yes", romantic="no",
        famrel=5, freetime=3, goout=1, Dalc=1, Walc=1, health=5,
        absences=0, G1=20, G2=20, current_difficulty=4, quiz_avg=1.0,
    )
    result = engine.predict(student)
    assert result.predicted_grade == "Distinction"
