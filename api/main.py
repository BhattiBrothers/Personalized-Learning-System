"""
Phase 8 — FastAPI REST API
Endpoints:
  GET  /health          — service health check
  POST /predict         — full student profile prediction
  POST /batch_predict   — predict multiple students at once
  GET  /figures/{name}  — serve a training figure by filename
Run: uvicorn api.main:app --reload --port 8000
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from typing import Optional, List
from dataclasses import asdict

from inference_engine import get_engine
from config import FIGURES

app = FastAPI(
    title="Personalized Learning System API",
    description="ML-powered student grade prediction and adaptive content recommendations.",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# ── Request / Response schemas ────────────────────────────────────────────────
class StudentInput(BaseModel):
    # Personal
    school:    str  = Field("GP",  description="GP or MS")
    sex:       str  = Field("F",   description="F or M")
    age:       int  = Field(17,    ge=15, le=22)
    address:   str  = Field("U",   description="U=urban R=rural")
    famsize:   str  = Field("GT3", description="GT3 or LE3")
    Pstatus:   str  = Field("T",   description="T=together A=apart")
    Medu:      int  = Field(3,     ge=0, le=4)
    Fedu:      int  = Field(2,     ge=0, le=4)
    Mjob:      str  = Field("other")
    Fjob:      str  = Field("other")
    reason:    str  = Field("course")
    guardian:  str  = Field("mother")
    # Academic
    traveltime: int = Field(1, ge=1, le=4)
    studytime:  int = Field(2, ge=1, le=4)
    failures:   int = Field(0, ge=0, le=4)
    schoolsup:  str = Field("no")
    famsup:     str = Field("yes")
    paid:       str = Field("no")
    activities: str = Field("no")
    nursery:    str = Field("yes")
    higher:     str = Field("yes")
    internet:   str = Field("yes")
    romantic:   str = Field("no")
    famrel:     int = Field(4, ge=1, le=5)
    freetime:   int = Field(3, ge=1, le=5)
    goout:      int = Field(3, ge=1, le=5)
    Dalc:       int = Field(1, ge=1, le=5)
    Walc:       int = Field(1, ge=1, le=5)
    health:     int = Field(3, ge=1, le=5)
    absences:   int = Field(4, ge=0, le=93)
    G1:         int = Field(12, ge=0, le=20)
    G2:         int = Field(13, ge=0, le=20)
    # RL context
    current_difficulty: int   = Field(2, ge=0, le=4)
    quiz_avg:           float = Field(0.6, ge=0.0, le=1.0)
    consec_fail:        int   = Field(0, ge=0)


class PredictionResponse(BaseModel):
    predicted_grade:      str
    grade_probabilities:  dict
    top_confidence:       float
    cluster_id:           int
    cluster_label:        str
    cluster_description:  str
    recommended_action:   str
    recommended_difficulty: int
    difficulty_label:     str
    top_risk_factors:     list
    engagement_score:     float
    risk_flag:            int


class BatchRequest(BaseModel):
    students: List[StudentInput]


class BatchResponse(BaseModel):
    results: List[PredictionResponse]
    count:   int


# ── Endpoints ─────────────────────────────────────────────────────────────────
@app.get("/health", tags=["System"])
def health():
    return {"status": "ok", "service": "personalized-learning-api", "version": "1.0.0"}


@app.post("/predict", response_model=PredictionResponse, tags=["Prediction"])
def predict(student: StudentInput):
    """Predict grade, learning cluster, and adaptive difficulty for one student."""
    try:
        engine  = get_engine()
        profile = engine.predict(student.model_dump())
        result  = asdict(profile)
        # Convert any numpy strings to plain Python strings
        result["predicted_grade"] = str(result["predicted_grade"])
        result["grade_probabilities"] = {str(k): float(v) for k, v in result["grade_probabilities"].items()}
        return PredictionResponse(**result)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/batch_predict", response_model=BatchResponse, tags=["Prediction"])
def batch_predict(batch: BatchRequest):
    """Predict for multiple students at once."""
    if len(batch.students) > 100:
        raise HTTPException(status_code=400, detail="Max 100 students per batch.")
    try:
        engine  = get_engine()
        results = []
        for s in batch.students:
            profile = engine.predict(s.model_dump())
            d = asdict(profile)
            d["predicted_grade"] = str(d["predicted_grade"])
            d["grade_probabilities"] = {str(k): float(v) for k, v in d["grade_probabilities"].items()}
            results.append(PredictionResponse(**d))
        return BatchResponse(results=results, count=len(results))
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/full_profile", tags=["Prediction"])
def full_profile(student: StudentInput):
    """
    Full student profile — matches document spec.
    Returns predicted_grade, probability, cluster, recommended_difficulty,
    difficulty_level, top_factors, risk_flag, engagement_score.
    """
    try:
        engine  = get_engine()
        profile = engine.predict(student.model_dump())
        d       = asdict(profile)
        grade   = str(d["predicted_grade"])
        probs   = {str(k): float(v) for k, v in d["grade_probabilities"].items()}
        return {
            "predicted_grade":       grade,
            "probability":           round(float(d["top_confidence"]), 3),
            "grade_probabilities":   probs,
            "cluster":               d["cluster_label"],
            "cluster_description":   d["cluster_description"],
            "recommended_difficulty": d["recommended_action"],
            "difficulty_level":      d["recommended_difficulty"],
            "difficulty_label":      d["difficulty_label"],
            "top_factors":           d["top_risk_factors"],
            "engagement_score":      d["engagement_score"],
            "risk_flag":             d["risk_flag"],
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/figures", tags=["Assets"])
def list_figures():
    """List all available training figures."""
    figs = [f.name for f in sorted(FIGURES.glob("*.png"))]
    return {"figures": figs, "count": len(figs)}


@app.get("/figures/{filename}", tags=["Assets"])
def get_figure(filename: str):
    """Serve a training figure as an image."""
    path = FIGURES / filename
    if not path.exists() or path.suffix != ".png":
        raise HTTPException(status_code=404, detail="Figure not found.")
    return FileResponse(str(path), media_type="image/png")


# ── Run standalone ─────────────────────────────────────────────────────────────
if __name__ == "__main__":
    import uvicorn
    uvicorn.run("api.main:app", host="0.0.0.0", port=8000, reload=False)
