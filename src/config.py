from pathlib import Path

BASE_DIR  = Path(__file__).resolve().parent.parent
DATA_RAW  = BASE_DIR / "data" / "raw"
DATA_PROC = BASE_DIR / "data" / "processed"
MODELS    = BASE_DIR / "models"
REPORTS   = BASE_DIR / "reports"
FIGURES   = REPORTS  / "figures"

RANDOM_STATE = 42
TEST_SIZE    = 0.15
VAL_SIZE     = 0.15

TARGET_COL = "performance"          # Fail / Pass / Merit / Distinction
CLUSTER_COL = "cluster"

CLUSTER_LABELS = {
    0: "Fast Achiever",
    1: "Steady Learner",
    2: "Struggling",
    3: "Disengaged",
}

DIFFICULTY_LABELS = {
    0: "Very Easy",
    1: "Easy",
    2: "Medium",
    3: "Hard",
    4: "Advanced",
}

GRADE_MAP = {
    "Fail":        0,
    "Pass":        1,
    "Merit":       2,
    "Distinction": 3,
}
