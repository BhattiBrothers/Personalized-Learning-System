"""
Generates a realistic synthetic Student Performance dataset
that mirrors the UCI Student Performance (student-mat.csv) structure.
649 students, same columns, same distributions.
"""
import numpy as np
import pandas as pd
from pathlib import Path

SEED = 42
N    = 649

def make_dataset(n=N, seed=SEED) -> pd.DataFrame:
    rng = np.random.default_rng(seed)

    school    = rng.choice(["GP","MS"], n, p=[0.92,0.08])
    sex       = rng.choice(["F","M"],   n, p=[0.53,0.47])
    age       = rng.integers(15, 23, n)
    address   = rng.choice(["U","R"],   n, p=[0.78,0.22])
    famsize   = rng.choice(["GT3","LE3"],n,p=[0.68,0.32])
    Pstatus   = rng.choice(["T","A"],   n, p=[0.89,0.11])
    Medu      = rng.choice([0,1,2,3,4], n, p=[0.02,0.15,0.25,0.29,0.29])
    Fedu      = rng.choice([0,1,2,3,4], n, p=[0.02,0.20,0.28,0.27,0.23])
    jobs      = ["teacher","health","services","at_home","other"]
    Mjob      = rng.choice(jobs, n, p=[0.10,0.10,0.20,0.25,0.35])
    Fjob      = rng.choice(jobs, n, p=[0.06,0.05,0.28,0.08,0.53])
    reason    = rng.choice(["home","reputation","course","other"], n, p=[0.27,0.24,0.37,0.12])
    guardian  = rng.choice(["mother","father","other"],            n, p=[0.67,0.28,0.05])
    traveltime= rng.choice([1,2,3,4], n, p=[0.47,0.35,0.12,0.06])
    studytime = rng.choice([1,2,3,4], n, p=[0.28,0.46,0.17,0.09])
    failures  = rng.choice([0,1,2,3], n, p=[0.76,0.13,0.06,0.05])

    yn = lambda p: rng.choice(["yes","no"], n, p=[p, 1-p])
    schoolsup = yn(0.12)
    famsup    = yn(0.57)
    paid      = yn(0.46)
    activities= yn(0.50)
    nursery   = yn(0.82)
    higher    = yn(0.94)
    internet  = yn(0.83)
    romantic  = yn(0.33)

    famrel    = rng.choice([1,2,3,4,5], n, p=[0.02,0.05,0.16,0.41,0.36])
    freetime  = rng.choice([1,2,3,4,5], n, p=[0.04,0.13,0.33,0.34,0.16])
    goout     = rng.choice([1,2,3,4,5], n, p=[0.06,0.20,0.33,0.26,0.15])
    Dalc      = rng.choice([1,2,3,4,5], n, p=[0.55,0.24,0.11,0.06,0.04])
    Walc      = rng.choice([1,2,3,4,5], n, p=[0.30,0.25,0.20,0.14,0.11])
    health    = rng.choice([1,2,3,4,5], n, p=[0.10,0.12,0.20,0.25,0.33])
    absences  = np.clip(rng.negative_binomial(2, 0.25, n), 0, 75).astype(int)

    # Grades influenced by studytime, failures, absences, Medu, Fedu
    base = (
          studytime * 2.5
        - failures  * 3.5
        - absences  * 0.08
        + Medu      * 0.5
        + Fedu      * 0.4
        + (higher == "yes") * 1.5
        + rng.normal(9.5, 2.5, n)
    )
    G1 = np.clip(np.round(base + rng.normal(0, 1.5, n)).astype(int), 0, 20)
    G2 = np.clip(np.round(G1  + rng.normal(0.3, 1.0, n)).astype(int), 0, 20)
    G3 = np.clip(np.round(G2  + rng.normal(0.2, 1.0, n)).astype(int), 0, 20)

    return pd.DataFrame({
        "school":school,"sex":sex,"age":age,"address":address,
        "famsize":famsize,"Pstatus":Pstatus,"Medu":Medu,"Fedu":Fedu,
        "Mjob":Mjob,"Fjob":Fjob,"reason":reason,"guardian":guardian,
        "traveltime":traveltime,"studytime":studytime,"failures":failures,
        "schoolsup":schoolsup,"famsup":famsup,"paid":paid,
        "activities":activities,"nursery":nursery,"higher":higher,
        "internet":internet,"romantic":romantic,"famrel":famrel,
        "freetime":freetime,"goout":goout,"Dalc":Dalc,"Walc":Walc,
        "health":health,"absences":absences,"G1":G1,"G2":G2,"G3":G3,
    })

if __name__ == "__main__":
    out = Path(__file__).parent.parent / "data" / "raw" / "student-mat.csv"
    df  = make_dataset()
    df.to_csv(out, index=False)
    print(f"Saved {len(df)} rows → {out}")
    print(df.describe())
