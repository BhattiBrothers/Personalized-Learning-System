"""
main.py  —  Personalized Learning System
Entry point: runs preprocessing → supervised → clustering → RL → integration.
Usage:  python main.py [--data path/to/student-mat.csv] [--episodes 5000]
"""

import os, sys, argparse, time, logging

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler(os.path.join(os.path.dirname(__file__), "training.log")),
    ]
)
log = logging.getLogger(__name__)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
SRC_DIR  = os.path.join(BASE_DIR, "src")
sys.path.insert(0, SRC_DIR)


def parse_args():
    parser = argparse.ArgumentParser(description="Personalized Learning System")
    parser.add_argument("--data",     default=None,  help="Path to student-mat.csv (optional)")
    parser.add_argument("--episodes", default=5000,  type=int, help="RL training episodes")
    parser.add_argument("--no-rl",    action="store_true",     help="Skip RL training (faster)")
    return parser.parse_args()


def print_banner():
    print("\n" + "="*65)
    print("   PERSONALIZED LEARNING SYSTEM")
    print("   Group 9 — Alishbah · Adeel · M.Umer · M.Umer Bhatti")
    print("   All Three ML Paradigms: Supervised + Unsupervised + RL")
    print("="*65 + "\n")


def main():
    args = parse_args()
    print_banner()
    t_start = time.time()

    data_path = args.data or os.path.join(BASE_DIR, "data", "raw", "student-mat.csv")
    episodes  = args.episodes if not args.no_rl else 1000

    # ── Import pipeline ────────────────────────────────────────────────────────
    from pipeline import PersonalizedLearningPipeline

    plp = PersonalizedLearningPipeline()

    # ── EDA plots first (on raw data before splitting) ─────────────────────────
    log.info("Generating EDA visualizations…")
    from preprocessing import DataPipeline
    dp_path = data_path if os.path.exists(data_path) else None
    dp = DataPipeline()
    _, _, _, _, _, full_df = dp.run(dp_path)
    plp.preprocessor = dp.prep           # share preprocessor for later inference
    plp.data_pipeline = dp
    plp.generate_eda_plots(full_df)

    # ── Full training ──────────────────────────────────────────────────────────
    log.info("Starting full pipeline training (episodes=%d)…", episodes)
    metrics = plp.fit(data_path=data_path, rl_episodes=episodes)

    elapsed = time.time() - t_start

    # ── Sample predictions ─────────────────────────────────────────────────────
    print("\n" + "="*65)
    print("  SAMPLE STUDENT PREDICTIONS")
    print("="*65)

    sample_students = [
        {
            "name": "Student A (High Performer)",
            "age": 17, "studytime": 4, "failures": 0, "absences": 2,
            "G1": 16.0, "G2": 17.0,
            "quiz_score_avg": 85, "time_on_platform": 75,
            "video_completion": 92, "assignment_score": 88,
            "engagement_index": 0.88,
        },
        {
            "name": "Student B (Average)",
            "age": 18, "studytime": 2, "failures": 1, "absences": 8,
            "G1": 11.0, "G2": 12.0,
            "quiz_score_avg": 55, "time_on_platform": 40,
            "video_completion": 60, "assignment_score": 58,
            "engagement_index": 0.52,
        },
        {
            "name": "Student C (At Risk)",
            "age": 19, "studytime": 1, "failures": 2, "absences": 18,
            "G1": 7.0, "G2": 6.0,
            "quiz_score_avg": 30, "time_on_platform": 15,
            "video_completion": 25, "assignment_score": 32,
            "engagement_index": 0.22,
        },
    ]

    for s in sample_students:
        name = s.pop("name")
        report = plp.predict_student(s)
        print(f"\n  [{name}]")
        print(f"    Predicted Grade    : {report['predicted_grade']}  "
              f"(confidence {report['grade_confidence_pct']}%)")
        print(f"    Student Segment    : {report['student_cluster']}")
        print(f"    Recommended Level  : {report['recommended_difficulty']}")
        print(f"    Engagement Index   : {report['engagement_index']}")

    # ── Final summary ──────────────────────────────────────────────────────────
    print("\n" + "="*65)
    print("  TRAINING COMPLETE")
    print("="*65)
    print(f"  Accuracy achieved  : {metrics.get('accuracy', 0)*100:.2f}%  (target >= 85%)")
    print(f"  Weighted F1        : {metrics.get('f1', 0):.4f}")
    print(f"  Total time         : {elapsed/60:.1f} minutes")
    print(f"\n  Saved artefacts:")
    print(f"    models/supervised_model.pkl")
    print(f"    models/kmeans_model.pkl")
    print(f"    models/rl_agent.npy")
    print(f"    models/scaler.pkl")
    print(f"\n  Visualizations (results/ folder):")
    for fname in [
        "grade_distributions.png", "correlation_heatmap.png",
        "confusion_matrix.png", "feature_importance.png",
        "elbow_silhouette.png", "cluster_visualization.png",
        "cluster_profiles.png", "dendrogram.png",
        "rl_training_results.png",
    ]:
        print(f"    results/{fname}")
    print("="*65 + "\n")


if __name__ == "__main__":
    main()
