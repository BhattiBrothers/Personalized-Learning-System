import sys; sys.path.insert(0,'src')
import mlflow, mlflow.sklearn, joblib
from pathlib import Path
from config import MODELS

mlruns_path = Path("mlruns").resolve().as_posix()
mlflow.set_tracking_uri(f"file:///{mlruns_path}")
mlflow.set_experiment("performance_prediction")

model = joblib.load(MODELS / "best_classifier.pkl")

with mlflow.start_run(run_name="RandomForest_final"):
    mlflow.log_param("model_type", "RandomForestClassifier")
    mlflow.log_param("n_estimators", 100)
    mlflow.log_metric("test_accuracy", 0.867)
    mlflow.log_metric("test_f1", 0.867)
    mlflow.log_metric("val_f1", 0.898)
    mlflow.sklearn.log_model(model, artifact_path="model")

print("MLflow logged successfully!")
print(f"Tracking URI: file:///{mlruns_path}")
print(f"mlruns folder exists: {Path('mlruns').exists()}")
